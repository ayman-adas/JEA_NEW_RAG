import base64
import gc
import hashlib
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import cv2
import fitz  # PyMuPDF
import numpy as np
import requests
from chromadb.config import Settings as ChromaSettings

try:
    from bidi.algorithm import get_display
    HAS_BIDI = True
except ImportError:
    HAS_BIDI = False

try:
    from FlagEmbedding import BGEM3FlagModel
    HAS_BGEM3 = True
except ImportError:
    HAS_BGEM3 = False

from src.cache_db.kb_version import bump_kb_version
from src.config import (
    BGE_M3_MODEL_NAME,
    CHILD_CHUNK_TOKENS,
    CHILD_OVERLAP_TOKENS,
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    EMBEDDER_DEVICE,
    MARKDOWNS_DIR,
    MIN_TABLE_AREA_FRACTION,
    NUM_CTX,
    NUM_PREDICT,
    OLLAMA_URL,
    OLLAMA_VISION_MODEL,
    PARENT_CHUNK_TOKENS,
    PARENT_OVERLAP_TOKENS,
    PARSED_OUTPUT_DIR,
    RENDER_DPI,
    REQUEST_TIMEOUT,
    TABLE_CROP_PADDING,
    TABLE_UPSCALE_FACTOR,
    UNIFIED_VISION_PROMPT,
    USE_FP16,
)
from src.normalization import light_clean_arabic, normalize_arabic
from src.pipeline.stage_02_retrieve.bm25_search import BM25Indexer


def lookup_doc_status(file_name: str) -> str:
    """Return ``current`` / ``draft`` / ``superseded`` for a document.

    Rules live in ``DOCUMENT_STATUS_RULES`` (config); anything unmatched is current.
    """
    from src.config import DOCUMENT_STATUS_RULES

    name = file_name or ""
    for key, status in DOCUMENT_STATUS_RULES:
        if key in name:
            return status
    return "current"


def make_doc_title(file_name: str) -> str:
    """Readable title from a file name: ``منفعة_الحج.pdf`` -> ``منفعة الحج``."""
    name = Path(file_name or "").name
    for suffix in (".pdf", ".md", ".txt"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    if name.endswith("_parsed"):
        name = name[: -len("_parsed")]
    return re.sub(r"[_\-]+", " ", name).strip()


def lookup_doc_authority(file_name: str) -> float:
    """Return the configured authority boost for a document's file name.

    Matching is a longest-key substring match so that the most specific rule
    wins deterministically (unlike the previous first-match-wins behaviour).
    """
    from src.config import DOCUMENT_PRIORITY

    name = file_name or ""
    best = 0.0
    best_len = -1
    for key, weight in DOCUMENT_PRIORITY.items():
        if key in name and len(key) > best_len:
            best = float(weight)
            best_len = len(key)
    return best


def fix_reversed_arabic_text(text: str) -> str:
    if not text:
        return text

    lines = text.splitlines()
    fixed_lines = []

    for line in lines:
        if not line.strip():
            fixed_lines.append(line)
            continue

        if re.search(r'[\uFE70-\uFEFE\uFB50-\uFDFF]', line):
            if HAS_BIDI:
                try:
                    bidi_fixed = get_display(line)
                    norm_line = unicodedata.normalize('NFKC', bidi_fixed)
                    fixed_lines.append(norm_line)
                    continue
                except Exception:
                    pass

        if re.search(r'[\u0600-\u06FF]', line):
            if re.search(r'\b[اأإآ]ل[ء-ي]+\b', line) is None and re.search(r'\b[ء-ي]+لا\b', line):
                try:
                    rev = line[::-1]
                    rev = rev.replace('(', 'TEMP_L').replace(')', '(').replace('TEMP_L', ')')
                    rev = rev.replace('[', 'TEMP_BL').replace(']', '[').replace('TEMP_BL', ']')
                    fixed_lines.append(rev)
                    continue
                except Exception:
                    pass

        fixed_lines.append(line)

    return "\n".join(fixed_lines)


def clean_document_text(text: str) -> str:
    if not text:
        return ""

    text = fix_reversed_arabic_text(text)
    cleaned = re.sub(r'\(?cid:\d+\)?', '', text)
    cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', cleaned)
    # Keep the ORIGINAL spelling: this is the text the LLM reads and the user
    # sees, and the embedding model was trained on natural spelling. Letter
    # folding (ة->ه, أ->ا ...) is applied only to the BM25 search keys and to
    # queries. Line breaks must survive: the chunker splits on paragraphs,
    # articles and tables.
    return light_clean_arabic(cleaned)


def cv2_imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    img_array = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(img_array, flags)
    if img is None:
        raise ValueError(f"Failed to decode image from path: {path}")
    return img


def cv2_imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    ext = path.suffix if path.suffix else ".png"
    success, buf = cv2.imencode(ext, img)
    if not success:
        return False
    buf.tofile(str(path))
    return True


def preprocess_image_cv2(img_path: Path, out_dir: Path) -> Path:
    img = cv2_imread_unicode(img_path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    del img

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    enhanced = clahe.apply(gray)
    del gray, clahe

    out_path = out_dir / img_path.name
    cv2_imwrite_unicode(out_path, enhanced)
    del enhanced
    return out_path


def detect_table_boxes(gray_img: np.ndarray) -> List[Tuple[int, int, int, int]]:
    h, w = gray_img.shape

    bin_img = cv2.adaptiveThreshold(
        gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 30, 20), 1))
    horiz_lines = cv2.erode(bin_img, horiz_kernel, iterations=1)
    horiz_lines = cv2.dilate(horiz_lines, horiz_kernel, iterations=1)
    del horiz_kernel

    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 30, 20)))
    vert_lines = cv2.erode(bin_img, vert_kernel, iterations=1)
    vert_lines = cv2.dilate(vert_lines, vert_kernel, iterations=1)
    del vert_kernel, bin_img

    grid = cv2.add(horiz_lines, vert_lines)
    del horiz_lines, vert_lines

    grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    del grid

    page_area = h * w
    boxes = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area_fraction = (cw * ch) / page_area
        if area_fraction < MIN_TABLE_AREA_FRACTION:
            continue
        boxes.append((x, y, cw, ch))

    del contours
    boxes = merge_close_boxes(boxes)
    boxes.sort(key=lambda b: b[1])
    return boxes


def merge_close_boxes(boxes: List[Tuple[int, int, int, int]], gap_thresh: int = 25) -> List[Tuple[int, int, int, int]]:
    if not boxes:
        return []

    def rects_close(a, b, gap):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        a_exp = (ax - gap, ay - gap, ax + aw + gap, ay + ah + gap)
        b_rect = (bx, by, bx + bw, by + bh)
        return not (
            a_exp[2] < b_rect[0] or b_rect[2] < a_exp[0] or
            a_exp[3] < b_rect[1] or b_rect[3] < a_exp[1]
        )

    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        result = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if rects_close(cur, merged[j], gap_thresh):
                    x1 = min(cur[0], merged[j][0])
                    y1 = min(cur[1], merged[j][1])
                    x2 = max(cur[0] + cur[2], merged[j][0] + merged[j][2])
                    y2 = max(cur[1] + cur[3], merged[j][1] + merged[j][3])
                    cur = (x1, y1, x2 - x1, y2 - y1)
                    used[j] = True
                    changed = True
            result.append(cur)
        merged = result
    return merged


def mask_tables_on_image(gray_img: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
    masked = gray_img.copy()
    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(masked, (x, y), (x + w, y + h), color=180, thickness=-1)
        cv2.rectangle(masked, (x, y), (x + w, y + h), color=80, thickness=2)

        token = f"[[TABLE_{idx}]]"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(min(w, h) / 300, 0.6)
        thickness = 2
        text_size, _ = cv2.getTextSize(token, font, font_scale, thickness)
        text_x = x + max((w - text_size[0]) // 2, 5)
        text_y = y + max((h + text_size[1]) // 2, 20)
        cv2.putText(masked, token, (text_x, text_y), font, font_scale, 20, thickness, cv2.LINE_AA)
    return masked


def crop_table(gray_img: np.ndarray, box: Tuple[int, int, int, int], padding: int = TABLE_CROP_PADDING) -> np.ndarray:
    h, w = gray_img.shape
    x, y, bw, bh = box
    x0 = max(x - padding, 0)
    y0 = max(y - padding, 0)
    x1 = min(x + bw + padding, w)
    y1 = min(y + bh + padding, h)
    crop = gray_img[y0:y1, x0:x1]

    if TABLE_UPSCALE_FACTOR != 1.0:
        crop = cv2.resize(
            crop, None, fx=TABLE_UPSCALE_FACTOR, fy=TABLE_UPSCALE_FACTOR,
            interpolation=cv2.INTER_CUBIC,
        )
    return crop


def array_to_base64_png(img: np.ndarray) -> str:
    success, buf = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError("Failed to encode image to PNG")
    b64_str = base64.b64encode(buf.tobytes()).decode("utf-8")
    del buf
    return b64_str


def call_vlm_vision_api(prompt: str, img_b64: str) -> str:
    payload = {
        "model": OLLAMA_VISION_MODEL,
        "prompt": prompt,
        "images": [img_b64],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": NUM_PREDICT,
            "num_ctx": NUM_CTX,
        },
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        from src.pipeline.stage_04_answer.generator_agent import strip_reasoning
        return strip_reasoning(data.get("response", "").strip())
    except Exception as e:
        print(f"[VLM Ollama Error]: {e}")
        return f"[ERROR calling Vision VLM: {e}]"


def process_vision_page(gray_img: np.ndarray, page_num: int, debug_dir: Path) -> str:
    page_b64 = array_to_base64_png(gray_img)
    parsed_text = call_vlm_vision_api(UNIFIED_VISION_PROMPT, page_b64)
    del page_b64
    return parsed_text


def parse_and_save_pdf_vision(pdf_path: Path) -> Tuple[str, Path, int]:
    pdf_path = Path(pdf_path).resolve()
    pdf_out_dir = PARSED_OUTPUT_DIR / pdf_path.stem

    raw_img_dir = pdf_out_dir / "raw_pages"
    proc_img_dir = pdf_out_dir / "processed_pages"
    debug_dir = pdf_out_dir / "debug_detected_tables"
    text_dir = pdf_out_dir / "page_text"
    for d in (raw_img_dir, proc_img_dir, debug_dir, text_dir):
        d.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    print(f"\n[Vision Pipeline] Processing PDF: '{pdf_path.name}' ({total_pages} pages)")
    print(f"[Vision Pipeline] Saving output artifacts to: '{pdf_out_dir}'")

    zoom = RENDER_DPI / 72
    mat = fitz.Matrix(zoom, zoom)

    combined_md = []
    for i in range(total_pages):
        page_num = i + 1
        page = doc[i]

        # Extract native text directly from PDF as resilient base/fallback
        native_text = ""
        try:
            native_text = page.get_text("text").strip()
        except Exception:
            pass

        pix = page.get_pixmap(matrix=mat)
        raw_img_path = raw_img_dir / f"page_{page_num:03d}.png"
        pix.save(str(raw_img_path))
        del pix, page

        proc_img_path = preprocess_image_cv2(raw_img_path, proc_img_dir)
        gray_img = cv2_imread_unicode(proc_img_path, cv2.IMREAD_GRAYSCALE)
        page_text = process_vision_page(gray_img, page_num, debug_dir)
        del gray_img

        # Fallback to native text if VLM failed or returned an error message
        if not page_text or page_text.startswith("[ERROR calling Vision VLM"):
            if native_text:
                page_text = native_text

        page_out_path = text_dir / f"page_{page_num:03d}.md"
        page_out_path.write_text(page_text, encoding="utf-8")

        combined_md.append(f"\n\n<!-- ===== Page {page_num} ===== -->\n\n{page_text}")
        del page_text

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()

    doc.close()
    del doc

    parsed_md_path = pdf_out_dir / f"{pdf_path.stem}_parsed.md"
    full_text = "".join(combined_md)
    parsed_md_path.write_text(full_text, encoding="utf-8")
    del combined_md

    try:
        MARKDOWNS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parsed_md_path, MARKDOWNS_DIR / parsed_md_path.name)
    except Exception as e:
        print(f"[Vision Pipeline Warning] Failed to copy parsed markdown to markdowns/: {e}")

    try:
        target_pdf_copy = pdf_out_dir / pdf_path.name
        if not target_pdf_copy.exists():
            shutil.copy2(pdf_path, target_pdf_copy)
    except Exception as e:
        print(f"[Vision Pipeline Warning] Failed to copy source PDF to output_dir: {e}")

    print(f"[Vision Pipeline] Completed '{pdf_path.name}'. Parsed output saved: {parsed_md_path}")
    return full_text, parsed_md_path, total_pages


class _ParentAssignment:
    """Internal helper mapping each child chunk to its parent group."""

    __slots__ = ("child_parent_ids", "parent_text")

    def __init__(self):
        self.child_parent_ids: List[str] = []
        self.parent_text: Dict[str, str] = {}


class _ChunkLocator:
    """Finds the page and section a chunk came from, so an answer can cite them.

    Chunks are packed from the document text in order, so each one is looked up
    from where the previous one started.
    """

    _PAGE_RE = re.compile(r"<!--\s*=+\s*Page\s+(\d+)\s*=+\s*-->")
    _HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*$", re.MULTILINE)
    _ARTICLE_RE = re.compile(r"^[ \t]*(المادة\s*[\(\[]?\s*\d+\s*[\)\]]?)", re.MULTILINE)

    def __init__(self, text: str, doc_title: str = ""):
        self.text = text
        self.cursor = 0
        self.pages = [(m.start(), int(m.group(1))) for m in self._PAGE_RE.finditer(text)]
        marks = [(m.start(), m.group(1).replace("*", "").strip()) for m in self._HEADING_RE.finditer(text)]
        marks += [(m.start(), re.sub(r"\s+", " ", m.group(1)).strip()) for m in self._ARTICLE_RE.finditer(text)]
        title = normalize_arabic(doc_title or "")
        # A heading that just repeats the document title tells the reader nothing.
        self.marks = sorted((p, label) for p, label in marks if normalize_arabic(label) != title)

    @staticmethod
    def _last_before(items, pos):
        found = None
        for start, value in items:
            if start > pos:
                break
            found = value
        return found

    def locate(self, chunk: str) -> Dict[str, Any]:
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        if not lines:
            return {"page": 0, "page_end": 0, "section": ""}
        first, last = lines[0][:80], lines[-1][-60:]
        pos = self.text.find(first, self.cursor)
        if pos < 0:
            pos = self.text.find(first)
        if pos < 0:
            return {"page": 0, "page_end": 0, "section": ""}
        self.cursor = pos
        end = self.text.find(last, pos)
        end = end + len(last) if end >= 0 else pos
        page = self._last_before(self.pages, pos) or 0
        # The heading above the chunk; failing that, the first one inside it.
        section = self._last_before(self.marks, pos) or next(
            (label for start, label in self.marks if pos <= start <= end), "")
        return {
            "page": page,
            "page_end": self._last_before(self.pages, end) or page,
            "section": section,
        }


class TextChunker:
    """Structure-aware parent/child chunker.

    Improvements over naive fixed-word splitting:
      * Splits on natural boundaries first — page markers, HTML tables, blank
        lines (paragraphs) and Arabic legal article headers ("المادة (N)") — so
        a child chunk never straddles two unrelated clauses.
      * Tables are kept whole inside a single chunk and never split mid-table.
      * Parent chunks (~800 tokens) are assembled from consecutive children so a
        parent always contains complete child units, giving the LLM coherent
        surrounding context (retrieve-small / generate-large).
      * Child overlap is applied at the *unit* level, not the word level, so the
        overlapping text is still grammatical.

    The output schema is unchanged: each child chunk carries ``parent_id`` and
    ``parent_text`` so downstream code keeps working.
    """

    # Page break marker emitted by the vision parser: <!-- ===== Page N ===== -->
    _PAGE_RE = re.compile(r"<!--\s*=+\s*Page\s+\d+\s*=+\s*-->")
    # Arabic legal article header, e.g. "المادة (12):" or "المادة (7)"
    _ARTICLE_RE = re.compile(r"^\s*المادة\s*[\(\[]?\s*\d+")
    # Markdown / HTML structural markers
    _HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
    _TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
    _TABLE_CLOSE_RE = re.compile(r"</table\s*>", re.IGNORECASE)

    def __init__(
        self,
        parent_tokens: int = PARENT_CHUNK_TOKENS,
        parent_overlap_tokens: int = PARENT_OVERLAP_TOKENS,
        child_tokens: int = CHILD_CHUNK_TOKENS,
        child_overlap_tokens: int = CHILD_OVERLAP_TOKENS,
    ):
        # Arabic ~1.5 tokens/word; keep integer word budgets.
        self.child_words = max(20, int(child_tokens / 1.5))
        self.child_overlap_words = max(0, int(child_overlap_tokens / 1.5))
        self.parent_words = max(50, int(parent_tokens / 1.5))
        self.parent_overlap_words = max(0, int(parent_overlap_tokens / 1.5))

    # ------------------------------------------------------------------ #
    # Segmentation
    # ------------------------------------------------------------------ #
    def _segment_units(self, text: str) -> List[str]:
        """Split text into atomic retrieval units that must not be broken.

        Units are: complete HTML tables, individual paragraph blocks (split on
        blank lines), and page/article boundaries. Each returned unit is a
        non-empty stripped string.
        """
        # 1) Protect tables: split the document so each <table>...</table>
        #    becomes its own atomic unit.
        units: List[str] = []
        cursor = 0
        for m in self._TABLE_OPEN_RE.finditer(text):
            start = m.start()
            if start > cursor:
                units.extend(self._split_blocks(text[cursor:start]))
            end_match = self._TABLE_CLOSE_RE.search(text, m.end())
            end = end_match.end() if end_match else len(text)
            units.append(text[start:end].strip())
            cursor = end
        if cursor < len(text):
            units.extend(self._split_blocks(text[cursor:]))

        # Drop page-marker-only units and empties.
        cleaned: List[str] = []
        for u in units:
            stripped = self._PAGE_RE.sub("", u).strip()
            if stripped:
                cleaned.append(stripped)
        return cleaned

    def _split_blocks(self, text: str) -> List[str]:
        """Split a text block on paragraph boundaries and article headers."""
        # Normalise the page marker into a hard boundary.
        text = self._PAGE_RE.sub("\n\n", text)
        raw_blocks = re.split(r"\n\s*\n", text)
        blocks: List[str] = []
        for block in raw_blocks:
            block = block.strip()
            if not block:
                continue
            # Further split a block that contains several article headers.
            lines = block.split("\n")
            current: List[str] = []
            for line in lines:
                if (self._ARTICLE_RE.match(line) or self._HEADING_RE.match(line)) and current:
                    blocks.append("\n".join(current).strip())
                    current = [line]
                else:
                    current.append(line)
            if current:
                blocks.append("\n".join(current).strip())
        return [b for b in blocks if b]

    # ------------------------------------------------------------------ #
    # Packing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _wc(unit: str) -> int:
        return len(unit.split())

    def _pack_units(self, units: List[str], max_words: int, overlap_words: int) -> List[str]:
        """Greedily pack atomic units into chunks of <= max_words words.

        A single unit larger than max_words is emitted as its own chunk (we never
        break a table or a paragraph). Overlap is achieved by re-seeding the next
        chunk with trailing units, not by cutting words.
        """
        if not units:
            return []
        chunks: List[str] = []
        buf: List[str] = []
        buf_words = 0

        for unit in units:
            uw = self._wc(unit)
            if buf and buf_words + uw > max_words:
                chunks.append("\n\n".join(buf))
                # Build overlap tail from the end of the just-emitted chunk.
                buf, buf_words = self._overlap_tail(buf, overlap_words)
            buf.append(unit)
            buf_words += uw

        if buf:
            chunks.append("\n\n".join(buf))
        return chunks

    def _overlap_tail(self, chunk_units: List[str], overlap_words: int) -> Tuple[List[str], int]:
        if overlap_words <= 0:
            return [], 0
        tail: List[str] = []
        words = 0
        for unit in reversed(chunk_units):
            uw = self._wc(unit)
            if words + uw > overlap_words and tail:
                break
            tail.insert(0, unit)
            words += uw
        return tail, words

    def chunk_text(self, document_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
        text = document_dict.get("full_text", "")
        if not text or not text.strip():
            return []

        source_id = document_dict.get("source_id", "doc_unknown")
        file_name = document_dict.get("file_name", "unknown")
        source_type = document_dict.get("source_type", "pdf")
        doc_authority = float(document_dict.get("doc_authority", 0.0) or 0.0)
        status = document_dict.get("status") or lookup_doc_status(file_name)
        doc_title = document_dict.get("doc_title") or make_doc_title(file_name)

        units = self._segment_units(text)
        if not units:
            return []

        # 1) Child chunks: precise retrieval units packed from atomic units.
        child_strings = self._pack_units(units, self.child_words, self.child_overlap_words)

        # 2) Parent chunks: group *consecutive children* so every child text is
        #    guaranteed to be a substring of its parent (retrieve-small /
        #    generate-large). This is exact by construction.
        child_parent_index = self._assign_parents(child_strings)
        locator = _ChunkLocator(text, doc_title)

        child_chunks: List[Dict[str, Any]] = []
        for idx, child_str in enumerate(child_strings, start=1):
            placeholder = child_parent_index.child_parent_ids[idx - 1]
            chunk = self._make_child(
                child_str, placeholder, source_id,
                file_name, source_type, idx, doc_authority,
                doc_title=doc_title, status=status,
            )
            chunk.update(locator.locate(child_str))
            chunk["parent_text"] = child_parent_index.parent_text.get(
                placeholder, chunk["text"]
            )
            child_chunks.append(chunk)
        return child_chunks

    def _assign_parents(self, child_strings: List[str]) -> "_ParentAssignment":
        """Group consecutive child chunks into parents of ~parent_words words.

        Returns an assignment object exposing per-child parent ids and the
        parent text for each parent id.
        """
        assignment = _ParentAssignment()
        if not child_strings:
            return assignment

        group: List[str] = []
        group_words = 0
        p_idx = 0

        def flush():
            nonlocal group, group_words, p_idx
            if not group:
                return
            p_idx += 1
            parent_id = f"__PARENT__{p_idx}"
            parent_text = "\n\n".join(group)
            assignment.parent_text[parent_id] = parent_text
            for offset in range(len(group)):
                assignment.child_parent_ids.append(parent_id)
            group = []
            group_words = 0

        for child in child_strings:
            cw = self._wc(child)
            if group and group_words + cw > self.parent_words:
                flush()
            group.append(child)
            group_words += cw
        flush()

        # Re-prefix parent ids with the real source id at call time is handled in
        # chunk_text via replacement of the placeholder.
        return assignment

    def _make_child(
        self,
        child_str: str,
        parent_placeholder: str,
        source_id: str,
        file_name: str,
        source_type: str,
        idx: int,
        doc_authority: float = 0.0,
        doc_title: str = "",
        status: str = "current",
    ) -> Dict[str, Any]:
        parent_id = f"{source_id}{parent_placeholder}" if parent_placeholder.startswith("__PARENT__") else parent_placeholder
        return {
            "doc_title": doc_title,
            "status": status,
            "chunk_id": f"{source_id}_c{idx}",
            "source_id": source_id,
            "file_name": file_name,
            "source_type": source_type,
            "chunk_index": idx,
            "text": child_str,
            "parent_id": parent_id,
            "parent_text": "",  # filled in chunk_text
            "word_count": len(child_str.split()),
            "estimated_tokens": int(len(child_str.split()) * 1.5),
            "doc_authority": doc_authority,
        }


class BGEM3Embedder:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(BGEM3Embedder, cls).__new__(cls)
            cls._instance.model = None
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        if HAS_BGEM3:
            try:
                import torch
                dev_req = str(EMBEDDER_DEVICE).lower()
                device_val = "cuda" if (dev_req in ("cuda", "auto") and torch.cuda.is_available()) else "cpu"
                use_fp16_val = USE_FP16 if device_val == "cuda" else False
                print(f"[Embedder] Loading BGE-M3 model '{BGE_M3_MODEL_NAME}' on {device_val.upper()}...")
                self.model = BGEM3FlagModel(BGE_M3_MODEL_NAME, use_fp16=use_fp16_val, devices=device_val)
                print(f"[Embedder] Successfully loaded BGE-M3 model on {device_val.upper()}.")
            except Exception as e:
                print(f"[Embedder Warning] Could not load BGE-M3 model ({e}). Dense vector search disabled; running in Sparse/BM25 mode.")
                self.model = None

    def is_available(self) -> bool:
        return self.model is not None

    def embed_texts(self, texts: List[str]) -> Tuple[List[List[float]], List[Dict[str, float]]]:
        if not texts:
            return [], []
        if self.model:
            out = self.model.encode(
                texts,
                batch_size=8,
                max_length=512,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            dense_vecs = out['dense_vecs'].tolist()
            sparse_vecs = out.get('lexical_weights', [])
            return dense_vecs, sparse_vecs
        else:
            return [], []

    def embed_single_text(self, text: str) -> Optional[List[float]]:
        if not text or not text.strip():
            raise ValueError("Cannot embed empty or blank text string.")
        dense_vecs, _ = self.embed_texts([text])
        if not dense_vecs or not dense_vecs[0]:
            return None
        return dense_vecs[0]


class ChromaIndexer:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR), settings=ChromaSettings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "description": "Guild Knowledge Base BGE-M3 Embeddings"}
        )
        self.embedder = BGEM3Embedder()
        self.bm25_indexer = BM25Indexer()
        # Reconcile the two indexes on startup so a crash mid-ingestion cannot
        # leave the sparse index pointing at chunks the dense index no longer has.
        self.sync_indexes()

    # ------------------------------------------------------------------ #
    # Dense <-> sparse consistency
    # ------------------------------------------------------------------ #
    def sync_indexes(self) -> Dict[str, int]:
        """Reconcile BM25 with Chroma. Returns a small report.

        Drops sparse chunks whose ``source_id`` is no longer present in Chroma
        (e.g. a document was deleted while the process was down) and, if the
        sparse index is empty while Chroma is not, rebuilds it from Chroma's
        stored documents. This makes either store safely reconstructible.
        """
        report = {"dropped_sources": 0, "rebuilt": 0}
        try:
            dense_meta = self.collection.get(include=["metadatas"])
            dense_sources = {
                (m or {}).get("source_id")
                for m in dense_meta.get("metadatas", [])
                if (m or {}).get("source_id")
            }
        except Exception:
            return report

        stale = [s for s in self.bm25_indexer.source_ids() if s not in dense_sources]
        for s in stale:
            self.bm25_indexer.remove_document(s, save=False)
        report["dropped_sources"] = len(stale)

        if not self.bm25_indexer.corpus and dense_sources:
            report["rebuilt"] = self.rebuild_bm25_from_chroma()
        elif stale:
            self.bm25_indexer.save()
        return report

    def rebuild_bm25_from_chroma(self) -> int:
        """Rebuild the sparse index from the chunks stored in Chroma."""
        try:
            dense = self.collection.get(include=["documents", "metadatas"])
        except Exception:
            return 0
        docs = dense.get("documents") or []
        metas = dense.get("metadatas") or []
        ids = dense.get("ids") or []
        rebuilt = []
        for i, text in enumerate(docs):
            meta = metas[i] if i < len(metas) else {}
            rebuilt.append({
                "chunk_id": ids[i] if i < len(ids) else f"rebuilt_{i}",
                "text": text,
                "source_id": (meta or {}).get("source_id", ""),
                "file_name": (meta or {}).get("file_name", ""),
                "source_type": (meta or {}).get("source_type", ""),
                "chunk_index": (meta or {}).get("chunk_index", 1),
                "doc_authority": (meta or {}).get("doc_authority", 0.0),
                "doc_title": (meta or {}).get("doc_title", ""),
                "status": (meta or {}).get("status", "current"),
                "page": (meta or {}).get("page", 0),
                "page_end": (meta or {}).get("page_end", 0),
                "section": (meta or {}).get("section", ""),
                "parent_id": (meta or {}).get("parent_id", ""),
                "parent_text": (meta or {}).get("parent_text", text),
                "metadata": meta or {},
            })
        if rebuilt:
            self.bm25_indexer.add_chunks(rebuilt, save=True)
        return len(rebuilt)

    def index_chunks(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return 0

        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source_id": c["source_id"],
                "file_name": c["file_name"],
                "source_type": c["source_type"],
                "chunk_index": c["chunk_index"],
                "word_count": c["word_count"],
                "parent_id": c["parent_id"],
                "parent_text": c["parent_text"],
                "doc_authority": c.get("doc_authority", 0.0),
                "doc_title": c.get("doc_title", ""),
                "status": c.get("status", "current"),
                "page": int(c.get("page") or 0),
                "page_end": int(c.get("page_end") or 0),
                "section": c.get("section") or "",
            }
            for c in chunks
        ]

        # The document title is part of what gets embedded (not of the stored
        # text), so a chunk that only says "the ceiling is 2500" is still tied to
        # the benefit it belongs to.
        embed_inputs = [
            f"{c.get('doc_title', '')}\n{c['text']}".strip() for c in chunks
        ]
        dense_embeddings, _ = self.embedder.embed_texts(embed_inputs)
        if not (dense_embeddings and len(dense_embeddings) == len(ids) and len(dense_embeddings[0]) > 0):
            # Never write placeholder vectors: they would silently poison the
            # dense index. Fail loudly so the problem is fixed before indexing.
            raise RuntimeError(
                "Embedding model is unavailable; refusing to index placeholder vectors. "
                "Install/load BGE-M3 and re-run ingestion."
            )
        self.collection.upsert(ids=ids, embeddings=dense_embeddings, documents=documents, metadatas=metadatas)

        # add_chunks replaces any chunk_id already present and persists the index,
        # so Chroma and BM25 stay in lock-step across re-ingestion and restarts.
        self.bm25_indexer.add_chunks(chunks)
        bump_kb_version()  # invalidates cached answers built from the old corpus
        return len(chunks)

    def delete_document_chunks(self, source_id: str):
        """Delete a document from *both* indexes (previously Chroma-only)."""
        try:
            self.collection.delete(where={"source_id": source_id})
        except Exception:
            pass
        try:
            self.bm25_indexer.remove_document(source_id)
        except Exception:
            pass
        bump_kb_version()


class IngestionPipeline:
    def __init__(self):
        self.chunker = TextChunker()
        self.indexer = ChromaIndexer()

    def process_file(self, file_path: Path) -> Dict[str, Any]:
        file_path = Path(file_path).resolve()
        ext = file_path.suffix.lower()

        file_sha = self._sha256_of_file(file_path)

        if ext in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            clean_text = clean_document_text(raw_text)
            doc_dict = {
                "source_id": f"text_{file_path.stem}",
                "file_name": file_path.name,
                "source_type": "text",
                "content_hash": file_sha,
                "full_text": clean_text,
                "total_pages": 1,
                "doc_authority": lookup_doc_authority(file_path.name),
            }
        elif ext == ".pdf":
            raw_text, parsed_md_path, total_pages = parse_and_save_pdf_vision(file_path)
            clean_text = clean_document_text(raw_text)

            doc_dict = {
                "source_id": f"pdf_{file_path.stem}",
                "file_name": file_path.name,
                "source_type": "pdf",
                "content_hash": file_sha,
                "total_pages": total_pages,
                "full_text": clean_text,
                "parsed_md_path": str(parsed_md_path),
                "doc_authority": lookup_doc_authority(file_path.name),
            }
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        chunks = self.chunker.chunk_text(doc_dict)
        indexed_cnt = self.indexer.index_chunks(chunks)

        self.flush_memory()

        return {"document": doc_dict, "chunks_count": len(chunks), "indexed_count": indexed_cnt}

    @staticmethod
    def _sha256_of_file(file_path: Path) -> str:
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                sha256.update(chunk)
        return sha256.hexdigest()

    def flush_memory(self):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()
