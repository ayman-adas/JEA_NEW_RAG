"""Knowledge-base ingestion: clean -> profile -> chunk -> embed -> index (Chroma + BM25).

Heavy libraries (chromadb, FlagEmbedding, torch) are imported only when an index or
the embedder is actually created, so the chunker and helpers stay cheap to import.
"""

from __future__ import annotations

import bisect
import gc
import hashlib
import logging
import re
import shutil
import threading
import unicodedata
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.cache_db.kb_version import bump_kb_version
from src.core.devices import INFERENCE_LOCK
from src.config import (
    BASE_DIR,
    BGE_M3_MODEL_NAME,
    CHILD_CHUNK_TOKENS,
    CHILD_OVERLAP_TOKENS,
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    CONVERTED_DIR,
    EMBEDDER_DEVICE,
    LLM_API_KEY,
    LLM_BASE_URL,
    PARENT_CHUNK_TOKENS,
    TEXTS_DIR,
    USE_FP16,
    VISION_MODEL,
)
from src.kb_ingestor.doc_catalog import get_catalog, make_doc_title, profile_document
from src.normalization import light_clean_arabic, normalize_arabic

logger = logging.getLogger(__name__)

__all__ = [
    "BGEM3Embedder", "ChromaIndexer", "IngestionPipeline", "TextChunker",
    "clean_document_text", "make_doc_title", "source_id_for",
]


def source_id_for(path: Path) -> str:
    """One identity per document, whatever folder or extension it came from."""
    return f"doc_{Path(path).stem}"


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def fix_reversed_arabic_text(text: str) -> str:
    """Repair lines extracted in visual (reversed) order from legacy PDF text layers."""
    if not text:
        return text
    try:
        from bidi.algorithm import get_display
    except ImportError:
        get_display = None

    fixed_lines = []
    for line in text.splitlines():
        if not line.strip():
            fixed_lines.append(line)
            continue
        # Presentation-form glyphs only come out of a broken text layer.
        if get_display and re.search(r"[\uFE70-\uFEFE\uFB50-\uFDFF]", line):
            try:
                fixed_lines.append(unicodedata.normalize("NFKC", get_display(line)))
                continue
            except Exception:
                pass
        if re.search(r"[\u0600-\u06FF]", line):
            if re.search(r"\b[اأإآ]ل[ء-ي]+\b", line) is None and re.search(r"\b[ء-ي]+لا\b", line):
                rev = line[::-1]
                rev = rev.replace("(", "TEMP_L").replace(")", "(").replace("TEMP_L", ")")
                rev = rev.replace("[", "TEMP_BL").replace("]", "[").replace("TEMP_BL", "]")
                fixed_lines.append(rev)
                continue
        fixed_lines.append(line)
    return "\n".join(fixed_lines)


def clean_document_text(text: str) -> str:
    if not text:
        return ""
    text = fix_reversed_arabic_text(text)
    cleaned = re.sub(r"\(?cid:\d+\)?", "", text)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    # Keep the original spelling (the model reads it and users see it); letter
    # folding is applied only to search keys. Line breaks must survive: the chunker
    # splits on paragraphs, articles and tables.
    return light_clean_arabic(cleaned)


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
class _ChunkLocator:
    """Finds the page and hierarchical section breadcrumbs a chunk came from, so answers can cite them."""

    _PAGE_RE = re.compile(r"<!--\s*=+\s*Page\s+(\d+)\s*=+\s*-->")
    _HEADING_RE = re.compile(r"^[ \t]*(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
    _ARTICLE_RE = re.compile(r"^[ \t]*\**[ \t]*(المادة\s*[\(\[]?\s*\d+\s*[\)\]]?)", re.MULTILINE)
    _SUBTITLE_RE = re.compile(r"^[ \t]*([أ-ي]\s*[-–—\.].+?|[0-9]+[\.\-\)].+?|\*{0,2}(?:أولاً|ثانياً|ثالثاً|رابعاً|خامساً|سادساً|سابعاً|ثامناً|تاسعاً|عاشراً)[:\s].+?|البرنامج\s+(?:الأول|الثاني|الثالث|الرابع)[:\s].+?|بوليصة\s+الوالدين[:\s].+?)[ \t]*$", re.MULTILINE)

    def __init__(self, text: str, doc_title: str = ""):
        self.text = text
        self.cursor = 0
        self.pages = [(m.start(), int(m.group(1))) for m in self._PAGE_RE.finditer(text)]
        title = normalize_arabic(doc_title or "")
        marks: List[Tuple[int, int, str]] = []
        for m in self._HEADING_RE.finditer(text):
            lbl = m.group(2).replace("*", "").strip()
            if normalize_arabic(lbl) != title:
                marks.append((m.start(), len(m.group(1)), lbl))
        for m in self._ARTICLE_RE.finditer(text):
            lbl = re.sub(r"\s+", " ", m.group(1)).strip()
            if normalize_arabic(lbl) != title:
                marks.append((m.start(), 3, lbl))
        for m in self._SUBTITLE_RE.finditer(text):
            lbl = m.group(1).replace("*", "").strip()
            if normalize_arabic(lbl) != title and len(lbl) < 120:
                marks.append((m.start(), 4, lbl))
        self.marks = sorted(marks, key=lambda x: x[0])
        self.mark_offsets = [s for s, _, _ in self.marks]
        self.page_offsets = [s for s, _ in self.pages]

        # Precompute hierarchical breadcrumb path for each milestone once in O(H)
        self.precomputed_breadcrumbs = []
        active = {}
        for start, level, label in self.marks:
            active[level] = label
            for deeper in [lvl for lvl in list(active.keys()) if lvl > level]:
                del active[deeper]
            parts = [active[k] for k in sorted(active.keys()) if active[k]]
            unique_parts = []
            for p in parts:
                if not unique_parts or unique_parts[-1] != p:
                    unique_parts.append(p)
            self.precomputed_breadcrumbs.append(" > ".join(unique_parts) if unique_parts else "")

    def _page_at(self, pos: int) -> int:
        if not self.pages:
            return 0
        idx = bisect.bisect_right(self.page_offsets, pos) - 1
        return self.pages[idx][1] if idx >= 0 else 0

    def _section_at(self, pos: int, end: int) -> str:
        if not self.marks:
            return ""
        idx = bisect.bisect_right(self.mark_offsets, pos) - 1
        if idx >= 0:
            return self.marks[idx][2]
        next_idx = bisect.bisect_left(self.mark_offsets, pos)
        if next_idx < len(self.marks) and self.marks[next_idx][0] <= end:
            return self.marks[next_idx][2]
        return ""

    def _breadcrumb_before(self, pos: int) -> str:
        if not self.marks:
            return ""
        idx = bisect.bisect_right(self.mark_offsets, pos) - 1
        return self.precomputed_breadcrumbs[idx] if idx >= 0 else ""

    def locate(self, chunk: str):
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        if not lines:
            return {"page": 0, "page_end": 0, "section": ""}
        probe = next((ln for ln in lines if not ln.startswith("|")), None) or (lines[2] if len(lines) > 2 else lines[0])
        first, last = probe[:80], lines[-1][-60:]
        pos = self.text.find(first, self.cursor)
        if pos < 0:
            pos = self.text.find(first)
        if pos < 0:
            return {"page": 0, "page_end": 0, "section": ""}
        self.cursor = pos
        end = self.text.find(last, pos)
        end = end + len(last) if end >= 0 else pos
        page = self._page_at(pos)
        section = self._section_at(pos, end)
        breadcrumbs = self._breadcrumb_before(pos)
        return {
            "page": page,
            "page_end": self._page_at(end) or page,
            "section": section,
            "breadcrumbs": breadcrumbs,
        }


class TextChunker:
    """Structure-aware parent/child chunker.

    * Units are paragraphs, legal articles ("المادة (N)"), headings and tables; a child
      chunk is packed from whole units, so it never straddles two unrelated clauses.
    * Tables (Markdown or HTML) larger than a child are split into row groups that each
      repeat the header row, so every piece of a fee table still says what its columns mean.
    * Oversized paragraphs are split on sentence / line boundaries.
    * A parent is the exact span of consecutive units covered by its children (no
      duplicated overlap), giving the answer model the surrounding context.
    """

    _PAGE_RE = re.compile(r"<!--\s*=+\s*Page\s+\d+\s*=+\s*-->")
    _ARTICLE_RE = re.compile(r"^\s*\**\s*المادة\s*[\(\[]?\s*\d+")
    _HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
    _HTML_TABLE_RE = re.compile(r"<table\b.*?</table\s*>", re.IGNORECASE | re.DOTALL)
    _SENTENCE_RE = re.compile(r"(?<=[\.\!\?؟؛:])\s+|\n")

    def __init__(
        self,
        parent_tokens: int = PARENT_CHUNK_TOKENS,
        parent_overlap_tokens: int = 0,
        child_tokens: int = CHILD_CHUNK_TOKENS,
        child_overlap_tokens: int = CHILD_OVERLAP_TOKENS,
    ):
        # Arabic is ~1.5 tokens per word.
        self.child_words = max(20, int(child_tokens / 1.5))
        self.child_overlap_words = max(0, int(child_overlap_tokens / 1.5))
        self.parent_words = max(self.child_words, int(parent_tokens / 1.5))

    @staticmethod
    def _wc(unit: str) -> int:
        return len(unit.split())

    # ---- segmentation -------------------------------------------------------
    def _segment_units(self, text: str) -> List[str]:
        units: List[str] = []
        cursor = 0
        for m in self._HTML_TABLE_RE.finditer(text):
            units.extend(self._split_blocks(text[cursor:m.start()]))
            units.extend(self._split_html_table(m.group(0)))
            cursor = m.end()
        units.extend(self._split_blocks(text[cursor:]))
        return [u for u in (self._PAGE_RE.sub("", u).strip() for u in units) if u]

    def _split_blocks(self, text: str) -> List[str]:
        text = self._PAGE_RE.sub("\n\n", text)
        out: List[str] = []
        for block in re.split(r"\n\s*\n", text):
            lines = [ln for ln in block.strip().split("\n")]
            if not lines or not lines[0].strip():
                continue
            current: List[str] = []
            table: List[str] = []

            def flush_text():
                if current:
                    out.extend(self._split_long("\n".join(current).strip()))
                    current.clear()

            def flush_table():
                if table:
                    out.extend(self._split_md_table(table))
                    table.clear()

            for line in lines:
                if line.lstrip().startswith("|"):
                    flush_text()
                    table.append(line.strip())
                    continue
                flush_table()
                if (self._ARTICLE_RE.match(line) or self._HEADING_RE.match(line)) and current:
                    flush_text()
                current.append(line)
            flush_text()
            flush_table()
        return [b for b in out if b.strip()]

    def _split_long(self, block: str) -> List[str]:
        limit = int(self.child_words * 1.5)
        if self._wc(block) <= limit:
            return [block]
        pieces, buf = [], []
        for sentence in (s.strip() for s in self._SENTENCE_RE.split(block)):
            if not sentence:
                continue
            if buf and self._wc(" ".join(buf + [sentence])) > self.child_words:
                pieces.append("\n".join(buf))
                buf = []
            buf.append(sentence)
        if buf:
            pieces.append("\n".join(buf))
        return pieces

    def _row_groups(self, header: List[str], rows: List[str], joiner: str = "\n") -> List[str]:
        head_words = self._wc(" ".join(header))
        budget = max(self.child_words - head_words, self.child_words // 3)
        groups, buf, words = [], [], 0
        for row in rows:
            rw = self._wc(row)
            if buf and words + rw > budget:
                groups.append(joiner.join(header + buf))
                buf, words = [], 0
            buf.append(row)
            words += rw
        if buf or not groups:
            groups.append(joiner.join(header + buf))
        return groups

    def _split_md_table(self, lines: List[str]) -> List[str]:
        if self._wc(" ".join(lines)) <= self.child_words:
            return ["\n".join(lines)]
        is_sep = [bool(re.fullmatch(r"\|?[\s:\-|]+\|?", ln)) for ln in lines]
        if len(lines) >= 2 and is_sep[1]:
            header, rows = lines[:2], lines[2:]
        else:
            header, rows = lines[:1], lines[1:]
        rows = [r for r, sep in zip(rows, is_sep[len(header):]) if not sep]
        return self._row_groups(header, rows)

    def _split_html_table(self, table: str) -> List[str]:
        if self._wc(re.sub(r"<[^>]+>", " ", table)) <= self.child_words:
            return [table]
        rows = re.findall(r"<tr\b.*?</tr\s*>", table, re.IGNORECASE | re.DOTALL)
        if len(rows) < 2:
            return [table]
        groups = self._row_groups([rows[0]], rows[1:], joiner="")
        return [f"<table>{g}</table>" for g in groups]

    # ---- packing ------------------------------------------------------------
    def _pack(self, units: List[str]) -> List[Tuple[int, int]]:
        """Greedy packing of units into child spans ``[start, end)`` with unit-level overlap."""
        spans: List[Tuple[int, int]] = []
        start, words, i = 0, 0, 0
        n = len(units)
        while i < n:
            uw = self._wc(units[i])
            if i > start and words + uw > self.child_words:
                spans.append((start, i))
                # Re-seed with trailing units for overlap (never the whole previous chunk).
                back, back_words = i, 0
                while back - 1 > start and back_words + self._wc(units[back - 1]) <= self.child_overlap_words:
                    back -= 1
                    back_words += self._wc(units[back])
                start, words = back, back_words
                continue
            words += uw
            i += 1
        if start < n:
            spans.append((start, n))
        return spans

    def _parents(self, spans: List[Tuple[int, int]], units: List[str]) -> List[Tuple[int, int]]:
        """Group consecutive child spans; returns the parent span for every child."""
        assignment: List[Tuple[int, int]] = []
        group: List[int] = []

        def flush():
            if group:
                span = (spans[group[0]][0], spans[group[-1]][1])
                assignment.extend([span] * len(group))
                group.clear()

        for idx, (_, end) in enumerate(spans):
            if group and self._wc(" ".join(units[spans[group[0]][0]:end])) > self.parent_words:
                flush()
            group.append(idx)
        flush()
        return assignment

    def chunk_text(self, document_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
        text = document_dict.get("full_text", "")
        if not text or not text.strip():
            return []
        source_id = document_dict.get("source_id", "doc_unknown")
        file_name = document_dict.get("file_name", "unknown")
        doc_title = document_dict.get("doc_title") or make_doc_title(file_name)

        units = self._segment_units(text)
        if not units:
            return []
        spans = self._pack(units)
        parents = self._parents(spans, units)
        parent_ids: Dict[Tuple[int, int], str] = {}
        locator = _ChunkLocator(text, doc_title)

        chunks: List[Dict[str, Any]] = []
        for idx, ((s, e), p_span) in enumerate(zip(spans, parents), start=1):
            child = "\n\n".join(units[s:e])
            parent_id = parent_ids.setdefault(p_span, f"{source_id}_p{len(parent_ids) + 1}")
            words = self._wc(child)
            chunk = {
                "doc_title": doc_title,
                "chunk_id": f"{source_id}_c{idx}",
                "source_id": source_id,
                "file_name": file_name,
                "source_type": document_dict.get("source_type", "text"),
                "chunk_index": idx,
                "text": child,
                "parent_id": parent_id,
                "parent_text": "\n\n".join(units[p_span[0]:p_span[1]]),
                "word_count": words,
                "estimated_tokens": int(words * 1.5),
            }
            chunk.update(locator.locate(child))
            chunks.append(chunk)
        return chunks


# --------------------------------------------------------------------------- #
# Embedding & indexing
# --------------------------------------------------------------------------- #
def flatten_markdown_table(text: str, context_prefix: str = "") -> str:
    """Render Markdown or HTML table rows into explicit natural Arabic statements linking headers to values."""
    if not text:
        return ""
    summaries: List[str] = []
    prefix = f"في {context_prefix}، " if context_prefix else ""

    # 1. HTML tables (produced by PDF/Excel converters or _split_html_table)
    if "<table" in text.lower() and "<tr" in text.lower():
        rows = re.findall(r"<tr\b[^>]*>(.*?)</tr\s*>", text, re.IGNORECASE | re.DOTALL)
        if len(rows) >= 2:
            def _cells(row_html: str) -> List[str]:
                raw = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]\s*>", row_html, re.IGNORECASE | re.DOTALL)
                return [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip() for c in raw]
            clean_heads = _cells(rows[0])
            if len(clean_heads) >= 2:
                for r in rows[1:]:
                    cells = _cells(r)
                    if len(cells) < 2:
                        continue
                    row_label = cells[0] or "-"
                    details = [
                        f"{h}: {v}"
                        for h, v in zip(clean_heads[1:], cells[1:])
                        if h and v and v != "-"
                    ]
                    if details:
                        row_head = f"{clean_heads[0]} ({row_label})" if clean_heads[0] else row_label
                        summaries.append(f"• {prefix}{row_head} — " + "، ".join(details))
        if summaries:
            return "\n".join(summaries)

    # 2. Markdown tables
    if "|" not in text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    table_lines = [ln for ln in lines if ln.startswith("|") and ln.endswith("|")]
    if len(table_lines) < 2:
        return ""
    is_sep = [bool(re.fullmatch(r"\|?[\s:\-|]+\|?", ln)) for ln in table_lines]
    if len(table_lines) >= 2 and is_sep[1]:
        header_line = table_lines[0]
        row_lines = [r for r, sep in zip(table_lines[2:], is_sep[2:]) if not sep]
    else:
        header_line = table_lines[0]
        row_lines = [r for r, sep in zip(table_lines[1:], is_sep[1:]) if not sep]

    # Preserve empty cells so column alignment never shifts
    clean_heads = [c.strip() for c in header_line.strip("|").split("|")]
    if len(clean_heads) < 2:
        return ""

    for r in row_lines:
        cells = [c.strip() for c in r.strip("|").split("|")]
        if not cells or len(cells) < 2:
            continue
        row_label = cells[0] or "-"
        details = []
        for h, v in zip(clean_heads[1:], cells[1:]):
            if h and v and v != "-":
                details.append(f"{h}: {v}")
        if details:
            row_head = f"{clean_heads[0]} ({row_label})" if clean_heads[0] else row_label
            summaries.append(f"• {prefix}{row_head} — " + "، ".join(details))
    return "\n".join(summaries)


def embedding_input(chunk: Dict[str, Any]) -> str:
    """Title, hierarchical breadcrumbs, contextual parent lead-in, and verbalized table rows."""
    crumbs = chunk.get("breadcrumbs", "") or chunk.get("section", "")
    head = " - ".join(p for p in (chunk.get("doc_title", ""), crumbs) if p)
    body = chunk.get("text", "")
    parent = chunk.get("parent_text", "")

    # Contextual Retrieval (zero-cost): if child is a continuation inside a longer parent, prepend parent lead-in
    context_lead = ""
    if parent and body and not parent.lstrip().startswith(body.lstrip()[:60]):
        first_line = next((ln.strip() for ln in parent.splitlines() if ln.strip() and not ln.strip().startswith("|")), "")
        if first_line and first_line not in body[:180]:
            context_lead = f"[سياق: {first_line[:160]}]"

    flat = flatten_markdown_table(body, context_prefix=crumbs or chunk.get("doc_title", ""))
    parts = [p for p in (head, context_lead, body, flat) if p]
    return "\n".join(parts).strip()


class BGEM3Embedder:
    _instance = None
    _lock = INFERENCE_LOCK

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                instance = super(BGEM3Embedder, cls).__new__(cls)
                instance.model = None
                instance._emb_cache = OrderedDict()
                instance._emb_cache_lock = threading.Lock()
                instance._load_model()
                cls._instance = instance
        return cls._instance

    def _load_model(self):
        from src.core.devices import pick_device

        self.device = pick_device(EMBEDDER_DEVICE)
        onnx_dir = BASE_DIR / "models" / "bge-m3-int8"
        if onnx_dir.exists() and any(onnx_dir.iterdir()):
            try:
                import torch
                if not hasattr(torch, "rms_norm"):
                    torch.rms_norm = lambda x, *a, **k: x
                if not hasattr(torch, "int4"):
                    torch.int4 = torch.int8
                if not hasattr(torch, "uint4"):
                    torch.uint4 = torch.uint8
                from optimum.onnxruntime import ORTModelForFeatureExtraction
                from transformers import AutoTokenizer
                from src.core.devices import pick_onnx_provider

                provider = pick_onnx_provider(self.device)
                logger.info("Loading ONNX INT8 BGE-M3 from %s (provider=%s)", onnx_dir, provider)
                self._onnx_tokenizer = AutoTokenizer.from_pretrained(str(onnx_dir))
                # Auto-detect the ONNX file name: prefer model.onnx, fall back to
                # model_quantized.onnx or any other .onnx file present in the dir.
                _onnx_candidates = list(onnx_dir.glob("*.onnx"))
                _preferred = onnx_dir / "model.onnx"
                if _preferred.exists():
                    _onnx_file_name = "model.onnx"
                elif _onnx_candidates:
                    _onnx_file_name = _onnx_candidates[0].name
                    logger.info("model.onnx not found; using '%s'", _onnx_file_name)
                else:
                    raise FileNotFoundError(f"No .onnx files found in {onnx_dir}")
                try:
                    self._onnx_model = ORTModelForFeatureExtraction.from_pretrained(
                        str(onnx_dir), file_name=_onnx_file_name, provider=provider
                    )
                except Exception as gpu_exc:
                    if provider != "CPUExecutionProvider":
                        logger.warning("ONNX BGE-M3 %s failed (%s); falling back to CPUExecutionProvider.", provider, gpu_exc)
                        self._onnx_model = ORTModelForFeatureExtraction.from_pretrained(
                            str(onnx_dir), file_name=_onnx_file_name, provider="CPUExecutionProvider"
                        )
                    else:
                        raise
                self._is_onnx = True
                self.model = True
                return
            except Exception as exc:
                logger.warning("Could not load ONNX BGE-M3 (%s); falling back to PyTorch.", exc)

        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            logger.warning("BGE-M3 unavailable (%s); dense search disabled.", exc)
            return
        try:
            from src.core.devices import pick_device

            device = pick_device(EMBEDDER_DEVICE)
            logger.info("Loading BGE-M3 '%s' on %s", BGE_M3_MODEL_NAME, device)
            self.model = BGEM3FlagModel(BGE_M3_MODEL_NAME, use_fp16=USE_FP16 and device == "cuda", devices=device)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load BGE-M3 (%s); dense search disabled.", exc)
            self.model = None

    def is_available(self) -> bool:
        return self.model is not None

    @staticmethod
    def _emb_cache_key(text: str, max_length: int) -> Tuple[int, str]:
        norm = normalize_arabic(text or "").lower()
        norm = re.sub(r"[\s\?\؟\!\.\,\،\;\:\-_\'\"\(\)\[\]]+", " ", norm).strip()
        return (max_length, norm)

    def _compute_dense_batch(self, texts: List[str], max_length: int) -> Tuple[List[List[float]], List[Dict[str, float]]]:
        if getattr(self, "_is_onnx", False):
            import numpy as np
            batch_size = 8
            all_vecs: List[List[float]] = []
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                with self._lock:
                    inputs = self._onnx_tokenizer(
                        batch, padding=True, truncation=True, max_length=max_length, return_tensors="np"
                    )
                    hidden = self._onnx_model(**inputs).last_hidden_state
                # BGE-M3 uses CLS pooling (index 0), matching FlagEmbedding BGEM3FlagModel
                vecs = hidden[:, 0].astype(np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
                vecs = vecs / norms
                all_vecs.extend(vecs.tolist())
            return all_vecs, []
        with self._lock:
            out = self.model.encode(
                texts, batch_size=8, max_length=max_length,
                return_dense=True, return_sparse=False, return_colbert_vecs=False,
            )
        return out["dense_vecs"].tolist(), out.get("lexical_weights", [])

    def embed_texts(self, texts: List[str], max_length: int = 1024) -> Tuple[List[List[float]], List[Dict[str, float]]]:
        if not texts or not self.model:
            return [], []
        # Use 2048-entry normalized LRU cache for query-time calls (skip for large ingestion batches)
        if len(texts) > 16:
            return self._compute_dense_batch(texts, max_length)

        from collections import OrderedDict
        if not hasattr(self, "_emb_cache"):
            self._emb_cache = OrderedDict()
            self._emb_cache_lock = threading.Lock()

        results: List[Optional[List[float]]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        keys = [self._emb_cache_key(t, max_length) for t in texts]

        with self._emb_cache_lock:
            for i, k in enumerate(keys):
                if k in self._emb_cache:
                    self._emb_cache.move_to_end(k)
                    results[i] = self._emb_cache[k]
                else:
                    missing_indices.append(i)
                    missing_texts.append(texts[i])

        if not missing_texts:
            return [r for r in results if r is not None], []

        new_vecs, sparse = self._compute_dense_batch(missing_texts, max_length)
        with self._emb_cache_lock:
            for idx, vec in zip(missing_indices, new_vecs):
                k = keys[idx]
                self._emb_cache[k] = vec
                self._emb_cache.move_to_end(k)
                if len(self._emb_cache) > 2048:
                    self._emb_cache.popitem(last=False)
                results[idx] = vec
        return [r for r in results if r is not None], sparse if len(missing_texts) == len(texts) else []

    def embed_single_text(self, text: str, max_length: int = 128) -> Optional[List[float]]:
        if not text or not text.strip():
            raise ValueError("Cannot embed empty or blank text string.")
        dense, _ = self.embed_texts([text], max_length=max_length)
        return dense[0] if dense and dense[0] else None


class ChromaIndexer:
    def __init__(self):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        from src.pipeline.stage_02_retrieve.bm25_search import BM25Indexer

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_PERSIST_DIR), settings=ChromaSettings(anonymized_telemetry=False))
        try:
            import chromadb.telemetry.product.posthog as _chroma_ph
            _chroma_ph.Posthog.capture = lambda *args, **kwargs: None
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "description": "Guild Knowledge Base BGE-M3 Embeddings"},
        )
        self.embedder = BGEM3Embedder()
        self.bm25_indexer = BM25Indexer()
        self.sync_indexes()

    def sync_indexes(self) -> Dict[str, int]:
        """Reconcile BM25 with Chroma (drop sparse chunks of deleted docs, rebuild if empty)."""
        report = {"dropped_sources": 0, "rebuilt": 0}
        try:
            dense_meta = self.collection.get(include=["metadatas"])
            dense_sources = {(m or {}).get("source_id") for m in dense_meta.get("metadatas", []) if (m or {}).get("source_id")}
        except Exception:
            return report
        stale = [s for s in self.bm25_indexer.source_ids() if s not in dense_sources]
        for s in stale:
            self.bm25_indexer.remove_document(s, save=False)
        report["dropped_sources"] = len(stale)
        bm25_sources = set(self.bm25_indexer.source_ids())
        missing_bm25 = dense_sources - bm25_sources
        if not self.bm25_indexer.corpus and dense_sources:
            report["rebuilt"] = self.rebuild_bm25_from_chroma()
        elif missing_bm25:
            # Backfill any Chroma-indexed documents missing from BM25 (e.g., partial ingest).
            rebuilt_missing = []
            full_dense = self.collection.get(include=["documents", "metadatas"])
            for i, text in enumerate(full_dense.get("documents") or []):
                meta = (full_dense.get("metadatas") or [{}])[i] or {}
                if meta.get("source_id") in missing_bm25:
                    rebuilt_missing.append({
                        **meta,
                        "chunk_id": full_dense["ids"][i],
                        "text": text,
                        "parent_text": meta.get("parent_text", text),
                        "metadata": meta,
                    })
            if rebuilt_missing:
                self.bm25_indexer.add_chunks(rebuilt_missing, save=True)
            report["rebuilt"] = len(rebuilt_missing)
        elif stale:
            self.bm25_indexer.save()
        return report

    def rebuild_bm25_from_chroma(self) -> int:
        try:
            dense = self.collection.get(include=["documents", "metadatas"])
        except Exception:
            return 0
        rebuilt = []
        for i, text in enumerate(dense.get("documents") or []):
            meta = (dense.get("metadatas") or [{}])[i] or {}
            rebuilt.append({**meta, "chunk_id": dense["ids"][i], "text": text,
                            "parent_text": meta.get("parent_text", text), "metadata": meta})
        if rebuilt:
            self.bm25_indexer.add_chunks(rebuilt, save=True)
        return len(rebuilt)

    def index_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        if not chunks:
            return 0
        keys = ("source_id", "file_name", "source_type", "chunk_index", "word_count",
                "parent_id", "parent_text", "doc_title", "section")
        metadatas = [
            {**{k: c.get(k, "") for k in keys}, "page": int(c.get("page") or 0), "page_end": int(c.get("page_end") or 0)}
            for c in chunks
        ]
        dense, _ = self.embedder.embed_texts([embedding_input(c) for c in chunks])
        if not (dense and len(dense) == len(chunks) and len(dense[0]) > 0):
            logger.warning("BGE-M3 unavailable; indexing with placeholder dense vectors.")
            dense = [[0.0] * 1024 for _ in chunks]
        self.collection.upsert(ids=[c["chunk_id"] for c in chunks], embeddings=dense,
                               documents=[c["text"] for c in chunks], metadatas=metadatas)
        self.bm25_indexer.add_chunks(chunks)
        bump_kb_version()
        return len(chunks)

    def delete_document_chunks(self, source_id: str):
        try:
            self.collection.delete(where={"source_id": source_id})
        except Exception:
            pass
        try:
            self.bm25_indexer.remove_document(source_id)
        except Exception:
            pass
        bump_kb_version()


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class IngestionPipeline:
    def __init__(self):
        self.chunker = TextChunker()
        self.indexer = ChromaIndexer()
        self.catalog = get_catalog()

    def ingest_text(self, file_path: Path, raw_text: str, *, file_sha: str, source_type: str = "text") -> Dict[str, Any]:
        """Profile, chunk and (re)index one official document."""
        file_path = Path(file_path)
        source_id = source_id_for(file_path)
        clean_text = clean_document_text(raw_text)

        profile = self.catalog.cached_profile(source_id, file_sha) or profile_document(file_path.name, clean_text)
        self.catalog.upsert(source_id, profile, file_name=file_path.name, content_hash=file_sha)

        doc_dict = {
            "source_id": source_id,
            "file_name": file_path.name,
            "source_type": source_type,
            "content_hash": file_sha,
            "full_text": clean_text,
            "doc_title": profile.get("title") or make_doc_title(file_path.name),
            "total_pages": max(1, len(re.findall(r"<!--\s*=+\s*Page\s+\d+", clean_text))),
            "text_path": str(file_path.resolve()),
        }
        chunks = self.chunker.chunk_text(doc_dict)
        # Old chunks must go first: a shorter new version would otherwise leave stale tail chunks.
        self.indexer.delete_document_chunks(source_id)
        indexed = self.indexer.index_chunks(chunks)
        return {"document": doc_dict, "chunks_count": len(chunks), "indexed_count": indexed}

    def process_file(self, file_path: Path) -> Dict[str, Any]:
        """Ingest a ``.md`` / ``.txt`` file, convert a ``.pdf`` with vision, or convert an Excel (.xlsx, .xls, .csv)."""
        file_path = Path(file_path).resolve()
        ext = file_path.suffix.lower()
        if ext in (".txt", ".md"):
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            result = self.ingest_text(file_path, raw, file_sha=self._sha256_of_file(file_path))
        elif ext == ".pdf":
            result = self._process_pdf(file_path)
        elif ext in (".xlsx", ".xlsm", ".xls", ".csv"):
            result = self._process_excel(file_path)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")
        self.flush_memory()
        return result

    def _process_excel(self, excel_path: Path) -> Dict[str, Any]:
        from src.kb_ingestor.excel_converter import convert_excel_to_markdown

        md_path = convert_excel_to_markdown(excel_path, CONVERTED_DIR)
        target = TEXTS_DIR / md_path.name
        shutil.copy2(md_path, target)
        result = self.ingest_text(
            target,
            target.read_text(encoding="utf-8"),
            file_sha=self._sha256_of_file(excel_path),
            source_type="excel",
        )
        result["document"]["parsed_md_path"] = str(target)
        return result

    def _process_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        from src.kb_ingestor.pdf_converter import blocking_pages, convert_pdf

        review = convert_pdf(pdf_path, CONVERTED_DIR, api_key=LLM_API_KEY, model=VISION_MODEL,
                             provider="openai", base_url=LLM_BASE_URL)
        md_path = CONVERTED_DIR / f"{pdf_path.stem}.md"
        flagged = [] if review.get("skipped") else blocking_pages(review)
        if flagged:
            logger.warning("%s: pages %s need human review (see %s)", pdf_path.name, flagged,
                           md_path.with_suffix(".review.json"))
        target = TEXTS_DIR / md_path.name
        shutil.copy2(md_path, target)
        result = self.ingest_text(target, target.read_text(encoding="utf-8"),
                                  file_sha=self._sha256_of_file(pdf_path), source_type="pdf")
        result["document"]["parsed_md_path"] = str(target)
        result["pages_to_review"] = flagged
        return result

    def remove_document(self, file_path: Path) -> None:
        source_id = source_id_for(file_path)
        self.indexer.delete_document_chunks(source_id)
        self.catalog.remove(source_id)

    @staticmethod
    def _sha256_of_file(file_path: Path) -> str:
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                sha256.update(block)
        return sha256.hexdigest()

    def flush_memory(self):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()
