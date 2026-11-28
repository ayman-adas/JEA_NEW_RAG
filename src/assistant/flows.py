"""Expected-behaviour library parsed from the member-services scenarios document.

The scenarios document (``data/flows/*.md``) defines how the assistant must act:
general rules, a hand-off template, and ~200 model dialogues grouped by department,
each with a status:

  * «منشور على الموقع»   - the facts in the dialogue are published by the guild;
  * «يلزم تأكيد النقابة» - facts not confirmed: behaviour example only;
  * «تحويل لموظف»        - the assistant cannot decide: it hands off to staff.

Dialogues are retrieved as *examples of behaviour* for the answer model. Facts from a
dialogue (and from published reference tables in the section text) may be used as
evidence only when the status is «منشور على الموقع» and no official document covers
the question - the answer composer enforces that priority.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import FLOW_VECTORS_PATH, FLOWS_DIR
from src.normalization import normalize_arabic, stem_tokens

logger = logging.getLogger(__name__)

PUBLISHED = "published"
NEEDS_CONFIRMATION = "needs_confirmation"
HANDOFF = "handoff"
_STATUS = {"منشور على الموقع": PUBLISHED, "يلزم تأكيد النقابة": NEEDS_CONFIRMATION, "تحويل لموظف": HANDOFF}

_SECTION_RE = re.compile(r"^##\s+(\d+)\.\s*(.+?)\s*$")
_SCENARIO_RE = re.compile(r"^###\s+([A-Z]{2,4}-\d{1,3})\s+(.+?)\s+\[([^\]]+)\]\s*$")
_TURN_RE = re.compile(r"^-\s+\*\*(.+?):?\*\*\s*:?\s*(.*)$")
_HANDOFF_RE = re.compile(r"^⇢\s*التحويل إلى\s*:\s*(.+)$")
_PAYLOAD_RE = re.compile(r"^ما يُ?رسَ?ل للموظف\s*:\s*(.+)$")
_MEMBER_ROLES = ("العضو", "member", "user")
_RULES_START = "قواعد يلتزم بها المساعد"
_TEMPLATE_START = "قالب التحويل إلى الموظف"
_INDEX_START = "فهرس الأقسام"
_APPENDIX_START = "ملاحظات على جودة المصادر"
_STAFF_SUMMARY_START = "الملخص الذي يصل إلى الموظف"  # internal staff template, not part of dialogue


@dataclass
class Flow:
    code: str
    title: str
    status: str
    section: str
    turns: List[Tuple[str, str]] = field(default_factory=list)  # ("member" | "assistant", text)
    handoff_to: str = ""
    handoff_payload: str = ""
    kind: str = "dialogue"  # "dialogue" | "reference" (published text/tables of a section)

    @property
    def citable(self) -> bool:
        return self.status == PUBLISHED

    def member_text(self) -> str:
        return " ".join(t for r, t in self.turns if r == "member")

    def search_text(self) -> str:
        if self.kind == "reference":
            return f"{self.section} {self.title} {self.turns[0][1] if self.turns else ''}"
        return f"{self.title} {self.member_text()}"

    def render(self) -> str:
        """The dialogue as shown to the answer model."""
        lines = [f"[{self.code}] {self.title} — {self.section}"]
        if self.kind == "reference":
            lines.append(self.turns[0][1] if self.turns else "")
            return "\n".join(lines)
        for role, text in self.turns:
            lines.append(f"{'العضو' if role == 'member' else 'المساعد'}: {text}")
        if self.handoff_to:
            lines.append(f"⇢ تحويل إلى: {self.handoff_to}" + (f" | يُرسل للموظف: {self.handoff_payload}" if self.handoff_payload else ""))
        return "\n".join(lines)

    def assistant_text(self) -> str:
        if self.kind == "reference":
            return self.turns[0][1] if self.turns else ""
        return "\n".join(t for r, t in self.turns if r == "assistant")


@dataclass
class FlowBook:
    rules: str = ""
    handoff_template: str = ""
    flows: List[Flow] = field(default_factory=list)
    source_name: str = ""

    @staticmethod
    def _handoff_departments(handoff_to: str) -> List[str]:
        name = re.split(r"\s*[\(（]", handoff_to)[0].strip(" .،")
        parts = [p.strip() for p in re.split(r"\s+(?:أو|ثم)\s+|،|؛", name)]
        # "الجهة المعنية" / "الدائرة المعنية بحسب موضوع السؤال" are placeholders, not departments.
        return [p for p in parts if p and not re.search(r"المعني[ةه]|المالك[ةه]|بحسب", p)]

    def departments(self) -> List[str]:
        """Hand-off targets named in the document (the routing table), most specific first."""
        seen: Dict[str, str] = {}
        for f in self.flows:
            for part in self._handoff_departments(f.handoff_to) if f.handoff_to else []:
                seen.setdefault(normalize_arabic(part), part)
        return sorted(seen.values())

    def routing(self) -> List[str]:
        """One line per department with the kinds of case the document hands off to it."""
        cases: Dict[str, List[str]] = {normalize_arabic(d): [] for d in self.departments()}
        names = {normalize_arabic(d): d for d in self.departments()}
        for f in self.flows:
            for part in self._handoff_departments(f.handoff_to) if f.handoff_to else []:
                titles = cases[normalize_arabic(part)]
                if f.title not in titles:
                    titles.append(f.title)
        return [f"{names[k]} — الحالات: {'؛ '.join(v)}" if v else names[k] for k, v in sorted(cases.items())]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("**", "")).strip()


def parse_flowbook(text: str, source_name: str = "") -> FlowBook:
    book = FlowBook(source_name=source_name)
    lines = text.splitlines()
    region = "head"
    rules: List[str] = []
    template: List[str] = []
    section = ""
    section_notes: List[str] = []
    current: Optional[Flow] = None
    sections_seen = 0

    def close_section():
        nonlocal section_notes
        note = "\n".join(section_notes).strip()
        if section and note:
            # Split long section text on table boundaries so each reference stays focused.
            blocks = re.split(r"\n(?=[^|\n][^\n]*\n\n?\|)", note)
            for i, block in enumerate(b.strip() for b in blocks if b.strip()):
                title = block.splitlines()[0][:120]
                # Section text carries no status of its own (and some of it is explicitly
                # unconfirmed), so it is context, never a citable fact.
                book.flows.append(Flow(
                    code=f"REF-{sections_seen:02d}-{i + 1}", title=_clean(title), status=NEEDS_CONFIRMATION,
                    section=section, turns=[("reference", block)], kind="reference",
                ))
        section_notes = []

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        label = stripped.lstrip("#* ").rstrip("* ")
        if label.startswith(_APPENDIX_START):
            region = "appendix"
        if region == "appendix":
            continue
        # Exit staff_summary block when a new scenario or section header is encountered.
        if region == "staff_summary" and (_SECTION_RE.match(stripped) or _SCENARIO_RE.match(stripped)):
            region = "section"
            # fall through to normal section/scenario processing below
        elif region == "staff_summary":
            continue  # skip all staff-summary lines
        if label.startswith(_RULES_START):
            region = "rules"
            continue
        if label.startswith(_TEMPLATE_START):
            region = "template"
            continue
        if label.startswith(_INDEX_START):
            region = "index"
            continue

        m = _SECTION_RE.match(stripped)
        if m:
            if current:
                book.flows.append(current)
                current = None
            close_section()
            sections_seen += 1
            section = _clean(m.group(2))
            region = "section"
            continue
        if region == "rules":
            if stripped:
                rules.append(f"- {stripped}")
            continue
        if region == "template":
            if stripped:
                template.append(stripped)
            continue
        if region != "section":
            continue

        m = _SCENARIO_RE.match(stripped)
        if m:
            if current:
                book.flows.append(current)
            status = _STATUS.get(m.group(3).strip(), NEEDS_CONFIRMATION)
            current = Flow(code=m.group(1), title=_clean(m.group(2)), status=status, section=section)
            continue

        if current is None:
            if stripped and not stripped.startswith("المصادر:"):
                section_notes.append(stripped)
            elif not stripped and section_notes and section_notes[-1] != "":
                section_notes.append("")
            continue

        # Staff-only summary block (e.g. "الملخص الذي يصل إلى الموظف") — skip entirely;
        # it is an internal handoff template, never part of the visible dialogue.
        if stripped.startswith(_STAFF_SUMMARY_START):
            region = "staff_summary"
            continue

        m = _TURN_RE.match(stripped)
        if m:
            role = "member" if any(r in m.group(1).lower() for r in _MEMBER_ROLES) else "assistant"
            current.turns.append((role, _clean(m.group(2))))
            continue
        m = _HANDOFF_RE.match(stripped)
        if m:
            current.handoff_to = _clean(m.group(1))
            continue
        m = _PAYLOAD_RE.match(stripped)
        if m:
            current.handoff_payload = _clean(m.group(1))
            continue
        if stripped and current.turns:
            # Continuation of the previous turn.
            role, text = current.turns[-1]
            current.turns[-1] = (role, f"{text} {_clean(stripped)}")

    if current:
        book.flows.append(current)
    close_section()
    book.rules = "\n".join(rules)
    book.handoff_template = "\n".join(template)
    return book


class FlowLibrary:
    """Search over the parsed flows (BM25-style lexical + optional dense vectors)."""

    def __init__(self, flows_dir: Path = FLOWS_DIR, use_dense: bool = True):
        self.flows_dir = Path(flows_dir)
        self.use_dense = use_dense
        self.book = FlowBook()
        self._tokens: List[Dict[str, int]] = []
        self._idf: Dict[str, float] = {}
        self._vectors = None
        self._signature = ""
        self._building_vectors = False
        self._lock = threading.RLock()
        self.reload()

    # ---- loading ------------------------------------------------------------
    def _files(self) -> List[Path]:
        return sorted(self.flows_dir.glob("*.md")) if self.flows_dir.exists() else []

    def _custom_flows_path(self) -> Path:
        return self.flows_dir / "custom_flows.json"

    def _load_custom_flows(self) -> List[Flow]:
        import json
        p = self._custom_flows_path()
        if not p.exists():
            return []
        try:
            items = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(items, list):
                return []
            out: List[Flow] = []
            for item in items:
                if not isinstance(item, dict) or not item.get("code"):
                    continue
                turns = [
                    (str(t[0]), str(t[1]))
                    for t in item.get("turns", [])
                    if isinstance(t, (list, tuple)) and len(t) >= 2
                ]
                out.append(Flow(
                    code=str(item["code"]).strip(),
                    title=str(item.get("title") or "").strip(),
                    status=str(item.get("status") or PUBLISHED),
                    section=str(item.get("section") or "مسارات مخصصة").strip(),
                    turns=turns,
                    handoff_to=str(item.get("handoff_to") or "").strip(),
                    handoff_payload=str(item.get("handoff_payload") or "").strip(),
                    kind=str(item.get("kind") or "dialogue"),
                ))
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load custom flows from %s: %s", p, exc)
            return []

    def save_custom_flow(self, flow_dict: Dict[str, Any]) -> Flow:
        import json
        code = str(flow_dict.get("code") or "").strip()
        if not code:
            raise ValueError("Flow code is required")
        p = self._custom_flows_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        existing: List[Dict[str, Any]] = []
        if p.exists():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = [x for x in loaded if isinstance(x, dict) and x.get("code") != code]
            except Exception:
                existing = []
        existing.append(flow_dict)
        p.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        self.reload(force=True)
        return self.get(code)  # type: ignore[return-value]

    def delete_custom_flow(self, code: str) -> bool:
        import json
        p = self._custom_flows_path()
        if not p.exists():
            return False
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(loaded, list):
                return False
            filtered = [x for x in loaded if isinstance(x, dict) and x.get("code") != code]
            if len(filtered) == len(loaded):
                return False
            p.write_text(json.dumps(filtered, ensure_ascii=False, indent=2), encoding="utf-8")
            self.reload(force=True)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to delete custom flow %s: %s", code, exc)
            return False

    def reload(self, force: bool = False) -> None:
        files = self._files()
        custom_path = self._custom_flows_path()
        sig_parts = [f.read_bytes() for f in files]
        if custom_path.exists():
            sig_parts.append(custom_path.read_bytes())
        signature = hashlib.sha256(b"".join(sig_parts)).hexdigest() if sig_parts else ""
        with self._lock:
            if signature == self._signature and not force:
                return
            book = FlowBook()
            for f in files:
                part = parse_flowbook(f.read_text(encoding="utf-8"), f.name)
                book.rules = "\n".join(x for x in (book.rules, part.rules) if x)
                book.handoff_template = book.handoff_template or part.handoff_template
                book.flows.extend(part.flows)
            custom_flows = self._load_custom_flows()
            if custom_flows:
                custom_codes = {cf.code for cf in custom_flows}
                book.flows = [fl for fl in book.flows if fl.code not in custom_codes]
                book.flows.extend(custom_flows)
            book.source_name = ", ".join(f.name for f in files)
            self.book = book
            self._signature = signature
            self._index_lexical()
            self._vectors = None
            logger.info("Loaded %d flows from %d file(s) (+%d custom)", len(book.flows), len(files), len(custom_flows))

    def _index_lexical(self) -> None:
        import math

        self._tokens = []
        df: Dict[str, int] = {}
        for f in self.book.flows:
            counts: Dict[str, int] = {}
            for t in stem_tokens(f.search_text()):
                counts[t] = counts.get(t, 0) + 1
            self._tokens.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        n = max(1, len(self._tokens))
        self._idf = {t: math.log((n - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}

    def _build_vectors_background(self) -> None:
        """Asynchronously compute and persist BGE-M3 dense embeddings for all flows."""
        try:
            import numpy as np
            from src.kb_ingestor.ingestion import BGEM3Embedder

            embedder = BGEM3Embedder()
            if not embedder.is_available():
                return
            flows = list(self.book.flows)
            if not flows:
                return
            texts = [f.search_text() for f in flows]
            # Fast batch encoding with capped sequence length for compact flow titles/turns
            if hasattr(embedder.model, "encode"):
                with embedder._lock:
                    out = embedder.model.encode(
                        texts, batch_size=16, max_length=256,
                        return_dense=True, return_sparse=False, return_colbert_vecs=False,
                    )
                dense = out["dense_vecs"].tolist()
            else:
                dense, _ = embedder.embed_texts(texts, max_length=256)
            vectors = np.asarray(dense, dtype="float32")
            vectors /= (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
            with self._lock:
                self._vectors = vectors
            cache = Path(FLOW_VECTORS_PATH)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps({"signature": self._signature, "vectors": vectors}))
            logger.info("Successfully cached %d flow vectors in background to %s", len(vectors), FLOW_VECTORS_PATH)
        except Exception as exc:
            logger.warning("Background flow vector computation failed: %s", exc)
        finally:
            self._building_vectors = False

    def warmup(self, wait: bool = False) -> Optional[Any]:
        """Pre-compute or load flow dense vectors during startup."""
        vecs = self._dense()
        if wait and vecs is None and getattr(self, "_building_vectors", False):
            # If requested on startup, wait briefly for background generation
            import time
            for _ in range(60):
                time.sleep(0.5)
                if self._vectors is not None and len(self._vectors):
                    return self._vectors
                if not getattr(self, "_building_vectors", False):
                    break
        return self._vectors

    def _dense(self):
        if not self.use_dense:
            return None
        if self._vectors is not None and len(self._vectors):
            return self._vectors
        try:
            import numpy as np
        except Exception:
            return None
        cache = Path(FLOW_VECTORS_PATH)
        try:
            if cache.exists():
                data = pickle.loads(cache.read_bytes())
                if data.get("signature") == self._signature:
                    self._vectors = data["vectors"]
                    return self._vectors
        except Exception:
            pass
        # Cache missing or stale: trigger asynchronous background generation so the turn
        # is never blocked, and use fast BM25 lexical ranking as seamless fallback.
        if not getattr(self, "_building_vectors", False):
            self._building_vectors = True
            threading.Thread(target=self._build_vectors_background, daemon=True, name="FlowVectorsBuilder").start()
        return None

    # ---- search -------------------------------------------------------------
    def search(self, queries: List[str], k: int = 4, exclude: Tuple[str, ...] = (),
               query_vectors=None) -> List[Tuple[Flow, float]]:
        """Best flows for any of ``queries`` (fused rank of lexical and dense scores)."""
        self.reload()
        flows = self.book.flows
        if not flows:
            return []
        rank_score: Dict[int, float] = {}

        for q in [q for q in queries if q and q.strip()]:
            q_tokens = set(stem_tokens(q))
            lex = []
            for i, counts in enumerate(self._tokens):
                s = sum(self._idf.get(t, 0.0) * (counts[t] / (counts[t] + 1.2)) for t in q_tokens if t in counts)
                if s > 0:
                    lex.append((s, i))
            for r, (_, i) in enumerate(sorted(lex, reverse=True)[:30]):
                rank_score[i] = rank_score.get(i, 0.0) + 1.0 / (60 + r)

        vectors = self._dense()
        if vectors is not None and len(vectors):
            import numpy as np

            if query_vectors is None:
                from src.kb_ingestor.ingestion import BGEM3Embedder

                dense, _ = BGEM3Embedder().embed_texts([q for q in queries if q and q.strip()])
                query_vectors = dense
            for qv in (query_vectors if query_vectors is not None else []):
                qv = np.asarray(qv, dtype="float32")
                qv /= (np.linalg.norm(qv) + 1e-9)
                sims = vectors @ qv
                for r, i in enumerate(np.argsort(-sims)[:30]):
                    rank_score[int(i)] = rank_score.get(int(i), 0.0) + 1.0 / (60 + r)

        ranked = sorted(rank_score.items(), key=lambda kv: kv[1], reverse=True)
        out: List[Tuple[Flow, float]] = []
        for i, score in ranked:
            if flows[i].code in exclude:
                continue
            out.append((flows[i], score))
            if len(out) >= k:
                break
        return out

    def get(self, code: str) -> Optional[Flow]:
        return next((f for f in self.book.flows if f.code == code), None)


_library: Optional[FlowLibrary] = None
_library_lock = threading.Lock()


def get_flow_library() -> FlowLibrary:
    global _library
    if _library is None:
        with _library_lock:
            if _library is None:
                _library = FlowLibrary()
    return _library
