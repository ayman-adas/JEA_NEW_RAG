"""Cross-encoder reranking (bge-reranker-v2-m3).

The score is the model's normalized query-passage relevance in [0, 1]. It orders
passages and drops clearly unrelated ones; it is not a probability that an answer
is correct. There is no per-file boost: which document governs a question is decided
by relevance and by the document catalog (current / superseded / draft), not by name.
"""

import logging
from typing import Any, Dict, List, Optional

from src.config import (
    BGE_RERANKER_MODEL_NAME,
    CROSS_ENCODER_MIN_SCORE,
    RERANK_CPU_MAX_CANDIDATES,
    RERANK_CPU_MAX_LENGTH,
    RERANKER_DEVICE,
    USE_FP16,
)
from src.core.devices import INFERENCE_LOCK

logger = logging.getLogger("reranker")


class CrossEncoderReranker:
    # Roughly 512 tokens of Arabic; longer parents are not scored whole.
    MAX_RERANK_CHARS = 1500
    LEAD_IN_CHARS = 250
    _lock = INFERENCE_LOCK

    def __init__(self, model_name: str = BGE_RERANKER_MODEL_NAME, min_score: float = CROSS_ENCODER_MIN_SCORE):
        self.model_name = model_name
        self.min_score = float(min_score)
        self.model = None
        from src.core.devices import pick_device

        self._device = pick_device(RERANKER_DEVICE)

    def warmup(self) -> bool:
        self._lazy_load()
        return bool(self.model)

    def _lazy_load(self):
        with self._lock:
            self._load()

    def _load(self):
        if self.model is None:
            from pathlib import Path
            from src.config import BASE_DIR
            onnx_dir = BASE_DIR / "models" / "bge-reranker-int8"
            meta_file = onnx_dir / "model_meta.json"
            is_valid_multilingual = False
            if meta_file.exists():
                try:
                    import json
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    is_valid_multilingual = "v2-m3" in str(meta.get("source_model", ""))
                except Exception:
                    is_valid_multilingual = False
            if onnx_dir.exists() and any(onnx_dir.iterdir()) and not is_valid_multilingual:
                logger.warning(
                    "Skipping legacy non-multilingual ONNX reranker at %s; falling back to %s. "
                    "Delete %s and re-run scripts/export_onnx_int8.py to export BAAI/bge-reranker-v2-m3.",
                    onnx_dir, self.model_name, onnx_dir,
                )
            elif onnx_dir.exists() and any(onnx_dir.iterdir()) and is_valid_multilingual:
                try:
                    import torch
                    if not hasattr(torch, "rms_norm"):
                        torch.rms_norm = lambda x, *a, **k: x
                    if not hasattr(torch, "int4"):
                        torch.int4 = torch.int8
                    if not hasattr(torch, "uint4"):
                        torch.uint4 = torch.uint8
                    from optimum.onnxruntime import ORTModelForSequenceClassification
                    from transformers import AutoTokenizer
                    from src.core.devices import pick_onnx_provider

                    provider = pick_onnx_provider(self._device)
                    logger.info("Loading ONNX INT8 Reranker from %s (provider=%s)", onnx_dir, provider)
                    self._onnx_tokenizer = AutoTokenizer.from_pretrained(str(onnx_dir))
                    try:
                        self._onnx_model = ORTModelForSequenceClassification.from_pretrained(str(onnx_dir), provider=provider)
                    except Exception as gpu_exc:
                        if provider != "CPUExecutionProvider":
                            logger.warning("ONNX Reranker %s failed (%s); falling back to CPUExecutionProvider.", provider, gpu_exc)
                            self._onnx_model = ORTModelForSequenceClassification.from_pretrained(str(onnx_dir), provider="CPUExecutionProvider")
                            self._device = "cpu"
                        else:
                            raise
                    self._is_onnx = True
                    self.model = True
                    return
                except Exception as exc:
                    logger.warning("Could not load ONNX Reranker (%s); falling back to FlagReranker.", exc)

            try:
                from FlagEmbedding import FlagReranker

                logger.info("Loading cross-encoder '%s' on %s", self.model_name, self._device.upper())
                self.model = FlagReranker(self.model_name,
                                          use_fp16=USE_FP16 and self._device in ("cuda", "mps"),
                                          devices=self._device)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cross-encoder unavailable (%s); using fusion order.", exc)
                self.model = False

    @staticmethod
    def _fallback_relevance(c: Dict[str, Any]) -> float:
        if c.get("distance") is not None:
            return max(0.0, min(1.0, 1.0 - float(c["distance"])))
        if c.get("bm25_score") is not None:
            raw = float(c["bm25_score"])
            return raw / (raw + 10.0)
        if c.get("rrf_score") is not None:
            return min(1.0, float(c["rrf_score"]) * 35.0)
        return 0.6

    def score(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return copies of ``candidates`` with ``relevance`` set, best first."""
        if not candidates:
            return []
        self._lazy_load()
        scored = [dict(c) for c in candidates]
        scores: Optional[List[float]] = None
        if self.model:
            # On CPU, score up to RERANK_CPU_MAX_CANDIDATES (default 30 for full recall)
            max_to_score = min(len(scored), max(1, int(RERANK_CPU_MAX_CANDIDATES))) if self._device == "cpu" else len(scored)
            to_score = scored[:max_to_score]
            pairs = []
            for c in to_score:
                parent = c.get("parent_text") or ""
                child = c.get("text") or ""
                if parent and len(parent) <= self.MAX_RERANK_CHARS:
                    body = parent
                elif parent and not parent.startswith(child[:100]):
                    # A chunk from the middle of a long list: its lead-in ("excluded from cover:")
                    # says what the items mean.
                    body = f"{parent[:self.LEAD_IN_CHARS]} …\n{child}"
                else:
                    body = child
                head = " - ".join(p for p in (c.get("doc_title", ""), c.get("section", "")) if p)
                pairs.append([query, f"{head}\n{body}".strip()])
            max_len = max(128, int(RERANK_CPU_MAX_LENGTH)) if self._device == "cpu" else 512
            # Deduplicate identical passage texts before cross-encoder inference
            unique_pairs: List[List[str]] = []
            pair_index: Dict[str, int] = {}
            cand_to_unique: List[int] = []
            for p_query, p_text in pairs:
                uid = pair_index.get(p_text)
                if uid is None:
                    uid = len(unique_pairs)
                    pair_index[p_text] = uid
                    unique_pairs.append([p_query, p_text])
                cand_to_unique.append(uid)

            unique_scores: Optional[List[float]] = None
            if getattr(self, "_is_onnx", False):
                import numpy as np
                try:
                    # Length-sorted micro-batches of 4 minimize padding waste in O(L^2) self-attention on CPU
                    indexed = sorted(enumerate(pairs), key=lambda x: len(x[1][0]) + len(x[1][1]))
                    scores_map: Dict[int, float] = {}
                    with self._lock:
                        inputs = self._onnx_tokenizer(
                            unique_pairs, padding=True, truncation=True, max_length=max_len, return_tensors="np"
                        )
                        logits = self._onnx_model(**inputs).logits
                        raw_scores = 1.0 / (1.0 + np.exp(-logits.flatten()))
                    unique_scores = [float(s) for s in raw_scores]
                except Exception as exc:
                    logger.warning("ONNX Cross-encoder scoring failed: %s", exc)
            else:
                try:
                    with self._lock:
                        batch_sz = 8 if self._device == "cpu" else 16
                        raw = self.model.compute_score(unique_pairs, normalize=True, batch_size=batch_sz, max_length=max_len)
                    unique_scores = [float(raw)] if isinstance(raw, (int, float)) else [float(s) for s in raw]
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Cross-encoder scoring failed: %s", exc)
            if unique_scores:
                scores = [unique_scores[idx] for idx in cand_to_unique]
        min_ce = min((float(s) for s in scores), default=0.0) if scores else 1.0
        for i, c in enumerate(scored):
            if scores and i < len(scores):
                c["relevance"] = round(scores[i], 4)
                c["relevance_source"] = "cross_encoder"
            else:
                fb = self._fallback_relevance(c)
                if scores:
                    # Unscored tail candidates must never outrank cross-encoder-scored candidates
                    fb = min(fb, max(0.0, min_ce - 0.001))
                c["relevance"] = round(fb, 4)
                c["relevance_source"] = "fusion"
        scored.sort(key=lambda c: (c["relevance_source"] == "cross_encoder", c["relevance"]), reverse=True)
        return scored

    # Slots kept for relevant passages of other documents, so one long document (a law,
    # the bylaws) cannot fill every slot with loosely related articles.
    DIVERSITY_SLOTS = 2
    DIVERSITY_MIN_SCORE = 0.5

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 6) -> List[Dict[str, Any]]:
        if top_k <= 0 or not candidates:
            return []
        scored = self.score(query, candidates)
        kept = [c for c in scored if c["relevance"] >= self.min_score]
        if not kept and scored:
            kept = scored[:top_k]
        head = kept[: max(0, top_k - self.DIVERSITY_SLOTS)]
        docs = {c.get("source_id") for c in head}
        rest = kept[len(head):]
        extra = []
        for c in rest:
            if len(extra) == self.DIVERSITY_SLOTS or c["relevance"] < self.DIVERSITY_MIN_SCORE:
                break
            if c.get("source_id") not in docs:
                extra.append(c)
                docs.add(c.get("source_id"))
        picked = head + extra
        picked += [c for c in rest if c not in extra][: top_k - len(picked)]
        return sorted(picked, key=lambda c: c["relevance"], reverse=True)
