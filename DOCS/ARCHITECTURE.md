# Eng-Guild Chatbot — Architecture

This document describes the improved RAG architecture: the request path, the
ingestion path, and the invariants the code enforces. It reflects the code as it
exists now (see `DOCS/RAG_IMPROVEMENT_REPORT.md` for the change log).

---

## 1. Design principles

1. **One source of truth per concern.**
   - Arabic normalization/tokenization: `src/normalization.py`.
   - Tunable constants: `src/config.py` (all env-overridable).
   - Dense/sparse consistency: the ingestion layer owns both stores together.
2. **Calibrated signals only.** Scores used for decisions are cross-encoder
   relevances in `[0, 1]`. Ranks and fused scores never masquerade as confidence.
3. **Abstain rather than hallucinate.** If no calibrated signal clears the floor
   the system returns a refusal and does **not** call the LLM.
4. **Fail soft, degrade gracefully.** Missing torch/model/vector store disables a
   capability with a warning; it never crashes the import of unrelated modules.
5. **Measurement first.** `evaluation/` exists so every threshold can be set from
   data instead of intuition.

---

## 2. High-level component map

```
                    ┌──────────────────────────────────────────────┐
  HTTP ──▶ FastAPI  │  src/api/main.py  (lifespan: warm-up, sync)  │
                    └───────────────┬──────────────────────────────┘
                                    │
                       routes_chat / routes_search
                                    │
                    ┌───────────────▼──────────────┐
                    │  src/core/rag_engine.py       │
                    │  ChatEngineHolder (singleton) │
                    └───────────────┬──────────────┘
                                    │
                    ┌───────────────▼───────────────────────────────┐
                    │        src/rag_chatbot_engine.py              │
                    │  RAGChatbotEngine.process_query()             │
                    │  ─ cache ─ normalize ─ retrieve ─ rerank ─    │
                    │  ─ confidence ─ (CRAG round) ─ generate ─     │
                    └───┬───────┬──────────┬──────────┬──────────────┘
                        │       │          │          │
        stage_01        │  stage_02       stage_03     stage_04
     understand     retrieve        verify_rerank    answer
   (normalize,   (dense+BM25,      (calibrated      (grounded
    intent,       weighted RRF)     relevance,       prompt,
    AraT5)                          confidence)      citations)
```

---

## 3. Request path (step by step)

Each stage is timed by `PipelineProfiler` under a **canonical** stage name, so the
report is never missing rows.

| Order | Profiler stage | What happens | Key file |
|---|---|---|---|
| 0 | `cache` | Thread-safe semantic cache lookup (session-scoped). Only grounded answers are stored. | `cache_db/semantic_cache.py` |
| 1 | `normalization` | Canonical Arabic normalization + tokenization; intent classification; optional AraT5 dialect→MSA. | `normalization.py`, `stage_01_understand/*` |
| 2 | `dialect_rewrite` | (Timed separately when AraT5 runs.) | `stage_01_understand/arat5_rewriter.py` |
| 3 | `dense_search` | BGE-M3 dense retrieval over Chroma (top `2×top_k`). | `stage_02_retrieve/retriever_agent.py` |
| 4 | `sparse_search` | Arabic BM25 retrieval (top `2×top_k`), runs **concurrently** with dense. | `stage_02_retrieve/bm25_search.py` |
| 5 | `fusion` | Weighted RRF merges the two ranked lists → `top_k` candidates. | `stage_02_retrieve/rrf_fusion.py` |
| 6 | `priority_boost` | Bounded doc-authority prior applied. | `stage_03_verify_rerank/reranker.py` |
| 7 | `rerank` | BGE cross-encoder produces calibrated `[0,1]` relevance; weak chunks dropped. | `stage_03_verify_rerank/reranker.py` |
| 8 | `generation` | CRAG decision (HIGH/MEDIUM/LOW), optional corrective round, grounded answer with citations. | `rag_chatbot_engine.py`, `stage_04_answer/generator_agent.py` |

### 3.1 Retrieval detail

```
query ─▶ normalize ─┬─▶ dense  (BGE-M3, Chroma, cosine)   ─┐
                     └─▶ sparse (BM25, Arabic tokens)       ├─▶ weighted RRF ─▶ rerank ─▶ confidence
                                                            ┘        top_k         [0,1]      gate
```

- **Weighted RRF** is scale-free: `score(d) = Σ wᵢ / (k + rankᵢ(d))`. This lets a
  cosine-distance branch and a BM25-score branch be fused without any
  score-normalization hacks.
- **Template is shared**: documents and queries both pass through
  `normalize_arabic` before embedding, eliminating train/serve skew.

### 3.2 Confidence & CRAG

`DeterministicConfidenceEvaluator` considers **only** the calibrated
`cross_encoder_score` (falling back to `1 − distance` when a cross-encoder is not
loaded). It:

- refuses ranks and RRF scores outright;
- adds a **bounded** agreement bonus (`CONFIDENCE_AGREEMENT_BONUS`) when ≥ 2
  candidates clear the floor and sit within the agreement margin;
- returns `score = 0.0`, `reason = "no_calibrated_signal"` when no signal exists.

The engine then routes:

```
confidence ≥ HIGH (0.55)   ─▶ GENERATION (answer directly)
confidence ≥ MEDIUM (0.30) ─▶ one corrective round (ISRI-stemmed query),
                              adopt only if confidence strictly improves
otherwise                  ─▶ DETERMINISTIC abstention (no LLM call)
```

---

## 4. Ingestion path

```
files ─▶ clean_document_text ─▶ TextChunker ─▶ ChromaIndexer.index_chunks
                                        │                │
                                        │                ├─▶ Chroma.upsert  (dense)
                                        │                └─▶ BM25.add_chunks (replace-by-id, persist)
                                        │
                                   parent ⇄ child
                                   (child ⊆ parent, exact)
```

### 4.1 Chunking rules

- Page markers stripped before embedding.
- HTML `<table>` kept whole unless it alone exceeds the size limit.
- `المادة` / `البند` / numbered headings start a new unit.
- Each child chunk carries `parent_id` and `parent_text`; the child text is an
  exact substring of the parent (verified by unit test).

### 4.2 The single invariant that mattered

> **Chroma and BM25 must never disagree about which chunks exist.**

Enforced by:

- `BM25Indexer.add_chunks` **replaces by `chunk_id`** (matching Chroma's
  `upsert`) and is idempotent.
- `ChromaIndexer.delete_document_chunks` deletes from **both** stores.
- `ChromaIndexer.sync_indexes()` reconciles at startup: drops sparse sources
  absent from Chroma, rebuilds BM25 from Chroma if empty.
- `batch_ingest.reset_storage_db()` removes the BM25 pickle too.

---

## 5. Startup & lifecycle

`src/api/main.py` lifespan:

1. **Clear** the semantic cache (a restart must not serve pre-restart answers).
2. **Reconcile** dense/sparse indexes (`sync_indexes`).
3. **Warm up** models if `WARMUP_ON_STARTUP` (load once, not on request #1).
   `STRICT_STARTUP=true` turns a missing model into a boot failure (production).

`ChatEngineHolder` is a process-wide, lazily-created, thread-safe singleton, so
the embedding model, cross-encoder and BM25 index are built **once per process**.

---

## 6. Failure modes and their handling

| Failure | Behaviour |
|---|---|
| torch / transformers missing | AraT5 & reranker fall back; normalization + BM25 still work |
| chromadb missing | Integration tests skip; API imports fine (lazy admin pipeline) |
| No calibrated rating available | confidence `0` → **abstain**, no LLM call |
| Cross-encoder returns a weak score | chunk dropped by `CROSS_ENCODER_MIN_SCORE` |
| Corpus changed at runtime | cache invalidated on upload/delete/re-ingest |
| Crash mid-ingestion | `sync_indexes()` reconciles on next startup |
| Cache file corrupt | load is fail-soft; treated as an empty cache |

---

## 7. Configuration surface

Every constant lives in `src/config.py` and is env-overridable; see `.env.example`.
The groups are:

- **Retrieval/fusion**: `RRF_K`, `RRF_DENSE_WEIGHT`, `RRF_SPARSE_WEIGHT`,
  `RETRIEVAL_TOP_K`, `RERANK_TOP_K`, `MAX_API_TOP_K`.
- **Calibration/confidence**: `CROSS_ENCODER_MIN_SCORE`,
  `CONFIDENCE_HIGH_THRESHOLD`, `CONFIDENCE_MEDIUM_THRESHOLD`,
  `CONFIDENCE_AGREEMENT_BONUS`, `CONFIDENCE_AGREEMENT_MARGIN`.
- **Answering**: `ENABLE_ANSWER_CITATIONS`, `MAX_CONTEXT_CHARS`.
- **Cache**: `CACHE_SIMILARITY_THRESHOLD`, `CACHE_MAX_ENTRIES`.
- **Startup/reliability**: `WARMUP_ON_STARTUP`, `STRICT_STARTUP`, `LOG_LEVEL`.
- **Devices**: `RERANKER_DEVICE`, `EMBEDDER_DEVICE`, `ARAT5_DEVICE`, `USE_FP16`.

---

## 8. Evaluation harness

```
evaluation/
├── golden_set.json   # queries + gold_sources + reference_facts (+ unanswerable)
├── metrics.py        # Recall@k, Precision@k, nDCG@k, Hit-Rate@k, MRR, MAP
└── run_eval.py       # runs the real pipeline; prints metrics; fail-soft
```

The abstention threshold in the harness is **imported from `src.config`**, so the
harness and the deployed router can never drift apart.

---

## 9. Directory reference (short)

| Path | Role |
|---|---|
| `src/api/` | FastAPI app, chat/admin routes, auth, lifespan |
| `src/core/rag_engine.py` | Shared engine singleton + retrieval-only wrapper |
| `src/rag_chatbot_engine.py` | Orchestrator: cache→...→generate, CRAG, abstention |
| `src/pipeline/stage_01_understand/` | Normalizer, intent classifier, AraT5 rewriter |
| `src/pipeline/stage_02_retrieve/` | Dense+sparse retrieval, weighted RRF, BM25 index |
| `src/pipeline/stage_03_verify_rerank/` | Calibrated reranker, confidence gate |
| `src/pipeline/stage_04_answer/` | Grounded prompt, citations, generator |
| `src/kb_ingestor/` | Chunker, embedder, Chroma+BM25 indexer, batch ingest |
| `src/cache_db/` | Semantic cache, document registry |
| `src/normalization.py` | Canonical Arabic normalization + tokenizer |
| `src/config.py` | All tunable constants |
| `evaluation/` | Retrieval/faithfulness evaluation harness |
