# Eng-Guild Chatbot — Complete Project Guide

**Project:** Arabic RAG Chatbot for the Jordan Engineers Association (JEA)
**Document version:** 1.0
**Audience:** developers, maintainers, and reviewers
**Nature of this document:** a single, self-contained guide that explains what the
project is, how it is built, how to run it, and every improvement that was made.

---

## Table of contents

1. What the project is
2. The problem it solves
3. Technology stack
4. System architecture
5. The request pipeline, stage by stage
6. The ingestion pipeline
7. How to run it (detailed)
8. Configuration reference
9. The 12 improvements, in detail
10. Evaluation framework and how to measure
11. Testing and quality assurance
12. Data, storage and security
13. Troubleshooting
14. Limitations and honest notes

---

## 1. What the project is

The Eng-Guild Chatbot is a **Retrieval-Augmented Generation (RAG)** system that
answers questions about the Jordan Engineers Association (نقابة المهندسين
الأردنيين) using the Association's own documents as the only source of truth.

It is not a general chatbot. It behaves like a guild information assistant:

- It answers from the knowledge base, never from the model's own memory.
- If an answer is not in the documents, it **says so** instead of guessing.
- It shows which source each fact came from.

The knowledge base is a mix of Arabic legal bylaws, internal regulations,
service guides, salary scales, health-insurance rules, and operational
announcements.

---

## 2. The problem it solves

Guild staff and members repeatedly ask the same questions: how to register, what
the retirement age is, how much the subscription costs, how to add a family
member to health insurance. The answers are buried in long legal PDFs.

Two hard requirements make this harder than a normal RAG system:

1. **Arabic.** The documents are Modern Standard Arabic (MSA); the questions are
   often Jordanian dialect. Arabic spelling, diacritics, and letter variants
   (أ/ا, ة/ه, ى/ي) mean a naive keyword or vector search misses matches.
2. **Legal accuracy.** An answer about a fee or a deadline must be verifiable and
   must never be invented. A confident-but-wrong answer is worse than none.

The system therefore combines hybrid retrieval (dense + keyword), cross-encoder
reranking, an explicit confidence gate that can **abstain**, and mandatory
source citations.

---

## 3. Technology stack

| Layer | Technology | Role |
|---|---|---|
| Dense embeddings | **BAAI/bge-m3** | Multilingual (incl. Arabic) document & query vectors |
| Reranker | **BAAI/bge-reranker-v2-m3** | Cross-encoder joint relevance scoring |
| Dialect rewriter | **AraT5** | Jordanian dialect → MSA, multi-turn condensation |
| Vector store | **ChromaDB** | Persistent dense vector index (cosine) |
| Sparse index | **BM25** (custom, Arabic-normalized) | Exact keyword / legal-term matching |
| Fusion | **Weighted RRF** | Merge dense + sparse rankings |
| LLM | **Ollama** (`ministral-3:8b`, configurable) | Answer generation |
| Vision VLM | **Qwen2.5-VL** via Ollama | PDF page → text + HTML tables |
| API | **FastAPI + Uvicorn** | REST API, web UI, admin dashboard |
| Registry | **SQLite** | Document metadata + SHA-256 hashes |
| Testing | **pytest** | Unit / integration / profiling suites |

---

## 4. System architecture

```
                        ┌────────────────────────────────────────────┐
   Browser / API ──────▶│  FastAPI  (src/api/main.py)                │
                        │  lifespan: cache clear → index sync →       │
                        │            model warm-up                    │
                        └───────────────┬────────────────────────────┘
                                        │
                    routes_chat / routes_admin / admin UI
                                        │
                        ┌───────────────▼────────────────┐
                        │  src/core/rag_engine.py         │
                        │  ChatEngineHolder (singleton)   │  ← one heavy
                        └───────────────┬─────────────────┘    engine per
                                        │                      process
                        ┌───────────────▼────────────────────────────────┐
                        │  src/rag_chatbot_engine.py                      │
                        │  RAGChatbotEngine.process_query()               │
                        └──┬────────┬──────────┬──────────┬──────────────┘
                           │        │          │          │
                     stage_01   stage_02    stage_03    stage_04
                    understand  retrieve  verify_rerank  answer
                   (normalize,  (dense +   (calibrated   (grounded
                    intent,      BM25 +     relevance,     prompt,
                    AraT5)       RRF)       confidence)    citations)
```

### Directory layout

```
CHATBOT-ENG-GUILD-main/
├── main.py                     # Unified CLI (serve, ingest-*, chat, inspect)
├── Dockerfile / docker-compose.yml
├── requirements.txt            # Pinned dependencies
├── .env.example                # All environment knobs, documented
├── LICENSE                     # MIT
│
├── src/
│   ├── config.py               # ALL tunable constants (env-overridable)
│   ├── normalization.py        # Canonical Arabic normalization + tokenizer
│   ├── rag_chatbot_engine.py   # Orchestrator: cache→retrieve→rerank→answer
│   │
│   ├── api/                    # FastAPI app, chat/admin routes, auth, lifespan
│   ├── core/rag_engine.py      # Engine singleton + retrieval-only wrapper
│   ├── cache_db/               # Semantic cache + SQLite document registry
│   ├── monitoring/             # Profiler, tracing, diagnostics
│   ├── services/               # Moderation notifier, JEA backend client
│   ├── kb_ingestor/            # Chunker, embedder, Chroma+BM25 indexer, batch
│   └── pipeline/
│       ├── stage_01_understand/   # normalizer, intent, AraT5
│       ├── stage_02_retrieve/     # dense + BM25 + weighted RRF
│       ├── stage_03_verify_rerank/# calibrated reranker + confidence gate
│       └── stage_04_answer/       # answer router + grounded generator
│
├── evaluation/                 # Golden set, IR metrics, eval runner
├── tests/                      # unit / integration / profiling
├── tools/                      # md_to_pdf.py, make_zip.py
└── DOCS/                       # This document + architecture + reports
```

---

## 5. The request pipeline, stage by stage

Every request is timed by `PipelineProfiler` under a **canonical** stage name, so
the latency report is never missing rows.

| # | Stage | What happens | Main file |
|---|---|---|---|
| 0 | `cache` | Thread-safe semantic cache lookup. Only grounded answers are stored. | `cache_db/semantic_cache.py` |
| 1 | `normalization` | Canonical Arabic normalization, language detection, intent classification, optional AraT5 dialect→MSA. | `stage_01_understand/` |
| 2 | `dense_search` | BGE-M3 dense retrieval over Chroma (top `2×k`). | `stage_02_retrieve/retriever_agent.py` |
| 3 | `sparse_search` | Arabic BM25 retrieval (top `2×k`), **runs concurrently** with dense. | `stage_02_retrieve/bm25_search.py` |
| 4 | `fusion` | Weighted RRF merges the two ranked lists → `top_k` candidates. | `stage_02_retrieve/rrf_fusion.py` |
| 5 | `priority_boost` | Bounded document-authority prior applied. | `stage_03_verify_rerank/reranker.py` |
| 6 | `rerank` | BGE cross-encoder produces a calibrated `[0,1]` relevance; weak chunks dropped. | `stage_03_verify_rerank/reranker.py` |
| 7 | `generation` / abstain | CRAG decision, optional corrective round, grounded answer with citations. | `rag_chatbot_engine.py` |

### 5.1 Query understanding (Stage 01)

`QueryPreprocessor.process()` produces a **multi-representation query object**:

- `normalized_text` — character-normalized query (shared normalizer).
- `canonical_msa` — dialect rewritten to MSA by AraT5 (falls back to normalized
  if the model is unavailable).
- `isri_stemmed` — ISRI root stems, used for exact-term BM25 matching.
- `language` — `ar` / `en` / `mixed`.
- `intent` — a real ranked list of intents and the keywords that triggered them.

### 5.2 Hybrid retrieval (Stage 02)

```
query ─▶ normalize ─┬─▶ dense  (BGE-M3, Chroma, cosine)   ─┐
                     └─▶ sparse (BM25, Arabic tokens)       ├─▶ weighted RRF ─▶ rerank
                                                            ┘        top_k
```

- Dense (GPU-bound) and sparse (CPU-bound) branches execute **in parallel** in a
  `ThreadPoolExecutor`.
- **Weighted RRF** is scale-free: `score(d) = Σ wᵢ / (k + rankᵢ(d))`. A branch
  returning cosine distances and a branch returning BM25 scores can therefore be
  fused without any score-normalization hacks.
- Weights and `k` come from `src/config.py`.

### 5.3 Calibrated reranking (Stage 03)

The BGE cross-encoder scores each query–passage pair and returns a **normalized
relevance in `[0, 1]`** (sigmoid of the raw logit) written to
`cross_encoder_score`. This is the authoritative signal.

- A bounded **authority prior** (`doc_authority`, capped at `0.15`) breaks ties
  in favour of higher-authority documents but can never push an irrelevant chunk
  above a relevant one.
- `final_score` (also `[0,1]`) is used for ordering and thresholding only.
- `display_score` is a coarse `0–99` **UI label only**, never used in a decision.
- Chunks below `CROSS_ENCODER_MIN_SCORE` are dropped.

### 5.4 Confidence and CRAG decision

`DeterministicConfidenceEvaluator` uses **only** the calibrated relevance of the
best candidate, plus a small, bounded agreement bonus when ≥2 candidates clear
the floor and are close to the top. It explicitly **refuses** ranks and RRF
scores. If no calibrated signal exists it returns `score = 0`.

Routing:

```
confidence ≥ 0.55 (HIGH)   ─▶ generate the answer (grounded, cited)
confidence ≥ 0.30 (MEDIUM) ─▶ one corrective round (ISRI-stemmed query),
                              adopt only if confidence strictly improves
otherwise (LOW)            ─▶ ABSTAIN — no LLM call at all
```

### 5.5 Grounded generation (Stage 04)

`ResponseGeneratorAgent.build_prompt()`:

- Deduplicates by parent chunk and injects the **parent context** (retrieve
  small, generate large), up to `MAX_CONTEXT_CHARS`.
- Labels each source honestly: `[المصدر N]` + `(درجة الصلة: X%)`, where the
  percentage is a clearly-labelled display value, not a certainty claim.
- When `ENABLE_ANSWER_CITATIONS` is on, requires each factual sentence to end
  with the source marker it came from, and mandates an exact refusal phrase when
  the sources are insufficient.

---

## 6. The ingestion pipeline

```
files ─▶ clean_document_text ─▶ TextChunker ─▶ ChromaIndexer.index_chunks
                                      │                 │
                                      │                 ├─▶ Chroma.upsert (dense)
                                      │                 └─▶ BM25.add_chunks (replace-by-id)
                                      │
                                 parent ⇄ child
                                 (child is an exact substring of parent)
```

### 6.1 Structure-aware chunking

`TextChunker`:

- Strips page markers (`<!-- ===== Page N ===== -->`) before embedding.
- Keeps each HTML `<table>` whole in a single unit; never splits mid-table.
- Splits on paragraph boundaries and Arabic legal article headers
  (`المادة (N)`, numbered headings).
- Packs atomic units into child chunks (~150 tokens), with **unit-level
  overlap** so overlapping text stays grammatical.
- Groups consecutive children into parent chunks (~800 tokens), so every child
  text is, by construction, an exact substring of its parent.

### 6.2 The single invariant that mattered

> **Chroma and BM25 must never disagree about which chunks exist.**

Enforced by:

- `BM25Indexer.add_chunks` **replaces by `chunk_id`** (matching Chroma's
  `upsert`) and is idempotent; the index is persisted after every mutation.
- `ChromaIndexer.delete_document_chunks` deletes from **both** stores.
- `ChromaIndexer.sync_indexes()` reconciles at startup: it drops sparse sources
  absent from Chroma, and rebuilds BM25 from Chroma if the sparse store is empty.
- `batch_ingest.reset_storage_db()` removes the BM25 pickle as well as Chroma.

### 6.3 PDF vision parsing

Source PDFs are rendered to images, enhanced with OpenCV CLAHE, table regions are
detected, and each page is sent to **Qwen2.5-VL** which returns plain text plus
HTML tables (with `colspan`/`rowspan` preserved for RTL merged headers). The
result is stored as Markdown and then chunked like any other text.

---

## 7. How to run it (detailed)

### 7.1 Prerequisites

- Python 3.10–3.12, **or** Docker.
- **Ollama** running locally, with models pulled:
  ```bash
  ollama pull ministral-3:8b
  ollama pull qwen2.5vl:7b
  ```
- An NVIDIA GPU is recommended for the reranker + VLM. CPU-only works if you set
  all `*_DEVICE` variables to `cpu` (slower).

### 7.2 Install

```bash
git clone <your-repo-url> CHATBOT-ENG-GUILD
cd CHATBOT-ENG-GUILD
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env      # Windows: Copy-Item .env.example .env
```

Edit `.env` and set at minimum:

```ini
ADMIN_API_KEY=<a long random secret>
USER_API_KEY=<a long random secret>
```

### 7.3 Build the knowledge base

Place documents in `data/texts/` (Markdown/text), `data/pdfs/` (source PDFs), and
pre-parsed Markdown in `data/output_dir/`. Then:

```bash
# Full build: texts + pre-parsed markdown + vision-parse remaining PDFs
python main.py ingest-all

# Or separate:
python main.py ingest-texts      # only data/texts/
python main.py ingest-markdowns  # only data/output_dir/
python main.py ingest-pdfs       # only data/pdfs/ (needs the VLM)

# Add to an existing index without wiping it:
python main.py ingest-all --no-reset-db

# Preview what would be processed, change nothing:
python main.py ingest-all --dry-run
```

### 7.4 Run the application

```bash
# Web UI + REST API on http://localhost:8000
python main.py
python main.py serve --port 8000

# Interactive terminal chat (no browser)
python main.py chat

# Inspect chunking for a single file
python main.py inspect-chunks --file data/texts/your_file.md
```

### 7.5 Run with Docker

```bash
docker-compose up --build
```

Endpoints after start:

| URL | Purpose |
|---|---|
| `http://localhost:8000` | Chat web UI |
| `http://localhost:8000/admin/ui` | Admin dashboard |
| `http://localhost:8000/docs` | Swagger API docs |
| `http://localhost:8000/api/health` | Liveness + chunk count |
| `http://localhost:8000/api/ready` | Readiness (503 if index missing) |
| `http://localhost:8000/api/stats` | Document & chunk totals |

### 7.6 Call the API

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "X-API-Key: <USER_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"query":"كم رسوم تجديد العضوية؟","top_k":5,"session_id":"s1"}'
```

---

## 8. Configuration reference

All constants live in `src/config.py` and are env-overridable (see `.env.example`).

| Group | Variables |
|---|---|
| Retrieval / fusion | `RRF_K`, `RRF_DENSE_WEIGHT`, `RRF_SPARSE_WEIGHT`, `RETRIEVAL_TOP_K`, `RERANK_TOP_K`, `MAX_API_TOP_K` |
| Calibration / confidence | `CROSS_ENCODER_MIN_SCORE`, `CONFIDENCE_HIGH_THRESHOLD`, `CONFIDENCE_MEDIUM_THRESHOLD`, `CONFIDENCE_AGREEMENT_BONUS`, `CONFIDENCE_AGREEMENT_MARGIN` |
| Answering | `ENABLE_ANSWER_CITATIONS`, `MAX_CONTEXT_CHARS` |
| Cache | `CACHE_SIMILARITY_THRESHOLD`, `CACHE_MAX_ENTRIES` |
| Startup / reliability | `WARMUP_ON_STARTUP`, `STRICT_STARTUP`, `LOG_LEVEL` |
| Devices | `RERANKER_DEVICE`, `EMBEDDER_DEVICE`, `ARAT5_DEVICE`, `USE_FP16` |

**Recommended on an 8 GB GPU:** reranker on `cuda`, embedder and AraT5 on `cpu`.

---

## 9. The 12 improvements, in detail

### Improvement 1 — Better chunking
*Aim: preserve paragraph, table, and legal-clause context; link parent and child.*

**Before:** a fixed-size character split. Tables were cut mid-row, legal articles
were severed from their clauses, and there was no link between a retrieved child
and the passage that gave it meaning.

**After:** `TextChunker` is structure-aware:
- Page markers stripped; HTML tables kept whole; article/heading boundaries
  respected; child overlap applied at the unit level (never mid-sentence).
- Every child carries `parent_id` and `parent_text`; the child text is an exact
  substring of the parent (verified by unit test).

**Verify:** `python -m pytest tests/unit/test_chunker.py -q`

### Improvement 2 — One embedding model, one normalization
*Aim: the same model and the same text space on both indexing and search.*

**Before:** documents were embedded raw, while queries were normalized — so a
query and the document it came from lived in different character spaces. Two
different Arabic normalizers existed with conflicting rules.

**After:** `src/normalization.py` is the single source of truth, called by
ingestion, the query preprocessor, and BM25 alike. The tokenizer correctly
excludes Arabic punctuation (`؟ ، ؛`), which previously glued onto words and
broke matching. Dialect understanding is layered: normalization (always) →
optional AraT5 dialect→MSA → ISRI stemming for the sparse branch.

### Improvement 3 — Improved hybrid retrieval (weighted RRF)
*Aim: tune fusion weights and top-k from tests, not guesswork.*

**Before:** a hardcoded `k=60`, equal trust for both branches, and disagreement
between the fusion module and the retriever about `top_k`.

**After:** weighted, scale-free RRF with `k`, dense weight, and sparse weight all
coming from config; a wider per-branch pool (`2×k`) before fusion; parallel
execution of the dense (GPU) and sparse (CPU) branches; optional precomputed
query vector to avoid double embedding.

**Tune:** raise `RRF_SPARSE_WEIGHT` when exact legal terms/IDs matter, the dense
weight for paraphrase. Measure each setting with `evaluation/run_eval.py`.

### Improvement 4 — Reranker review; thresholds from real data
*Aim: no invented percentages; acceptance from evaluation, not fixed scores.*

**Before — the core defect:**
```python
similarity = 40.0 + 40.0 * (i / total)   # rank, not relevance
score = max(50.0, min(98.0, similarity))  # clamped into a fake "confidence"
```
A raw logit became a fake `40–99 %` number that was then used for decisions.

**After:** `cross_encoder_score` is the authoritative calibrated `[0,1]`
relevance. The authority prior is bounded (`≤0.15`). `final_score` is used for
ordering/thresholding only. `display_score` is a monotonic `0–99` UI label, never
a decision input. No signal ⇒ score `0.0`, never a fabricated `50`.

**Acceptance:** thresholds come from `evaluation/run_eval.py` output and are
env-configurable (`CROSS_ENCODER_MIN_SCORE`).

### Improvement 5 — Fixed confidence evaluation and abstention
*Aim: no uncalibrated rank→confidence conversion; decide when to abstain.*

**Before:**
```python
confidence = top_score
if has_intent:          confidence += 5.0   # magic constant
if has_priority_boost:  confidence += 5.0   # magic constant
confidence_val = min(0.98, confidence / 100.0)
```
Rank-derived, uncalibrated, and incapable of expressing "I don't know".

**After:** confidence is the calibrated relevance of the best candidate plus a
**bounded** agreement bonus (`0.08`) applied only when ≥2 candidates clear the
floor and sit within the margin. Ranks and RRF scores are refused outright; with
no calibrated signal, the result is `score = 0`, `reason = "no_calibrated_signal"`
→ abstain. Every decision returns its `signals` so it is auditable.

**Verify:** `python -m pytest tests/unit/test_corrective_rag.py -q`

### Improvement 6 — Arabic query understanding
*Aim: dialect handling, spelling correction, paraphrase, real intent.*

**Before:** `classify_intent()` returned `GENERAL` with confidence `1.0` for
**every** query — intent carried zero information.

**After:** a real keyword-anchored, stem-tolerant, explainable multi-intent
classifier over 12 guild domains (`MEMBERSHIP`, `RETIREMENT`, `HEALTH_INSURANCE`,
`SALARY`, `REGULATIONS`, …). Genuinely off-domain questions return `GENERAL` with
confidence `0.0` — a real signal. Dialect is handled neurally by AraT5 with
graceful degradation; spelling/paraphrase via normalization + stemming (not a
hardcoded word-replacement table).

**Verify:** `python -m pytest tests/unit/test_intent_classifier.py -q`

### Improvement 7 — Reduced hallucination
*Aim: make unsupported statements visible and impossible to hide.*

**Before:** the system prompt explicitly forbade citations, and the context header
showed a fabricated percentage. A reader had no way to check a claim.

**After:** a config-toggleable grounding rule (`ENABLE_ANSWER_CITATIONS`) requires
each factual sentence to end with its source marker (`[المصدر N]`); an uncited
sentence is visibly unsupported. The context header shows the honest,
clearly-labelled relevance. A mandatory refusal phrase is used when sources are
insufficient. Each source carries `citation_index` and `relevance` so markers map
back to exact chunks.

### Improvement 8 — Router decisions and real CRAG
*Aim: the MEDIUM route must actually do something.*

**Before:** `AnswerRouter` returned `QUERY_EXPANSION` on MEDIUM confidence, but
**nothing executed it** — the label was decorative. The profiler also recorded
stage names that did not exist.

**After:** a real corrective round: on MEDIUM confidence the engine re-retrieves
with the ISRI-stemmed representation, reranks, and re-evaluates — adopting the
result **only if calibrated confidence strictly improves**. LOW confidence
abstains without calling the LLM. All profiler stages now use canonical names and
are always populated.

### Improvement 9 — Ingestion, parsing and document authority
*Aim: consistent, correct metadata for every chunk.*

**Before:** authority was decided by the **first** substring match in a dict
iteration, so a short key could shadow a more specific one; batch ingestion wrote
a different `source_id` scheme and omitted `content_hash`.

**After:** `lookup_doc_authority` matches the **longest** key and the value is
stored on the chunk at ingestion (`doc_authority`) and in Chroma metadata.
Batch ingestion uses the same `source_id` scheme as file ingestion, records
`content_hash` for deduplication, and skips unchanged files on re-ingest.

### Improvement 10 — Cache invalidation and Chroma ⇄ BM25 sync
*Aim: the two indexes and the cache must never tell conflicting stories.*

**Before — three desyncs:** re-ingesting appended to BM25 while Chroma replaced;
deleting removed from Chroma only; `reset_storage_db()` left the BM25 pickle
behind. Cached answers were never invalidated on KB changes.

**After:** `add_chunks` replaces by `chunk_id` and is idempotent; deletion clears
both stores; `sync_indexes()` reconciles at startup; `reset_storage_db()` removes
the BM25 index too. `SemanticCache` is thread-safe (re-entrant lock, atomic
writes), exposes `invalidate_all()` / `invalidate_session()`, and **every** admin
mutation (upload / delete / re-ingest) invalidates the cache.

**Verify:** `python -m pytest tests/unit/test_bm25_sync.py tests/unit/test_semantic_cache.py -q`

### Improvement 11 — Evaluation framework (baseline first)
*Aim: measure before changing anything.*

- `evaluation/golden_set.json` — **34 queries** (31 answerable, 3 unanswerable)
  across 30 documents, with `gold_sources` and `reference_facts`.
- `evaluation/metrics.py` — pure IR metrics: Recall@k, Precision@k, nDCG@k,
  Hit-Rate@k, MRR, MAP.
- `evaluation/run_eval.py` — runs the **real** pipeline and reports retrieval
  metrics plus abstention accuracy and context fact coverage. It fails soft: with
  no index it prints a clear diagnostic instead of a stack trace.
- The abstention threshold is **imported from `src.config`**, so the harness can
  never drift from the deployed router.

**Verify:** `python -m pytest tests/unit/test_evaluation_metrics.py -q`

### Improvement 12 — Performance and reliability
*Aim: load models once, understand what is slow, and stay testable.*

**Before:** a heavy engine was constructed per request/wrapper, reloading models
on the request path; heavy imports at module scope made the project untestable
without a GPU; SQLite handles leaked.

**After:** a process-wide **`ChatEngineHolder` singleton**; **lazy heavy imports**
(PEP 562) so pure-Python logic is importable everywhere (this is what lets CI
run); **startup warm-up** in the FastAPI lifespan (`WARMUP_ON_STARTUP`,
`STRICT_STARTUP`); SQLite connections closed via a context manager; content-hash
deduplication on re-ingest; the previously write-only crawl cache is now a real
cache.

---

## 10. Evaluation framework and how to measure

```bash
# 1. Build the index (one time; needs models)
python main.py ingest-all

# 2. Full retrieval report on the golden set
python -m evaluation.run_eval --k 5 10 20 --json eval_report.json

# 3. Quantify the reranker's contribution
python -m evaluation.run_eval --no-rerank --json eval_fusion_only.json

# 4. Fast smoke subset
python -m evaluation.run_eval --limit 10
```

The report prints Recall@k, nDCG@k, Hit-Rate@k, MRR, MAP, abstention accuracy and
context fact coverage. Use these numbers to set `CROSS_ENCODER_MIN_SCORE` and the
confidence thresholds, and to tune the RRF weights.

**Before/after procedure:** the original code is preserved in
`../_BASELINE_ORIGINAL/`. Run the harness against both trees on the same index and
compare.

---

## 11. Testing and quality assurance

```bash
python -m pytest tests -q          # → 89 passed, 9 skipped
python -m ruff check src evaluation tests   # → All checks passed
```

- **9 skips** are integration tests that need `chromadb`/`torch`; they run where
  the full stack is installed (they use `pytest.importorskip`).
- Suites: `tests/unit` (fast, no heavy deps), `tests/integration`,
  `tests/profiling`.
- New tests added for this work: `test_bm25_sync.py`, `test_intent_classifier.py`,
  `test_semantic_cache.py`, `test_evaluation_metrics.py`, plus calibrated-scale
  assertions added to `test_retrieval.py`, `test_corrective_rag.py`,
  `test_profiling.py`, `test_moderation.py`.
- A CI workflow (`.github/workflows/ci.yml`) runs lint + unit tests on every push
  and pull request, installing only the lightweight deps so it stays fast.

---

## 12. Data, storage and security

| Path | Contents |
|---|---|
| `data/texts/` | Raw text/Markdown knowledge base |
| `data/pdfs/` | Source PDF documents |
| `data/output_dir/` | Vision-parser output (Markdown + images) |
| `data/storage/` | `chroma_db/`, `bm25_index.pkl`, `registry.db`, cache |
| `data/logs/` | Request logs |
| `data/chunking_logs/` | Chunk inspection reports |

**Security:** protected endpoints require the `X-API-Key` header
(`USER_API_KEY` or `ADMIN_API_KEY`). CORS is controlled by `CORS_ORIGINS`. Never
commit a real `.env`. Generated artifacts (`data/storage`, `*.pkl`, `*.db`,
`.env`) are git-ignored.

---

## 13. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `/api/ready` returns 503 | Index not built | Run `python main.py ingest-all` |
| Dense search returns nothing | Missing/failed embeddings | Check `BGEM3Embedder` logs; ensure `EMBEDDER_DEVICE` is valid |
| Answers sound generic | Index empty or threshold too high | Build the index; lower `CROSS_ENCODER_MIN_SCORE` |
| Everything abstains | Threshold too high | Re-tune from `run_eval.py`; lower `CONFIDENCE_MEDIUM_THRESHOLD` |
| Port 8000 in use | Stale listener | `main.py` auto-frees the port; else stop the process |
| Slow first request | Cold model load | Ensure `WARMUP_ON_STARTUP=true` |
| `torch`/`chromadb` import error | Heavy deps not installed | `pip install -r requirements.txt` |
| Arabic text garbled in console | Console encoding | Already handled via UTF-8 reconfigure on Windows |

---

## 14. Limitations and honest notes

- **Retrieval numbers** depend on your corpus and are produced by you after
  building the index (see §10). This document does not fabricate metrics.
- **Thresholds** are principled defaults; set them from your own
  `run_eval.py` output.
- **AraT5** degrades gracefully when torch/model is absent (normalization only).
- **Faithfulness** in the harness is a deterministic lexical proxy, not an LLM
  judge, so it runs offline and reproducibly.
- Device placement matters: on an 8 GB GPU, keep the reranker on CUDA and the
  embedder/AraT5 on CPU to avoid OOM.
