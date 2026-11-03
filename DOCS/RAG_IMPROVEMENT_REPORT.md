# Eng-Guild Chatbot — RAG Improvement Report

**Scope:** 12 targeted improvements to the AI / RAG subsystem.
**Method:** measurement-first. A baseline harness was written **before** any change
so every claim in this document is comparable against a fixed reference.
**Status:** all code changes implemented and verified by an automated test suite
(`89 passed, 9 skipped`); retrieval numbers are produced by you on your machine
after the index is built (see §13).

---

## 0. Summary of what changed and why

| # | Problem in the original code | Fix implemented | Where |
|---|---|---|---|
| 1 | Flat, size-only chunking; tables split; no parent/child | Structure-aware parent/child chunker | `src/kb_ingestor/ingestion.py` |
| 2 | Documents embedded raw, queries folded → train/serve skew | One canonical normalizer for both sides | `src/normalization.py` |
| 3 | RRF ignored branch quality; `top_k` mis-handled | Weighted, config-driven RRF | `src/pipeline/stage_02_retrieve/rrf_fusion.py` |
| 4 | Reranker invented a `40–99%` "similarity" from a raw logit | Calibrated `[0,1]` relevance + bounded authority prior | `…/stage_03_verify_rerank/reranker.py` |
| 5 | Confidence = rank score + magic `+5`, divided by 100 | Confidence = calibrated relevance + bounded agreement | `…/stage_03_verify_rerank/confidence.py` |
| 6 | `classify_intent` always returned `GENERAL` | Real keyword-anchored multi-intent classifier | `…/stage_01_understand/intent_classifier.py` |
| 7 | Prompt forbade citations; no grounding requirement | Grounding + mandatory citations, config-toggleable | `…/stage_04_answer/generator_agent.py` |
| 8 | Router returned `QUERY_EXPANSION` — nothing executed it | Real one-round corrective retrieval (CRAG) | `src/rag_chatbot_engine.py` |
| 9 | Document authority matched by first substring hit | Longest-key match, stored at ingestion | `ingestion.py` `lookup_doc_authority` |
| 10 | Deleting from Chroma left BM25 stale; cache never invalidated | Two-store sync + cache invalidation + startup reconcile | `ingestion.py`, `routes_admin.py`, `semantic_cache.py` |
| 11 | No baseline; no way to measure retrieval quality | Golden set + IR metrics + eval runner | `evaluation/` |
| 12 | Models reloaded per request; index untestable without GPU | Singleton engine, lazy heavy imports, warm-up | `src/core/rag_engine.py`, `src/api/main.py` |

---

## 1. Better chunking

**Was:** a fixed-window character split. Tables were cut mid-row, legal articles
were severed from their clause, and there was no link between a small retrieved
child and the larger passage that gave it meaning.

**Now** (`TextChunker`):
- **Page markers stripped** so they do not pollute embeddings.
- **HTML tables kept whole** — a table is chunked only if it exceeds the size
  limit on its own; otherwise it stays in one piece.
- **Article / clause / heading boundaries** are respected: `المادة`, `البند`,
  numbered headings start a new unit.
- **Parent ⇄ child linkage**: each child chunk carries `parent_id` and
  `parent_text`. Retrieval matches on the precise child, generation receives the
  full parent context. Children are guaranteed to be exactly a substring of
  their parent (verified in `tests/unit/test_chunker.py`).
- **Unit-level overlap** (not character-level), so sentences are never cut.

**Verify:** `python -m pytest tests/unit/test_chunker.py -q`

---

## 2. One embedding model, one normalization

**Was:** two silent inconsistencies.
1. Documents were embedded **raw**, but queries were normalized (Alef/Yaa/Teh
   Marbuta folding, tashkeel stripped). A query and the document it came from
   therefore lived in different character spaces — recall lost for free.
2. Two Arabic normalizers existed with **different rules**.

**Now:**
- `src/normalization.py` is the **single source of truth**. Ingestion
  (`clean_document_text`), the query preprocessor, and BM25 all call the same
  function. No train/serve skew is possible.
- The tokenizer correctly excludes Arabic punctuation (`؟`, `،`, `؛`), which
  previously glued onto the preceding word and broke matching.
- **Arabic / MSA / dialect** is handled by: character normalization (always) →
  optional AraT5 neural dialect→MSA rewriting → ISRI stemming for the sparse
  branch. Because normalization is shared, a Jordanian-dialect query and an MSA
  document now converge in the same space.

**Verify:** `python -m pytest tests/unit/test_evaluation_metrics.py tests/unit/test_intent_classifier.py -q`

---

## 3. Hybrid retrieval (dense + sparse) and RRF

**Was:** `combine()` used a hardcoded `k=60`, treated both branches as equally
trustworthy, and `RRFFusion`/`RetrieverAgent` disagreed about `top_k`.

**Now:**
- **Weighted RRF** — `rrf_score = Σ wᵢ / (k + rankᵢ)`, scale-free and
  ordering-only, so a dense branch that returns cosine distances and a sparse
  branch that returns BM25 scores can be fused without any score gymnastics.
- Weights and `k` come from **`src/config.py`** (`RRF_DENSE_WEIGHT`,
  `RRF_SPARSE_WEIGHT`, `RRF_K`) so they are tunable from one place and from the
  environment.
- The retriever pulls a **wider per-branch pool** (`2 × top_k`) before fusing, so
  fusion has room to reorder, and returns exactly `top_k`.
- Dense and sparse run **concurrently** (`ThreadPoolExecutor`) — GPU-bound
  embedding overlaps CPU-bound BM25.
- A pre-computed query vector can be passed in to avoid double embedding.

**Tune it:** increase `RRF_SPARSE_WEIGHT` when exact legal terms / IDs matter,
the dense weight for paraphrase. Measure each setting with `evaluation/run_eval.py`.

---

## 4. Reranker: no invented percentages

**Was — the core defect:**
```python
similarity = 40.0 + 40.0 * (i / total)      # rank, not relevance
score = max(50.0, min(98.0, similarity))    # clamped into a "confidence"
```
A raw logit was mapped to a fake `40–99 %` number. It looked like a probability,
was never calibrated, and was then used to make routing decisions.

**Now:**
- `cross_encoder_score` is the **authoritative signal**: the BGE cross-encoder's
  normalized relevance in `[0, 1]` (sigmoid of the logit). It is explicitly
  **not** a probability that the answer is correct.
- `doc_authority` is added as a **bounded prior** (`MAX_AUTHORITY_PRIOR = 0.15`)
  — a tie-breaker that can never push an irrelevant chunk above a relevant one
  (enforced by `test_authority_prior_cannot_override_relevance`).
- `final_score` is on the same `[0, 1]` scale, used for **ordering and
  thresholding only**.
- `display_score` is a coarse `0–99` **label for the UI**, derived
  monotonically; it is never used in any decision.
- No signal ⇒ score `0.0`, never a fabricated `50`. Weak chunks are dropped by
  `filter_by_threshold`, so a bad query yields empty context and the system
  **abstains** instead of hallucinating.

**Acceptance thresholds from real data, not fixed scores:** accepted relevance
comes from `CROSS_ENCODER_MIN_SCORE` (env-configurable) and is set from
`evaluation/run_eval.py` output — see §13.

---

## 5. Confidence evaluation and abstention

**Was:**
```python
confidence = top_score
if has_intent:          confidence += 5.0     # magic constant
if has_priority_boost:  confidence += 5.0     # magic constant
confidence_val = min(0.98, confidence / 100.0)
```
Rank-derived, uncalibrated, and it could never express "I don't know".

**Now** (`DeterministicConfidenceEvaluator`):
- Confidence is the **calibrated relevance** of the best candidate plus a
  **bounded agreement bonus** (`0.08`) applied only when ≥ 2 candidates clear the
  min-score floor and sit within the agreement margin. A single weak hit never
  becomes "high".
- **Ranks and RRF scores are refused outright.** If no calibrated signal exists,
  the result is `score = 0.0`, `reason = "no_calibrated_signal"` → abstain.
- Three-way routing from `src/config.py`:
  - `≥ CONFIDENCE_HIGH_THRESHOLD (0.55)` → answer directly.
  - `≥ CONFIDENCE_MEDIUM_THRESHOLD (0.30)` → one corrective round.
  - `<  0.30` → **abstain**, no LLM call.
- Every decision returns its `signals` (top relevance, number of supporting
  candidates, bonus applied, whether an intent fired) so a decision is auditable.

**Verify:** `python -m pytest tests/unit/test_corrective_rag.py -q`

---

## 6. Arabic query understanding

**Was:** `classify_intent()` returned `{"intents": ["GENERAL"], "confidence": 1.0}`
for **every** query. Intent carried zero information, and the confidence
evaluator's "has intent" bonus was meaningless.

**Now:**
- **Real multi-intent classification** (`IntentClassifier`) over the canonical
  normalized text, across 12 guild domains (`MEMBERSHIP`, `RETIREMENT`,
  `HEALTH_INSURANCE`, `SALARY`, `REGULATIONS`, …).
- **Stem-tolerant matching** so `رواتب / راتب / راتبي` collapse to one intent.
- **Explainable**: returns ranked intents plus the matched triggers.
- Genuinely off-domain questions (e.g. "price of a flight ticket") correctly
  return `GENERAL` with `confidence = 0.0` — a real signal, not a placeholder.
- Dialect handling stays neural (AraT5) with graceful degradation to
  normalization when the model is unavailable; **spelling/paraphrase** is handled
  by normalization + stemming rather than a hardcoded replacement dictionary,
  preserving the project's "no word-replacement tables" principle.

**Verify:** `python -m pytest tests/unit/test_intent_classifier.py -q`

---

## 7. Reduced hallucination

**Was:** the system prompt explicitly forbade citations
(*"Do NOT mention source tags … inside your answer"*), and the context header
showed a fabricated percentage. A reader had no way to check a claim.

**Now:**
- **Config-toggleable grounding rule** (`ENABLE_ANSWER_CITATIONS`). When on, the
  model must end each factual sentence with the marker of the source it used,
  e.g. `[المصدر 2]`. An uncited sentence becomes visibly unsupported.
- **Honest context header** — the calibrated relevance is shown as a clearly
  labelled *"درجة الصلة"* display value, never as a claim of certainty.
- **Mandatory refusal phrasing** when the sources are insufficient.
- Each included source now carries `citation_index` and `relevance`, so
  `[المصدر N]` maps back to an exact chunk.
- Citation markers are **kept** by `clean_formatting` (they are the evidence),
  and stripped only if citations are disabled.
- `MAX_CONTEXT_CHARS` is config-driven instead of a hardcoded local.

**Verify:** `python -m pytest tests/unit/test_moderation.py tests/unit/test_agents.py -q`

---

## 8. Routing and real CRAG

**Was:** `AnswerRouter` returned `QUERY_EXPANSION` on MEDIUM confidence, but
**nothing anywhere executed that path** — the label was decorative. The profiler
also recorded stage names (`bm25`, `bge_m3`, `rrf`, `crag`) that do not exist in
`PipelineProfiler`, so most of the latency report was empty.

**Now:**
- **Real corrective retrieval**: on MEDIUM confidence the engine performs exactly
  one corrective round using an alternate query representation (ISRI-stemmed,
  good for exact legal wording), reranks and re-evaluates. The corrected result
  is adopted **only if the calibrated confidence strictly improves** — otherwise
  the original stands. The outcome is reported in `result["crag"]`.
- LOW confidence → `ABSTAIN_MESSAGE`, **LLM never called**.
- **All profiler stages now populated** with the canonical names
  (`cache, normalization, dialect_rewrite, dense_search, sparse_search, fusion,
  priority_boost, rerank, generation`).

**Verify:** the four CRAG routes (HIGH / MEDIUM / LOW / EMPTY) are exercised by
an end-to-end orchestrator smoke test; `tests/profiling/test_profiling.py`
asserts the canonical stage contract.

---

## 9. Document authority

**Was:** authority was decided by the **first** substring match in a dict
iteration, so a short key could shadow a more specific one.

**Now:** `lookup_doc_authority` matches the **longest** key, and the resolved
value is stored on the chunk at ingestion time (`doc_authority`) and carried in
Chroma metadata. The reranker prefers this exact value and only falls back to
substring matching for legacy data. It is applied as a bounded prior (§4).

---

## 10. Cache invalidation and Chroma ⇄ BM25 synchronisation

**Was — three separate desyncs:**
1. `ChromaIndexer.index_chunks` appended to BM25 on every re-ingest while Chroma
   used `upsert` → dense and sparse stores drifted apart.
2. `delete_document_chunks` deleted from Chroma only → BM25 kept serving deleted
   content.
3. `reset_storage_db()` wiped Chroma + the registry but **left the BM25 pickle**.
   Cached answers were never invalidated on upload / delete / re-ingest.

**Now:**
- `BM25Indexer.add_chunks` **replaces by `chunk_id`** (matching Chroma's upsert
  semantics) and is idempotent; `remove_document` rebuilds the index.
- The BM25 index is **persisted on every mutation**, so it survives restarts.
- `ChromaIndexer.delete_document_chunks` now deletes from **both** stores.
- `ChromaIndexer.sync_indexes()` runs **at startup**: it drops sparse chunks
  whose source no longer exists in Chroma and rebuilds BM25 from Chroma if the
  sparse store is empty. Either store is now reconstructible from the other.
- `reset_storage_db()` removes the BM25 index too.
- `SemanticCache` is **thread-safe** (re-entrant lock, atomic temp-file writes)
  and exposes `invalidate_all()` / `invalidate_session()`.
- **Every** admin mutation (upload / delete / re-ingest) calls
  `invalidate_after_kb_change()`.

**Verify:** `python -m pytest tests/unit/test_bm25_sync.py tests/unit/test_semantic_cache.py -q`

---

## 11. Evaluation framework (baseline first)

Built **before** any code change, so improvements are measurable.

- `evaluation/golden_set.json` — **34 queries** (31 answerable, 3 unanswerable)
  spanning 30 documents, with `gold_sources` and `reference_facts`.
- `evaluation/metrics.py` — pure, dependency-free IR metrics: **Recall@k,
  Precision@k, nDCG@k, Hit-Rate@k, MRR, MAP**.
- `evaluation/run_eval.py` — runs the **real** hybrid + rerank pipeline and
  reports retrieval metrics plus **abstention accuracy** and **context fact
  coverage**. It **fails soft**: with no index or models it prints a clear
  diagnostic (`Build the index first: python main.py ingest-all`) instead of a
  stack trace.
- The abstention threshold is **imported from `src.config`**, so the harness can
  never drift from the deployed routing thresholds.

**Verify:** `python -m pytest tests/unit/test_evaluation_metrics.py -q` (21 tests)

---

## 12. Performance and reliability

- **Singleton engine** (`ChatEngineHolder`): the embedding model, cross-encoder
  and BM25 index are built **once per process** instead of once per request.
- **Lazy heavy imports** (PEP 562) across `kb_ingestor`, `stage_01`, `stage_02`,
  `stage_03`, `stage_04`. `torch` / `transformers` / `chromadb` are imported only
  where actually used, so pure-Python logic is importable and **testable without
  a GPU** (this is what allows CI to run at all).
- **Startup warm-up** (`WARMUP_ON_STARTUP`) loads models in the FastAPI lifespan
  so request #1 is not penalised; `STRICT_STARTUP` fails the boot if a required
  model is missing (recommended in production).
- **SQLite connections are now closed** via a context manager — previously
  `with sqlite3.connect(...)` managed the transaction but leaked the handle.
- **Content-hash deduplication**: unchanged files are skipped on re-ingest.
- The previously **write-only** crawl cache is now a real cache
  (`get` / `has` / `list` / `clear`).

---

## 13. Running the evaluation (produces your numbers)

```bash
# 1. Build the index (one time — needs the models / GPU host)
python main.py ingest-all

# 2. Baseline-style retrieval report on the golden set
python -m evaluation.run_eval --k 5 10 20 --json eval_report.json

# 3. Re-run with reranking disabled to quantify the reranker's contribution
python -m evaluation.run_eval --no-rerank --json eval_fusion_only.json

# 4. Fast smoke subset
python -m evaluation.run_eval --limit 10
```

The report prints **Recall@k, nDCG@k, Hit-Rate@k, MRR, MAP**, abstention accuracy
and context fact coverage. Use these to set `CROSS_ENCODER_MIN_SCORE` and the
confidence thresholds **from data**, and to tune `RRF_*_WEIGHT`.

**Before/after procedure:** the original code is preserved in
`../_BASELINE_ORIGINAL/`. Run `run_eval.py` against both trees on the same index
and compare — that is the measurement-first comparison this work was built
around.

---

## 14. Test & quality status

```
python -m pytest tests -q     →  89 passed, 9 skipped
python -m ruff check src evaluation tests  →  All checks passed
```

The 9 skips are integration tests that need `chromadb`/`torch`; they run on a
machine where the full stack is installed. New tests written for this work:
`test_bm25_sync.py`, `test_intent_classifier.py`, `test_semantic_cache.py`,
`test_evaluation_metrics.py`, plus calibrated-scale assertions added to
`test_retrieval.py`, `test_corrective_rag.py`, `test_profiling.py`,
`test_moderation.py`.

---

## 15. Configuration added

All tunable from the environment (see `.env.example`):

`RRF_K`, `RRF_DENSE_WEIGHT`, `RRF_SPARSE_WEIGHT`, `RETRIEVAL_TOP_K`,
`RERANK_TOP_K`, `MAX_API_TOP_K`, `CROSS_ENCODER_MIN_SCORE`,
`CONFIDENCE_HIGH_THRESHOLD`, `CONFIDENCE_MEDIUM_THRESHOLD`,
`CONFIDENCE_AGREEMENT_BONUS`, `CONFIDENCE_AGREEMENT_MARGIN`,
`ENABLE_ANSWER_CITATIONS`, `MAX_CONTEXT_CHARS`, `CACHE_SIMILARITY_THRESHOLD`,
`CACHE_MAX_ENTRIES`, `USE_FP16`, `WARMUP_ON_STARTUP`, `STRICT_STARTUP`,
`LOG_LEVEL`.

---

## 16. Honest limitations

- **Retrieval numbers are not in this document.** Producing them requires the
  embedding models and a built index, which are not available in the environment
  this refactor was written in. The harness is ready; run §13.
- **Thresholds are principled defaults, not yet tuned on your corpus.** They are
  env-configurable precisely so you can set them from `run_eval.py` output.
- **AraT5 rewriting** is unchanged in spirit (neural dialect→MSA), but now
  degrades gracefully when torch/model is absent instead of failing the import.
- **Faithfulness** in the harness is a deterministic lexical proxy, not an LLM
  judge — deliberately, so it runs offline and reproducibly.
