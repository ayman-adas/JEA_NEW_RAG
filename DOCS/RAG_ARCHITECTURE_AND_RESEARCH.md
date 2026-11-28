# JEA Smart Assistant — RAG Architecture, Research Mapping & Data Readiness

## 1. Research Foundation & Pipeline Mapping

This system implements the production RAG architecture outlined in the AI Engineering & RAG roadmaps (`bishwaghimire/ai-learning-roadmaps`, `rag-roadmap.md`) and maps each stage to peer-reviewed IR/LLM research:

| Pipeline Stage | Research Basis | Implementation in Repo |
|---|---|---|
| **1. Pre-Process & Query Decomposition** | *Query Rewriting for Retrieval-Augmented LLMs* (Ma et al., 2023) | `src/assistant/understanding.py` — decomposes multi-part queries into self-contained Arabic `sub_questions`, with `PREPROCESS_MIN_CONFIDENCE` (`0.45`) confidence gating to ignore low-confidence rewrites/routing |
| **2. Parent-Child Chunking ("Small-to-Big")** | Hierarchical indexing for precision + context | `src/config.py` (`CHILD_CHUNK_TOKENS=220`, `PARENT_CHUNK_TOKENS=800`), `src/kb_ingestor/` |
| **3. Sparse Lexical Retrieval (BM25)** | *The Probabilistic Relevance Framework: BM25 and Beyond* (Robertson & Zaragoza, 2009) | `src/pipeline/stage_02_retrieve/bm25_search.py` — inverted index + min-heap top-k + Arabic light stemming |
| **4. Dense Multilingual Retrieval** | *BGE M3-Embedding* (Chen et al., 2024) | `src/pipeline/stage_02_retrieve/retriever_agent.py` — ChromaDB vector search with graceful BM25-only fallback if vector store is unavailable |
| **5. Reciprocal Rank Fusion (RRF)** | *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (Cormack et al., 2009) | `src/pipeline/stage_02_retrieve/rrf_fusion.py` — weighted scale-free fusion (`RRF_K=60`) |
| **6. Cross-Encoder Reranking** | *Passage Re-ranking with BERT* (Nogueira & Cho, 2019) | `src/pipeline/stage_03_verify_rerank/reranker.py` — `bge-reranker-v2-m3` (ONNX INT8 / PyTorch) with `RERANK_CPU_MAX_CANDIDATES=30`, `RERANK_CPU_MAX_LENGTH=512`, and document diversity slots |
| **7. Corrective Retrieval (CRAG)** | *Corrective Retrieval Augmented Generation* (Yan et al., 2024) | `src/assistant/retrieval.py` — triggers expanded corrective search when top rerank relevance `< 0.35`, and escalates to staff when evidence is missing |
| **8. Grounded Composition & Self-Verification** | *Self-RAG* (Asai et al., 2023); *RAG* (Lewis et al., 2020) | `src/assistant/composer.py`, `src/assistant/verifier.py` — exact quote matching (Aho-Corasick / RapidFuzz) + Arabic numeric/word-number verification + repair loop |
| **9. Conversational Slot-Filling & Escalation** | Stateful multi-turn dialogue management | `src/assistant/engine.py` — captures multi-line transfer details (ID, address, date, phone) and handles `TEL-17` price-discrepancy protocol |
| **10. Model Router & Fallback Gateway** | Production LLM Gateway pattern | `src/llm/client.py` — OpenAI + Anthropic protocol support, `max_tokens` auto-growth on `length`/`max_tokens`, streaming JSON escape decoding, and automatic provider/model fallback |
| **11. Observability & Tracing** | Per-request pipeline tracing | `src/monitoring/tracing.py` — `TraceRecorder` capturing `preprocess` (confidence, ignored flag), `retrieve`, `compose_verify`, and total latency |
| **12. Retrieval & Ranking Evaluation** | *RAGAS* (Es et al., 2023) & IR metrics | `evaluation/metrics.py`, `tests/unit/test_evaluation_metrics.py` (`Recall@k`, `Precision@k`, `MRR`, `NDCG@k`, `MAP`) |

---

## 2. Engineering Fixes Verified in Code

- **No 150-question limit**: `FlowLibrary` (`src/assistant/flows.py`) loads all **207** dialogue scenarios (`MEM-01..31`, `PAY-01..06`, `RET-01..15`, `TKF-01..08`, `HLT-01..36` + `HLT-37`, `ESV-01..15`, `APP-01..24`, `TRN-01..11`, `ENG-01..05`, `DIV-01..04`, `BRN-01..04`, `INV-01..03`, `TEL-01..17`, `CMP-01..06`, `OUT-01..10`, `GEN-00..10`) plus **33** reference tables (**240** total flows).
- **No mid-word truncation**: Fixed `respond_stream()` budget (`max(4000, LLM_MAX_TOKENS)`), Anthropic `stop_reason == "max_tokens"` retry, `chat_json` truncation retry, `stream_json_answer_field` JSON escape decoding + unclosed-string detection (`LLMTruncatedError`), and added `split_whatsapp_message()` in `src/assistant/formatter.py`.
- **Verified streaming parity**: Text/WhatsApp streaming (`respond_stream`) routes through the full verified `respond()` pipeline so streaming replies match non-streaming accuracy.
- **Test Coverage**: `242` unit tests + `10` API integration tests passing, plus `python -m compileall -q src` clean.

---

## 3. Data & Environment Gaps (Action Items for JEA / Content Team)

1. **Conflicting Telecom Pages**: Two pages on `jea.org.jo` list conflicting Orange fiber/line prices (e.g., `260/600 Mbps` vs `60/120/400/1000 Mbps`). The legacy table should be archived or removed.
2. **Health Insurance Discrepancies**:
   - `شباب 1` outpatient coverage is `90%` on the webpage vs `80%` in the 2026 Youth brochure; doctor visit is `90%` vs `100%`.
   - The general 2026 Health Insurance Instructions PDF could not be parsed cleanly, leaving waiting periods/exclusions sourced from the 2023 booklet.
3. **Pension Tier 150**: Youth page states 10 years from graduation (`12 JD/month`), while the Official Gazette news item states 5 years then transition to tier 500.
4. **Image-Only & Unstructured Data**:
   - Branch names, phone numbers, and working hours are published as images on the website and require plain text.
   - The 2026 Medical Network PDF needs structured tabular export (Name, Specialty, Area, Phone, Facility Type), and labs/radiology/pharmacies after page 118 were incomplete.
5. **10 App Services Needing Descriptions**: Services such as `تفقد حال`, `طلب التوريد المؤسسي`, `طلب صرفية مقيم`, `تحويل من رصيد الرواتب التقاعدية`, and `الدخول من خلال الواتس اب` have only titles without documented rules/steps.
6. **Deployment Environment**: Ensure a valid `ANTHROPIC_API_KEY` (or OpenAI/Ollama fallback) is configured in `.env` and rebuild `data/storage/chroma_db` via `batch_ingest` if upgrading `chromadb` versions.
