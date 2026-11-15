# 🇯🇴 Arabic PDF Parser & Production Agentic RAG Chatbot System
### Jordan Engineers Association (نقابة المهندسين الأردنيين)

An end-to-end **Agentic Arabic RAG (Retrieval-Augmented Generation) Engine, Vision PDF Parser, and Multi-Turn AI Assistant** built specifically for the Jordan Engineers Association (JEA).

The system indexes official engineering bylaws, guidelines, and member services scenarios, handles Jordanian dialect nuances, executes hybrid dense/sparse retrieval with cross-encoder reranking, and features an autonomous **Quality & Verification Agent** that enforces factual accuracy, fee correctness, and multi-turn conversational intelligence across WhatsApp, Web, and Voice channels.

---

## Table of Contents
- [Key Capabilities & Features](#-key-capabilities--features)
- [System Architecture & Multi-Agent Pipeline](#-system-architecture--multi-agent-pipeline)
- [Knowledge Base & Services Coverage](#-knowledge-base--services-coverage)
- [Quick Start & Deployment Guide](#-quick-start--deployment-guide)
  - [Docker Production Deployment (Recommended)](#docker-production-deployment-recommended)
  - [Local Development Setup](#local-development-setup)
- [Daily Cron Sync (Offices & Medical Directory)](#-daily-cron-sync-offices--medical-directory)
- [API Reference & Deep Search](#-api-reference--deep-search)
- [Automated Testing & Quality Verification](#-automated-testing--quality-verification)
- [Master Feature Comparison Matrix](#-master-feature-comparison-matrix)
- [License](#-license)

---

## 💡 Key Capabilities & Features

1. **Grounded Agentic Synthesis (No Hardcoded Fallbacks)**:
   - Dynamic routing through `AnswerRouter`: When relevant evidence candidates exist (`candidates_count > 0`), the context is handed directly to the LLM (`GENERATION` / `QUERY_EXPANSION`), avoiding canned error messages and allowing natural, context-aware synthesis.
2. **Quality & Factual Verification Agent (Guardrail & Self-Correction)**:
   - `validate_answer` deterministically audits numbers, fees (e.g. 136 JOD, 200 JOD, 600 JOD), percentages, and dates against retrieved sources.
   - **Contradiction Guard**: Prohibits requiring active membership or professional ranks on new graduate enrollment requests.
   - **Self-Correction Loop**: If validation fails, triggers an automatic one-time strict retry prompt before replying.
3. **Advanced Multi-Turn Context & Dialogue Memory**:
   - `QueryPreprocessor.condense_history` extracts overarching domain anchors (`domain_anchor`) across full dialogue sessions.
   - Recognizes follow-ups, pronoun references, and nationality extensions (e.g., Jordanian graduates $\rightarrow$ Egyptian/Arab $\rightarrow$ Foreign/German engineers) without losing conversation state.
   - Stateful multi-turn persistence via SQLite-backed `SessionManager`.
4. **Hybrid Retrieval (Dense BGE-M3 + Sparse Arabic BM25 + Weighted RRF)**:
   - Combines semantic vector similarity search via **BAAI/bge-m3** with lexical precision search (**ISRI Stemmed Arabic BM25**).
   - Results fused via Reciprocal Rank Fusion (RRF) and reranked using **BAAI/bge-reranker-large / v2-m3** with calibrated score floors (`CROSS_ENCODER_MIN_SCORE = 0.05`).
5. **Deep Search & Admin Knowledge Base Integration**:
   - `/search` endpoint returns normalized chunks with `id`, `filename`, `file_name`, `title`, `text`, `score`, and `page` metadata for live document inspection in admin dashboards.
6. **Vision-Based Document Parsing**:
   - Processes complex RTL Arabic documents, table structures, and legal PDFs using PyMuPDF and vision-enhanced parsing with Qwen2.5-VL.

---

## 🏗️ System Architecture & Multi-Agent Pipeline

```
[User Query / WhatsApp / Web / Voice]
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Understanding & Intent Agent (QueryPreprocessor)         │
│    • Language detection & Jordanian dialect to MSA rewrite   │
│    • Multi-turn history condensation & domain topic anchors │
│    • Multi-intent tagging (MEMBERSHIP, HEALTH, PENSION...)  │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Hybrid Retrieval Agent (RetrieverAgent)                  │
│    • Dense Semantic Search: BGE-M3 in ChromaDB              │
│    • Sparse Lexical Search: Arabic Normalized BM25          │
│    • Fusion: Reciprocal Rank Fusion (RRF k=60)              │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Calibrated Reranker & Confidence Judge                   │
│    • Cross-Encoder Reranking: BGE-Reranker-Large            │
│    • CRAG Evaluation: HIGH, MEDIUM, LOW confidence scoring  │
│    • Priority Candidate Preservation (Top 5 preserved)      │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Answer Routing & Generator Agent (ResponseGeneratorAgent)│
│    • Response generation with Ministral-3:8b / Qwen2.5      │
│    • Reasoning / think stream filtering & offensive flagger │
│    • Strict adherence to AGENTS.md response structure       │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Quality & Verification Agent (validate_answer)           │
│    • Strict number, fee, and citation validation            │
│    • Contradiction guardrail against false prerequisites    │
│    • Autonomous retry loop if hallucination is detected     │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
     [Verified, Grounded Response Delivered to User]
```

---

## 📚 Knowledge Base & Services Coverage

The knowledge base indexes official documents, regulations, and **198 comprehensive member services scenarios** across 16 core syndicate domains:

| Code | Syndicate Department | Coverage & Key Rules |
| :--- | :--- | :--- |
| **MEM** | Membership & Registration | Jordanian graduates (136 JOD), Arab engineers (200 JOD), Foreign engineers (600 JOD, work contract, Ministry of Higher Education equivalency), power of attorney rules. |
| **PAY** | Financial & Unified Payments | Unified Payment & Inquiry portal, e-FAWATEERcom, installment agreements, double-deduction escalations. |
| **RET** | Pension Fund | Youth pension tiers, frozen subscription settlements, installments up to 84 months, reduced disability/death thresholds. |
| **TKF** | Social Solidarity Fund | Solidarity caps (up to 50,000 JOD), age eligibility (< 45/50 years), fee structures, Cancer Care Program tiers. |
| **HLT** | Health Insurance 2026 | Youth Health programs (1, 2, 3), family discounts, hospital coverage rates (80%–100%), Shifa follow-ups. |
| **APP** | Unified Mobile App (JEA) | Digital engineer card, QR verification, profile updates, unemployment pension deferral. |
| **TEL** | Telecom Offers | Umniah Smart lines & Fiber, Orange Syndicate Line & Fiber, official carrier partnerships. |
| **TRN** | Engineers Training Academy | Course withdrawal policies, refund tiers, FIDIC international accreditation, 75% attendance rule. |
| **ENG** | Engineering Offices & Scope | Head of specialty requirements, office classification, permit jurisdictions. |
| **INV** | Investment & Real Estate | Youth residential plots, 1 JOD downpayment initiatives, installment financing. |

---

## 🚀 Quick Start & Deployment Guide

### Docker Production Deployment (Recommended)

1. **Clone the repository and select production branch:**
   ```bash
   git clone -b new_version_2 https://github.com/ayman-adas/JEA_NEW_RAG.git
   cd JEA_NEW_RAG
   ```

2. **Configure environment (`.env`):**
   ```bash
   cp .env.example .env
   ```
   Set your keys and model preferences:
   ```ini
   ADMIN_API_KEY=your_admin_secret_key
   USER_API_KEY=your_user_secret_key
   OLLAMA_CHAT_MODEL=ministral-3:8b
   EMBEDDER_DEVICE=cpu   # or cuda if NVIDIA GPU is present
   RERANKER_DEVICE=cpu   # or cuda if NVIDIA GPU is present
   ```

3. **Start the Docker stack:**
   ```bash
   docker-compose up -d --build
   ```

4. **Verify container status:**
   ```bash
   docker ps
   # Logs check:
   docker logs -f jea-rag-service
   ```

---

### Local Development Setup

1. **Set up Python Virtual Environment (Python 3.11–3.12):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Download required models:**
   ```powershell
   python -m src.kb_ingestor.download_models
   ```

3. **Run Knowledge Base Batch Ingestion:**
   ```powershell
   python -m src.kb_ingestor.batch_ingest --index-only --no-reset-db --texts-dir data/texts
   ```

4. **Launch FastAPI Development Server:**
   ```powershell
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
   ```

---

## 🔄 Daily Cron Sync (Offices & Medical Directory)

The system automatically synchronizes accredited engineering offices and medical network entities with live syndicate APIs:

- **Command:** `cron_sync_offices.py --all`
- **Execution Script:** `scripts/run_cron_docker.sh`
- **Crontab Entry (Server):**
  ```cron
  0 2 * * * /var/www/html/JEA_NEW_RAG/scripts/run_cron_docker.sh --all >> /var/log/jea_cron_sync.log 2>&1
  ```
- **Sync Features:**
  - Content-hash verification (skips re-indexing if API data has not changed).
  - Safe file permissions handling inside root/non-root containers.
  - Automatically updates `دليل_المكاتب_الهندسية_المعتمدة.md` and `دليل_الجهات_الطبية_المعتمدة.md`.

---

## 📡 API Reference & Deep Search

### 1. `POST /api/chat` — Conversational RAG
Used by WhatsApp Webhook, Web Chat, and Mobile App.

```bash
curl -X POST "http://localhost:8000/api/chat" \
     -H "Content-Type: application/json" \
     -H "X-API-Key: your_user_api_key" \
     -d '{
       "query": "وصاحبي مصري، وصاحبي الثاني ألماني شو رسومهم؟",
       "session_id": "wa_962790000000",
       "history": [
         {"role": "user", "content": "شو الوثائق المطلوبة لتسجيل المهندس الأردني؟"},
         {"role": "assistant", "content": "الوثائق المطلوبة... ورسوم الانتساب 136 ديناراً."}
       ]
     }'
```

### 2. `POST /api/search` — Deep Hybrid Search
Returns raw document chunks with metadata without calling the LLM. Used for deep document search in the Admin Dashboard.

**Response Structure:**
```json
{
  "query": "شروط تسجيل المهندسين الاجانب",
  "results": [
    {
      "id": "text_شروط_تسجيل_المهندسين_الاجانب_c1",
      "filename": "شروط_تسجيل_المهندسين_الاجانب.md",
      "file_name": "شروط_تسجيل_المهندسين_الاجانب.md",
      "title": "شروط تسجيل المهندسين الاجانب",
      "text": "الوثائق المطلوبة لتسجيل المهندسين الأجانب: 1- جواز سفر... رسوم 600 دينار...",
      "score": 0.95,
      "final_score": 0.95,
      "page": 0,
      "section": "الوثائق المطلوبة لتسجيل المهندسين الأجانب"
    }
  ],
  "language": "ar"
}
```

### 3. `POST /api/chat/stream` — Streaming SSE Endpoint
Streams LLM tokens in real-time via Server-Sent Events for fast Time-to-First-Token (< 1.5s).

---

## 🧪 Automated Testing & Quality Verification

The repository contains an automated Pytest suite testing all 16 departments and multi-turn scenarios:

```powershell
# Run the complete scenario test suite
pytest tests/unit/test_docs_scenarios.py -v
```

### Key Test Cases Verified:
- `test_mem_01_and_02_jordanian_and_arab_fees_retrieval`: Validates 136 JOD and 200 JOD fees.
- `test_mem_24_foreign_engineer_fee`: Validates 600 JOD foreign engineer registration fees.
- `test_mem_01_followup_fees_and_submission`: Validates multi-turn context retention and power of attorney submission rules.
- `test_mem_02_and_03_followup_egyptian_and_german`: Validates multi-turn nationality transition (Egyptian & German engineers).
- `test_factual_validation`: Tests rejection of hallucinated fees not present in sources.
- `test_ret_06_installments_up_to_84_months`: Validates pension fund installments.

---

## 📊 Master Feature Comparison Matrix

| Capability | Legacy Baseline | Current Production System | Status |
| :--- | :--- | :--- | :---: |
| **LLM Synthesis** | Deterministic cutoff on low scores | **Evidence-backed generation with CRAG** |  Active |
| **Factual Quality** | Unchecked model generation | **Quality Agent auditing numbers & fees** |  Active |
| **Foreign Engineers** | Missing documentation in KB | **Full Arabic & Foreign Bylaws Indexed** |  Active |
| **Deep Search API** | Missing `filename` & `id` | **Full metadata returned for Admin UI** |  Active |
| **Multi-Turn Context** | Single-turn regex replacement | **Topic Anchoring + Stateful SQLite Memory** |  Active |
| **API Directory Sync** | Manual document updates | **Automated Cron Sync (Offices + Clinics)** |  Active |
| **Retrieval Architecture**| Dense vector only | **BGE-M3 + Arabic BM25 + Weighted RRF** |  Active |

---

## 📜 License

Designed and developed for the **Jordan Engineers Association (نقابة المهندسين الأردنيين)**.
All rights reserved © 2026.
