# Hand-off notes

Read this first, then `README.md`. Full details of the enhancement work: `DOCS/RAG_ENHANCEMENT_REPORT.md`; a readable overview with illustrations: `DOCS/Chatbot_Improvements_Overview.pdf`.

## Set up on a new machine

1. Create a virtual environment (Python 3.11) and install:
   - GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu128` (CPU: `pip install torch`)
   - `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill in real values (never commit `.env`):
   - set `ADMIN_API_KEY` and `USER_API_KEY` (`openssl rand -hex 32`)
   - `LLM_PROVIDER=ollama` for production; `anthropic` plus `ANTHROPIC_API_KEY` for testing
3. Download the two models (not in the repo, about 4.3 GB). They download automatically on first run, or into a local folder pointed to by `BGE_M3_MODEL_NAME` and `BGE_RERANKER_MODEL_NAME`:
   - `BAAI/bge-m3`
   - `BAAI/bge-reranker-v2-m3`
4. Build the search index from the checked texts: `python main.py ingest-texts`
5. Run: `python main.py serve --port 8000`, then open http://localhost:8000

## What is in `data/`

- `data/قواعد`, `data/ملفات تحتوي على جداول`: the source PDFs.
- `data/converted`: Markdown made by `tools/convert_pdfs_claude.py` (Claude reads each page image twice). `.review.json` files list pages to check.
- `data/texts`: the Markdown that `ingest-texts` indexes.
- The search index (`data/storage`) is NOT in the repo; it is rebuilt in step 4.

## Open items before launch

- **Human check of 26 pages** where the two readings disagree on numbers (22) or text is unreadable (4). See the `.review.json` files.
- Four versions of the pension system are indexed. Confirm which is current and update `DOCUMENT_STATUS_RULES` in config.
- 13% of evaluation answers failed the verification check; review them.
- Run the evaluation again with `LLM_PROVIDER=ollama` (`python -m evaluation.run_eval --answers`).
- nDCG and MAP now stay at or below 1 (a documents-counted-once fix).
- HTTPS in front of the server. Rate limits are built in (`RATE_LIMIT_CHAT_PER_MINUTE`, `RATE_LIMIT_TICKETS_PER_HOUR`) but are per process.
- The corpus has no overview of all member benefits. "What are the association's benefits?" matches `فوائد العضوية.md`, which is the Chemical Process Safety Society's page, so the answer is wrong or refused. Add an overview document.
- Voice and WhatsApp channels are untested. The ticket flow is untested against the real backend.

## Security behaviour (fails closed)

The server now REFUSES requests when its secrets are missing, instead of letting everyone in:

| Missing | Effect |
|---|---|
| `USER_API_KEY` and `ADMIN_API_KEY` | chat, search and voice are refused (503 / closed) |
| `INTERNAL_BYPASS_TOKEN` | the backend-to-RAG shortcut is closed (it no longer has a built-in default) |
| `WHATSAPP_APP_SECRET` / `WHATSAPP_WEBHOOK_VERIFY_TOKEN` | the webhook is refused |

For local testing only, set `ALLOW_INSECURE_DEV=true` in `.env` to run without them. Never in production.
The direct-SDP call payload and `/api/whatsapp/calls/end` need the internal token.

Other behaviour to know: the answer is generated and verified before any text is streamed; a bullet with an
unsupported number or claim is dropped instead of discarding the whole answer; history from the client is capped
(20 turns, 2000 characters each); `pickle` is used for the BM25 index file (keep `data/storage` private).

## Query vocabulary

`src/pipeline/stage_01_understand/lexicon.py` maps dialect and everyday words to the terms the documents use. Add new ways of asking there, then run `python tools/audit_lexicon.py` (checks the terms exist in `data/texts`) and `python -m evaluation.dialect_eval` (measures the effect). See section 13 of `DOCS/RAG_ENHANCEMENT_REPORT.md`.

## Local model (LM Studio)

Set `LLM_PROVIDER=openai`, `OPENAI_BASE_URL=http://localhost:1234/v1`, `OPENAI_MODEL=<model id>`, `OPENAI_API_KEY=lm-studio`, and for Qwen3.5 `OPENAI_REASONING_EFFORT=none` and `OPENAI_TIMEOUT=120`.
