# JEA Assistant — Run Guide (setup → full indexing → run → test)

Short practical guide to get the system running from scratch with a complete index.

---

## 0. What you need

- Python 3.9+ (the project is tested on 3.9).
- ~16 GB RAM; Apple Silicon (MPS), NVIDIA GPU (CUDA) or CPU all work (CPU is slower).
- An OpenAI API key (the answer model and the PDF vision conversion use it).
- ~5 GB disk for the local models (BGE-M3 embedder + BGE reranker).

---

## 1. One-time setup

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.kb_ingestor.download_models    # BGE-M3 + reranker (add --mirror if Hugging Face is blocked)
```

Create `.env` from the example and fill in at least these:

```bash
cp .env.example .env
```

| Variable | What it is |
|---|---|
| `OPENAI_API_KEY` | your OpenAI key (never commit it) |
| `OPENAI_MODEL` | answer model, e.g. `gpt-6-luna` |
| `ADMIN_API_KEY` / `USER_API_KEY` | keys for the API (`openssl rand -hex 32`) |
| `JEA_BACKEND_URL` | JEA backend for tickets / personal data (optional locally) |

Everything else has safe defaults in `src/config.py`.

---

## 2. Where the data lives

| Folder | Content |
|---|---|
| `data/قواعد`, `data/ملفات تحتوي على جداول`, `data/pdfs` | **source PDFs** (official documents) |
| `data/converted/` | PDFs converted to Markdown + a `.review.json` per file (review area) |
| `data/texts/` | **the knowledge base** — only what is here gets indexed |
| `data/flows/` | scenario/behaviour guide (tone, routing, when to transfer — *not* a source of facts) |
| `data/storage/` | the index: Chroma (vectors), BM25, document catalog, registry |

Facts come only from `data/texts`. The scenario guide in `data/flows` teaches behaviour and routing only.

---

## 3. Full indexing

### 3a. Convert the PDFs (only needed for new or changed PDFs; costs API calls)

```bash
python tools/convert_pdfs.py            # each page is read twice by the vision model and compared
python tools/convert_pdfs.py --third-reading   # third reading for pages where the two readings disagreed
python tools/convert_pdfs.py --promote  # copy the clean files into data/texts
```

- Pages are cached in `data/converted/.cache/`, so re-running only processes new pages.
- `--promote` **holds back** any file that still has a disputed page (`HELD ... pages [..] need checking`).
  To release it: open the page in the PDF, fix the text in `data/converted/<name>.md`, then in
  `<name>.review.json` add `"resolved_by": "manual check"` to that page entry and run `--promote` again.
- Duplicates of a file already in `data/texts` are skipped automatically (`SKIP ... same content as`).
- `python main.py ingest-pdfs` runs convert + promote + incremental index in one go.

### 3b. Build the index

Full rebuild (wipes the index and re-indexes all of `data/texts`):

```bash
HF_HUB_OFFLINE=1 python main.py ingest-texts
```

Incremental (after adding / editing / renaming / deleting files — only changes are processed):

```bash
HF_HUB_OFFLINE=1 python main.py ingest-texts --no-reset-db
```

Each document gets an LLM profile (title, year, series, draft flag). It is used to mark older editions
as *superseded* and drafts as *draft*, so the assistant does not present them as current.

### 3c. Check that everything is indexed

```bash
HF_HUB_OFFLINE=1 python main.py ingest-texts --no-reset-db   # should end with "done: 0 files indexed"
```

The output lists every file. Current state: **57 files, 795 chunks**, the same count in Chroma and in BM25.

---

## 4. Run

```bash
HF_HUB_OFFLINE=1 python main.py serve          # web UI + API on http://localhost:8000
HF_HUB_OFFLINE=1 python main.py chat           # chat in the terminal (keeps history)
```

API example:

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "X-API-Key: $USER_API_KEY" -H "Content-Type: application/json" \
  -d '{"query": "كم سقف منفعة الحج؟", "session_id": "test-1"}'
```

Other endpoints: `/api/chat/stream` (streaming), `/api/search` (retrieval only), admin UI and `/api/admin/*` (admin key).

Docker alternative: `docker compose up --build` (mounts `./data`, so build the index first).

---

## 5. Test (quick — no need for the long runs)

```bash
# unit tests (< 1 s)
python -m pytest -q tests/unit -p no:cacheprovider

# answer quality on a question set (about 3 min for 20 questions with 6 workers)
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -u -m evaluation.run_eval golden \
  --answers --workers 6 --set evaluation/new20_set.json --json data/logs/new20.json

# re-run only some questions
... --only chain-etc-1 chain-pay-2
```

| Question set | Content |
|---|---|
| `evaluation/golden_set.json` | 62 core questions |
| `evaluation/fresh_set.json` | 20 document-grounded questions |
| `evaluation/random20_set.json` | 20 random from the two above |
| `evaluation/new20_set.json` | 20 new questions: conversation chains with history, plus 4 refusals |

The eval reports retrieval (recall@5, nDCG) and `behaviour_ok`: the right action, and the key facts appear in the answer.

---

## 6. How a question is answered (one-paragraph architecture)

1. **Understand.** The LLM rewrites the message as a standalone question, splits it into sub-questions, and writes Arabic search queries.
2. **Retrieve.** Hybrid search: BGE-M3 vectors in Chroma plus Arabic BM25, merged with RRF.
3. **Rerank.** A cross-encoder reranks the results and keeps the top 6 per sub-question.
4. **Compose.** The LLM writes the answer from the sources only, as exact-quote claims. Website (published) answers win over PDFs when they conflict.
5. **Verify.** A mechanical check and an LLM review run on the answer, with up to 2 repair rounds. Nothing unverified is shown.
6. **Transfer.** Staff cases go to the right department using the routing table built from `data/flows`.

The main code is in `src/assistant/` (`engine.py`, `retrieval.py`, `composer.py`, `verifier.py`) and `src/kb_ingestor/`.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| Very slow / stuck on startup | models not downloaded → run `download_models`; keep `HF_HUB_OFFLINE=1` |
| Everything slow while testing | don't run two GPU jobs at once (eval + server compete for MPS/GPU) |
| A document is never found | is it in `data/texts`? was it `HELD` at promote? re-run `ingest-texts --no-reset-db` |
| Renamed a file | just run `ingest-texts --no-reset-db` (old entry is removed, new name indexed) |
| `ModuleNotFoundError: src` | run from the project root (or `PYTHONPATH=.`) |
| 401 from the API | wrong / missing `X-API-Key` header |
