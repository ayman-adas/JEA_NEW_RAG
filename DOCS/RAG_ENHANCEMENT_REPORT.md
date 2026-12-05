# RAG Enhancement Report: what was, what improved

Scope: the chat RAG and its retrieval (data going into the index, retrieval, reranking and the
answer/abstain decision, conversation, answer generation, cache, out-of-scope behaviour,
evaluation). Security, voice/WhatsApp and the rest were not part of this round.

## 1. Summary

- **A bug that hurt everything was found and fixed:** the cleaning step flattened every document
  into one line, so the chunker never saw paragraphs, articles or tables. Each document became
  **one giant chunk**. On real PDFs from `data/`: the pension system went from **1 chunk of 6,137
  words to 55 chunks**; the building law from 1 chunk to 32 (see section 3).
- Answers are now **checked before they are shown**: cited sources must exist, and every number
  must appear in the cited text. A failed check is retried once, then replaced by a safe message.
- The **fabricated facts in the prompt were removed** (30 JOD fee, January/July windows, ages 60/55).
- Follow-up questions, small talk, out-of-scope questions, tickets and the cache now behave
  sensibly and the same way on every channel (REST, streaming UI, voice).
- A **50-question evaluation set** and an evaluation runner that uses the real pipeline were added.
- Answers now show **exactly which source they used**: numbered chips in the text, and a card per
  cited source with document, page, section and the supporting line (section 9).
- The chat page has a **conversation sidebar**: new chat, previous chats with their answers and
  sources, delete (section 10).
- **235 tests pass** (unit; baseline before the work: 100 passed, 6 skipped) and `ruff` is clean.

**Tested on the real stack (section 8):** BGE-M3 and the reranker on the GPU, Claude writing the
answers, 13 of the 57 documents converted and indexed. On the 19 questions whose documents are
indexed, retrieval found the right document every time and none was wrongly refused. The test also
found two real retrieval problems (English questions, colloquial wording); both are fixed.

**Still open:** 44 documents are not converted yet, the flagged numbers have not been checked by a
person, and the final run with Ollama as the chat model has not been done (section 6).

## 2. What was, and what it is now

### A. Data going into the index

| Was | Now |
|---|---|
| `clean_document_text` ran the letter-folding normalizer, which also collapses all line breaks. Every document became one line; one document = one chunk. | Line breaks are kept (`light_clean_arabic`). Documents split by paragraph, article and table as the chunker was designed to. |
| Stored text (what the LLM and user read) had its spelling folded (ة→ه, أ→ا), so answers contained "نقابه", "ماده". | Original spelling is stored and embedded. Folding is used only for BM25 search keys and queries. |
| No document status. A draft amendment and the 1986 pension system could be served as current rules. | Every chunk carries `status` (current / draft / superseded) and `doc_title`. Rules are in `DOCUMENT_STATUS_RULES` (config). Drafts and old versions are excluded unless the question asks for them ("مشروع", "مقترح", "السابق"...). |
| Chunk text had no context ("the ceiling is 2500" with no benefit name). | The document title is embedded with every chunk and is searchable in BM25. |
| If the embedding model failed to load, ingestion wrote placeholder vectors into Chroma (silent index poisoning). | Ingestion now stops with a clear error instead. |

### B. Retrieval

| Was | Now |
|---|---|
| BM25 had no stemming: "للمهندسين" did not match "مهندس". | Light Arabic stemming (clitics and plural/feminine endings) at index and query time. |
| Search used one wording; the MSA rewrite *replaced* the user's question. | Every wording is searched (history-completed question, the user's own wording, MSA rewrite) and merged with RRF. A bad rewrite can no longer hide a match. |
| 15 candidates; `RETRIEVAL_TOP_K` / `RERANK_TOP_K` / `MAX_API_TOP_K` were defined but unused. | 30 candidates are reranked, the best 8 kept. Request `top_k` is capped by `MAX_API_TOP_K`. |
| Cutoff used a score that includes the authority bonus; the confidence gate used the raw score. A weak chunk could pass the cutoff because of the bonus. | Both use the raw cross-encoder score. |
| The reranker read up to 800-token parents but sees ~512 tokens, so long passages were cut silently. | Long parents are replaced by the precise child chunk (plus title) for scoring. |
| The "corrective" retry searched ISRI-stemmed text against an unstemmed index (rarely helped). | The retry now searches a pool twice as large and is kept only if confidence strictly improves. |
| The raw `AraT5-base` model was the default fallback and emits garbage. | The rewriter stays **off** unless a fine-tuned model exists. Its output is also validated. |
| An English question scored about 0.05 against an Arabic chunk, below the 0.10 floor, so it was refused. Found in the real-stack test. | An English question first gets a short Arabic search wording from the chat model (cached); that wording is searched first and used for reranking. |
| A colloquial question ("بيرجعوا لي المصاري") found the right chunk but the reranker scored it 0.002 (standard Arabic: 0.94). Found in the real-stack test. | If the first pass is not HIGH confidence, the question is restated in standard Arabic and retried once; kept only if confidence improves. Costs one model call, only on weak questions. |

### C. Conversation

| Was | Now |
|---|---|
| Follow-ups relied on an AraT5 "condense" task that was never trained; history never reached the LLM. | A simple rule: a short question that names no guild topic gets the previous question prepended. The original wording is searched too. The last 4 turns go into the prompt. |
| The web UI sent no history and no session id. | The UI sends a per-conversation session id and the last 6 turns. Saved conversations and a "New chat" button were added later (section 10). |
| "mixed" language (Arabic with a Latin word) produced an English answer. | The user's own text decides; Arabic with a Latin word is answered in Arabic. |

### D. Answer quality and honesty

| Was | Now |
|---|---|
| Prompt contained invented example facts (30 JOD, Jan/July, ages 60/55, "3rd floor", hours). | Removed. One fact-free example remains for the abuse-handling rule. |
| Nothing checked an answer after generation. | `validate_answer`: cited `[المصدر N]` must exist; every number must appear in the sources (Arabic-Indic digits and `1,500` handled). One retry, then "I couldn't confirm this". |
| No rule against computing or guessing numbers. | Prompt rules: copy numbers exactly; name document and year when sources disagree; state what is and is not confirmed when evidence is partial. |
| Duplicate files crowded the context. | Identical passages are sent once. |
| The streaming endpoint was a second, weaker copy of the pipeline (no escalation, Arabic-only refusals, a `NameError` on flagged answers). | One pipeline (`process_query` / `process_query_stream`) serves every channel. When verification changes streamed text, the UI receives a `replace` event. |

### E. Out-of-scope behaviour

| Was | Now |
|---|---|
| Every unanswered message (greetings, thanks, off-topic, an LLM outage) opened a support ticket automatically. | Small talk gets a short reply (no search, no LLM). Off-topic gets a scope message. A guild question the documents cannot answer says so and **offers** a ticket. A ticket is opened only on an explicit request or a "yes" to that offer, and not twice for the same question and session. |
| An LLM outage produced an empty answer (and a ticket). | A clear "unable to answer right now" message, no ticket offer. |
| No record of what could not be answered. | `data/logs/unanswered.jsonl` lists unanswered questions (find missing documents). |

### F. Cache

| Was | Now |
|---|---|
| The engine, admin routes and start-up each had their own in-memory cache; clearing one did not clear the others. | One shared instance (`get_cache()`). |
| Invalidated when an upload *started*, so stale answers could be re-cached while ingestion ran. | A knowledge-base version number is bumped when indexing or deletion *finishes*; entries from an older version are ignored (even across processes). |
| Key ignored language and history; a bare follow-up could be served to another user. | Key includes language and KB version; follow-ups are never cached; only verified, fully grounded answers are cached. |
| Whole source chunks stored per entry. | Slim sources (title, 300 characters, score). |

### G. Performance and admin quick fixes

- Embedder and reranker default to `auto` (GPU when available). On a ~4 GB GPU shared with Ollama,
  set `EMBEDDER_DEVICE=cpu` if memory is tight (measure first).
- Profiler now records a separate "Query Embedding" stage.
- Admin: delete now works (it called a method that did not exist) and removes chunks from Chroma
  **and** BM25; uploads are registered so they appear in the list; re-ingest accepts the ids the
  admin page sends; ingestion jobs run one at a time; BM25 writes are locked.

### H. Evaluation

| Was | Now |
|---|---|
| 34 questions, mostly checking a single generic word; 3 unanswerable. | **50 questions** (the maximum): 14 numeric service-card questions, 8 registration/services, 10 regulations, 8 other documents, 4 follow-ups with history, 3 out-of-scope + 1 small talk, 2 English. |
| Ran retrieval only, on the raw question, without the production steps; gold names (`..._parsed`) did not match ingested names. | Runs the **same pipeline as the chatbot**; matching ignores `_parsed`, `.pdf`, `.md`; facts are compared after the same Arabic folding. |
| Reported abstention accuracy only. | Also reports **wrong abstentions** (answerable questions refused), small-talk accuracy, and with `--answers` the answer fact rate and the verification rate. |

## 3. Evidence

**Chunking on real PDFs** (native text of files in `data/`; old = flattened one-line text):

| File | Words | Old chunks (longest) | New chunks (longest) |
|---|---|---|---|
| نظام_التقاعد_2023.pdf | 6,137 | 1 (6,137 words) | 55 (796) |
| قانون-البناء-الوطني-الأردني-0.pdf | 2,307 | 1 (2,307) | 32 (271) |
| نظام_التأمين_الصحي-0.pdf | 945 | 1 (945) | 8 (495) |
| منفعة_الحج.pdf | 186 | 1 (186) | 2 (186) |
| دوائر_وأقسام_النقابة.pdf | 212 | 1 (212) | 3 (97) |

**Tests:** 235 unit tests pass (was 100 passed, 6 skipped); the 6 chunker tests that were skipped now run. The tests that need the real models (`tests/integration`, one profiling benchmark) were updated for the new behaviour but have not been run.
New tests cover: text cleaning and stemming, answer validation and prompt grounding, follow-ups,
small talk and ticket flow, cache versioning, status filtering, multi-query merge, consistent
thresholds, the whole orchestrator with stubbed models (grounded answer, invented number,
retry, LLM outage, off-topic, streaming), English and colloquial query wording, and citations
(page/section location, per-claim snippets).

**UI check:** the app was started and the page opened in a browser. No script errors. A greeting,
an off-topic question and an unanswerable guild question each produced the right reply (with the
ticket offer for the guild question), and the page keeps a session id and the conversation
history. Test artifacts were removed from `data/` afterwards.

## 4. What the data folder revealed (affects accuracy more than any code)

The PDFs' built-in text is unreliable: 12 of 57 files have no usable text, and the rest show
swapped ligatures (e.g. "العالج" for العلاج, "املطلوبة") and reversed digits (2013 appears as 3102;
in the registration page a fee appears as "57" where the team's own notes say 75). Numbers are what
the new answer check protects, but they must be **right in the source text first**.

## 5. Not done (kept simple on purpose)

- Table linearization (tables stay as one block).
- Parent chunks still repeat the small overlap between neighbouring children (about 15%).
- Thresholds (0.10 / 0.30 / 0.55) and RRF weights are unchanged: they need your evaluation results.
- No stronger LLM was tested; GPU placement was not measured.
- Security items from the earlier review (default internal token, open webhooks, rate limits, PII logs)
  were not changed except that the ticket log no longer prints phone numbers and the ticket text
  notes when the phone number is a placeholder (the backend requires one: please confirm this
  contract with the backend team).

## 6. What you need to do next

1. **Convert the remaining 44 PDFs** with `python tools/convert_pdfs_claude.py` (about 360 pages;
   estimate from the 10-file run: roughly 2.6M input and 0.6M output tokens; check your price).
   **A person must check the flagged pages and every fee, limit, age and date** before the files go
   into `data/texts`. Pages where the two readings disagree on numbers matter most.
2. **Re-ingest** with `python main.py ingest-texts`. Required whenever the chunker changes; it was
   last needed for page and section data (section 9). Old indexes lack pages.
3. **Confirm the document statuses** in `DOCUMENT_STATUS_RULES` (config): `مشروع_تعديل...` = draft,
   `نظام_التقاعد_2023_(2)` = 1986 system (superseded), `النشرة_الارشادية_2022/2023` = superseded. These
   were inferred from the contents.
4. **Run the evaluation on everything** (`python -m evaluation.run_eval --answers`), then run it
   **again with `LLM_PROVIDER=ollama`** and compare. Claude proves the pipeline and the documents;
   it does not prove Ollama's answer quality. Tune thresholds and weights one change at a time.
5. **Fix the evaluation's MAP** (it prints values above 1.0, which is impossible).
6. **Decide the ticket phone-number behaviour** with the backend team.
7. **Before launch:** the security items in section 5, HTTPS in front of the app, backups of
   `data/storage`, and a habit of reading `data/logs/unanswered.jsonl`.
8. **Restore the API keys.** For local testing `USER_API_KEY` and `ADMIN_API_KEY` in `.env` were
   commented out (lines starting `#LOCALTEST#`), which lets anyone who can reach the server use
   the chat and turns the admin pages off. Remove the prefix and restart before any real use.
   Also change the default `INTERNAL_BYPASS_TOKEN`.

## 7. Testing with the Claude API, then back to Ollama

Ollama is the production setup. For the test phase the Claude API can stand in, switched by one
setting, so going back needs no code change:

| Setting | Test phase | Production |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `ollama` (default) |
| `ANTHROPIC_API_KEY` | your key (environment / local `.env`, never committed) | not needed |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` (default) | not needed |

- **Answers:** `generator_agent.py` now has an `anthropic` provider next to `ollama` and `openai`.
  If the key is missing or the call fails it falls back to the Ollama path as before.
- **PDF conversion:** `tools/convert_pdfs_claude.py` reads every page image with a Claude vision
  model, twice with differently worded prompts. It flags pages where the two readings differ or
  disagree on numbers, lists numbers that differ from the PDF text layer, caches finished pages so
  an interrupted run costs nothing extra, and writes to `data/converted` for review (never straight
  into the knowledge base). `--dry-run` counts pages without any API call; `--limit 3` tries a few
  files first; `--single-pass` halves the cost.
- **Pilot first:** 5 pilot pages were converted by hand into `data/pilot_conversion/`. On those,
  keyword search found the right fact for 10 of 10 questions against 6 of 10 on the PDFs' own text
  (the text layer had "57"/"11" where the page says 75/61, and the law was unreadable).
- **Privacy:** the pages are sent to an external API. Only do this with documents you are allowed to
  share; the tool never prints or stores the key.
- **Result:** run against the real API on 13 files (3 pilot, then 10 more). The output matched the
  hand transcription and read 75/61 where the text layer said 57/11. The 10-file run used about
  436k input and 105k output tokens and flagged 28 pages (most: digits differ from the text layer;
  the ones to check first: the two readings disagree on numbers).
- The Claude call retries on rate limits, overload and timeouts (1 s, then 3 s); the newer models
  reject the `temperature` setting, so it is not sent.

## 8. Test on the real stack (documents → index → retrieval → answer)

**Test setup.** A Python 3.11 environment in `.venv` (PyTorch 2.11 with CUDA 12.8, on an RTX 5070 Ti
laptop GPU), BGE-M3 and `bge-reranker-v2-m3` downloaded to `models/` (4.3 GB) and pointed to by
`BGE_M3_MODEL_NAME` / `BGE_RERANKER_MODEL_NAME` in `.env`. On that machine the antivirus inspects
HTTPS, so `certs/ca_bundle.pem` (standard roots plus the antivirus CA) is set in
`REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE`; a machine without that problem does not need it.

**`requirements.txt` has mistakes** (not edited): `msvc-runtime==1.2.3` and `python-bidi==0.6.0` do
not exist on PyPI, and `torch==2.3.1` cannot use a current NVIDIA laptop GPU or Python 3.13.

**Index.** 13 documents converted with Claude, 228 chunks, built with the real BGE-M3.

**Results** (50-question set; 19 answerable questions have their source document indexed):

| Measure | Result |
|---|---|
| Right document retrieved (19 questions) | 19 of 19 (16 of 19 on the first run, before the two fixes) |
| Wrongly refused (19 questions) | 0 |
| Answers passing the number and citation check | all |
| Answer facts correct | 17 of 19 fully; 2 scored low: `en-register` (English answer, Arabic reference facts: a metric artifact) and `reg-jo-docs` (not checked) |
| Out-of-scope refused | 3 of 3 |
| Questions whose document is not indexed | the answers read said "not found" or offered a ticket; no other benefit's numbers were presented as the answer (4 read, not all) |

**Not measured:** the other 31 questions, until all documents are converted. The overall figures
the runner prints mix indexed and non-indexed questions and are not meaningful yet.

## 9. Citations and evidence

| Was | Now |
|---|---|
| The API returned up to 5 raw chunks; the UI showed the title and the first 120 characters, not tied to the `[المصدر N]` numbers. | Only the sources the answer cites are returned, numbered like its markers. A card shows title, page, section, a draft/old-version tag and the supporting line. |
| Page markers in the converted files were dropped at ingestion. | Each chunk stores `page`, `page_end` and `section` (a heading, or the article header such as «المادة (12)»). |
| No way to see which line supported which claim. | The snippet is chosen from the answer lines that cite that source, searched in the full passage the model read, with the numbers that match the answer highlighted. |
| An abstaining answer showed unrelated sources. | An answer that cites nothing shows no sources. |
| UI: plain text. | Numbered chips in the text; clicking a chip opens the sources and flashes the card. |

The streaming endpoint sends the cards in the final `done` event (the answer is complete then);
cached answers carry them too. New file: `pipeline/stage_04_answer/citations.py`. The page and
section data need a re-ingest. The rendering was checked in the real page; a full live chat click-
through was not done (the page asks for an API key).

## 10. Chat interface: conversations

| Was | Now |
|---|---|
| One conversation per page load; reloading lost it. | A sidebar lists previous conversations (newest first, titled by the first question). |
| No way to start over without reloading. | A **New chat** button opens a clean conversation with its own session id, so follow-ups and tickets stay inside it. |
| Old answers and their sources were gone. | Opening a saved chat restores the answers with their numbered chips and source cards; follow-ups use that chat's history. |
| - | Delete a chat (with confirmation). On page load you start in a fresh chat with the saved ones listed. Works in Arabic and English; on a phone-width window the sidebar opens as an overlay. |

**Limits.** Conversations are stored **in the browser only** (local storage): not shared between
browsers or people, and cleared if site data is cleared. The last 50 chats are kept, 100
messages each. Switching chats is blocked while an answer is being written. Server-side history
that follows a user across devices would need a login and storage; it was not built.

Checked in the running app: new chat, reopen an earlier chat, a follow-up inside the reopened
chat, reload persistence and delete. The phone-width layout was only glimpsed, not tested.

## 11. Files changed

Source: `normalization.py`, `config.py`, `kb_ingestor/ingestion.py`, `pipeline/stage_01_understand/`
(`query_preprocessor.py`, `arat5_rewriter.py`), `pipeline/stage_02_retrieve/` (`bm25_search.py`,
`retriever_agent.py`), `pipeline/stage_03_verify_rerank/reranker.py`,
`pipeline/stage_04_answer/generator_agent.py`, `rag_chatbot_engine.py` (rewritten),
`core/rag_engine.py` (rewritten), `core/localization.py`, `core/smalltalk.py` (new),
`cache_db/semantic_cache.py` (rewritten), `cache_db/kb_version.py` (new),
`cache_db/ticket_registry.py`, `services/backend_client.py`, `monitoring/profiler.py`,
`api/main.py`, `api/routes_chat.py`, `api/routes_admin.py`,
`pipeline/stage_04_answer/citations.py` (new). Also `.env.example`, `.claude/launch.json`
(preview launch), `tools/convert_pdfs_claude.py` (new).

Evaluation: `evaluation/golden_set.json` (50 questions), `evaluation/run_eval.py`.

Tests (new): `test_text_and_stemming.py`, `test_answer_validation.py`, `test_conversation.py`,
`test_cache_version.py`, `test_retrieval_filters.py`, `test_engine_flow.py`, `test_ticket_flow.py`,
`test_citations.py`, `test_convert_tool.py`.
Edited: `test_localization.py`. Lint fixes (`ruff --fix`) touched a few unrelated imports in
`api/routes_voice.py`, `api/whatsapp_call_router.py`, `voice/whatsapp_webrtc.py` and
`tests/test_whatsapp_webrtc.py`.

## 12. Full document set (57 files) — conversion and evaluation

- All 57 PDFs (433 pages) were converted by Claude (each page read twice) and indexed: **1,516 chunks** (was 228).
- 188 pages were flagged. 167 differ only from the PDF text layer (expected: that layer is unreliable). **26 need a human check against the PDF**: 22 where the two readings disagree on numbers, 4 with unreadable parts. Lists are in the `.review.json` files in `data/converted`.
- Evaluation, 46 scored questions (was 19), Claude as the chat model:

| Metric | Result |
|---|---|
| Recall@5 / @10 | 0.95 / 0.98 |
| Hit rate@5 | 0.96 |
| MRR | 0.94 |
| Wrong refusals (answerable but refused) | 0.00 |
| Correct refusals (out of scope) | 1.00 |
| Small-talk accuracy | 1.00 |
| Context fact coverage | 0.98 |
| Answer fact rate | 0.77 |
| Answers passing verification | 0.87 |

- Known issues: nDCG and MAP print values above 1 (metric bug, not yet fixed); 13% of answers failed verification and need review; the four pension-file versions are all indexed and the current one must be confirmed.

## 13. Query vocabulary (dialect and everyday words)

Problem: people ask in Jordanian dialect or with everyday words ("شو بيغطي", "طبابة", "سلفة"), the documents use formal terms, and a small local model does not bridge the gap reliably. Answerable questions came back as "not found".

Fix (no model needed): `src/pipeline/stage_01_understand/lexicon.py` holds two small tables.
- `DIALECT`: dialect words and phrases -> standard Arabic. The question is restated before search, so the reranker sees a normal sentence.
- `TOPICS`: everyday words -> the terms the documents use (e.g. "طبابة" -> "التأمين الصحي", "مكرمة" -> "منفعة", "سلفة" -> "قرض"). The terms go into an extra search query and are also shown to the reranker.
- Words that merely share a stem with an unrelated word use exact matching ("عمرة" versus "عمري").
- `python tools/audit_lexicon.py` checks that every document term really appears in the documents (99 terms, 0 missing).
- To teach a new way of asking, add a line to one table. Switch off with `ENABLE_QUERY_LEXICON=false`.

Measured with `python -m evaluation.dialect_eval` (40 dialect/everyday-word questions, language model off, so only the tables count):

| | Lexicon off | Search only | Search + reranker |
|---|---|---|---|
| Right document in top 3 | 15 / 40 | 18 / 40 | **34 / 40** |
| Answered (not "not found") | 12 / 40 | 16 / 40 | **36 / 40** |
| Out-of-scope refused | 3 / 3 | 3 / 3 | 3 / 3 |

Also in this round: LM Studio support (`LLM_PROVIDER=openai`, `OPENAI_REASONING_EFFORT=none`), a tighter answer format (bold direct answer, short bullets), and rendering of lists and bold in the chat page.

### Final evaluation (Qwen3.5-9B via LM Studio, all 57 documents, cache cleared, 46 scored questions)

| Metric | Result |
|---|---|
| Recall@5 / @10 | 0.989 / 1.000 |
| Hit rate@5 | 1.000 |
| MRR | 0.953 |
| Wrong refusals (answerable but refused) | 0.00 |
| Correct refusals (out of scope) | 1.00 |
| Small-talk accuracy | 1.00 |
| Context fact coverage | 0.978 |
| Answer fact rate | 0.891 |
| Answers passing verification | 0.957 |

Earlier Claude run on the same set: answer fact rate 0.77, verified 0.87. nDCG and MAP still print values above 1 (metric bug, not fixed). Evaluation now clears the answer cache first; before that, cached answers were counted as unverified.
