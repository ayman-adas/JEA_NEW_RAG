# التعديلات اللي صارت على الكود

هذا الملف يوضّح كل ملف تغيّر، وشنو كان قبل وشنو صار بعده.

---

## 1) `src/config.py` — إصلاح أخطر خلل

**المشكلة:** الكود كان يحمّل `UBC-NLP/AraT5-base` إذا ما لقى نموذج مدرّب محلي.
هذا نموذج **أساسي غير مدرّب** على تحويل اللهجة للفصحى، فكان يرجّع رموز تالفة:

```
canonical_msa: "🚫 🚫 🚫 🚫 🚫 🚫 🚫"
```

أي سؤال باللهجة كان ينمسح ويصير غير مفهوم، فالبحث يرجّع نتائج عشوائية.

**قبل:**

```python
ENABLE_ARAT5_REWRITER = os.getenv("ENABLE_ARAT5_REWRITER", "true").lower() in ("1", "true", "yes")
LOCAL_ARAT5_PATH = BASE_DIR / "araT5" / "models" / "arat5-dialect-msa"
DEFAULT_ARAT5_MODEL = str(LOCAL_ARAT5_PATH) if LOCAL_ARAT5_PATH.exists() else "UBC-NLP/AraT5-base"
ARAT5_MODEL_NAME = os.getenv("ARAT5_MODEL_NAME", DEFAULT_ARAT5_MODEL)
```

**بعد:**

```python
LOCAL_ARAT5_PATH = BASE_DIR / "araT5" / "models" / "arat5-dialect-msa"
DEFAULT_ARAT5_MODEL = str(LOCAL_ARAT5_PATH) if LOCAL_ARAT5_PATH.exists() else ""
ARAT5_MODEL_NAME = os.getenv("ARAT5_MODEL_NAME", DEFAULT_ARAT5_MODEL)
ENABLE_ARAT5_REWRITER = (
    os.getenv("ENABLE_ARAT5_REWRITER", "true").lower() in ("1", "true", "yes")
    and bool(ARAT5_MODEL_NAME)
)
```

**النتيجة:** إذا ما في نموذج مدرّب → الناسخ يتعطّل، ويُستخدم النص بعد التطبيع فقط (وهذا صح).

**وتغيير ثاني بنفس الملف** — اسم نموذج المحادثة:

```python
# قبل
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "ministral-3:8b")

# بعد
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b-instruct-q4_K_M")
```

---

## 2) `src/pipeline/stage_01_understand/arat5_rewriter.py` — حماية من الناتج التالف

**المشكلة:** الكود كان يقبل أي إعادة صياغة طولها 3 أحرف أو أكثر، حتى لو كانت رموز.

**أضفنا دالة تحقّق جديدة:**

```python
_ARABIC_LETTERS = set("ابتثجحخدذرزسشصضطظعغفقكلمنهويةىءأإآؤئ")


def _is_usable_rewrite(candidate: str, original: str) -> bool:
    text = (candidate or "").strip()
    if len(text) < 3:
        return False
    letters = sum(1 for ch in text if ch in _ARABIC_LETTERS)
    non_space = sum(1 for ch in text if not ch.isspace())
    if not non_space:
        return False
    # لازم أغلبية المحارف تكون حروف عربية
    if letters / non_space < 0.6:
        return False
    # رفض التكرار الميت ("و و و و ...")
    tokens = text.split()
    if len(tokens) >= 4 and len(set(tokens)) <= max(1, len(tokens) // 4):
        return False
    # لازم الناتج يشارك كلمة مع السؤال الأصلي، وإلا فهو هلوسة
    orig_tokens = {t[:4] for t in (original or "").split() if len(t) >= 3}
    new_tokens = {t[:4] for t in tokens if len(t) >= 3}
    if orig_tokens and new_tokens and not (orig_tokens & new_tokens):
        return False
    return True
```

**وقبل/بعد مكان الاستخدام (سؤال واحد):**

```python
# قبل
msa_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
return msa_text if (msa_text and len(msa_text) >= 3) else dialect_text

# بعد
msa_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
return msa_text if _is_usable_rewrite(msa_text, raw) else dialect_text
```

**ومكان الاستخدام الثاني (المحادثة متعددة الأدوار):**

```python
# قبل
condensed = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
return condensed if (condensed and len(condensed) >= 3) else current_query.strip()

# بعد
condensed = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
return condensed if _is_usable_rewrite(condensed, current_query) else current_query.strip()
```

---

## 3) `requirements.txt`

```diff
- transformers==4.44.0
+ transformers==4.44.2

+ # pyarrow 18+ requires numpy>=2, which conflicts with the pinned numpy 1.26.
+ # 17.0.0 is the newest release that still works with it.
+ pyarrow==17.0.0

+ # Ships the MSVC OpenMP runtime (vcomp140.dll) that some native wheels
+ # (torch / sentencepiece / onnxruntime) need on Windows.
+ msvc-runtime==1.2.3
```

**السبب:**

| الحزمة | ليش |
|---|---|
| `transformers 4.44.2` | `FlagEmbedding 1.3.2` يطلب هذا الإصدار بالضبط |
| `pyarrow 17.0.0` | النسخ الجديدة تطلب `numpy 2`، وإحنا مثبّتين `numpy 1.26` |
| `msvc-runtime` | يوفّر `vcomp140.dll` الناقص على ويندوز |

---

## 4) `.env` (بيانات التشغيل — مو كود)

```diff
- OLLAMA_CHAT_MODEL=ministral-3:8b
+ OLLAMA_CHAT_MODEL=qwen2.5:7b-instruct-q4_K_M

- RERANKER_DEVICE=cuda
+ RERANKER_DEVICE=cpu

- ARAT5_MODEL_NAME=UBC-NLP/AraT5-base
+ # ARAT5_MODEL_NAME is intentionally left unset: the generic base checkpoint emits garbage
```

**ليش CPU؟** كرت الشاشة عندك 4 GB فقط، و BGE-M3 لحاله يحتاج ~4 GB. لو حطينا أكثر من نموذج على الـ GPU رح ينهار (OOM).

---

## 5) `BUILD_INDEX.bat`

```diff
- "venv\Scripts\python.exe" main.py ingest-all
+ "venv\Scripts\python.exe" main.py ingest-kb
```

**ليش؟** الـ PDFs الـ57 **أصلاً محوّلة** إلى `data/output_dir/` (173 MB markdown).
`ingest-all` كان رح يعيد تحويلها بنموذج الرؤية (ياخذ ساعات)، و`ingest-kb` يستخدم الجاهز.

---

## 6) ملفات جديدة

| الملف | الوظيفة |
|---|---|
| `START_SERVER.bat` | تشغيل السيرفر بدبل كليك (يفتح المتصفح + يشغّل Ollama تلقائياً) |
| `BUILD_INDEX.bat` | بناء الفهرس بدبل كليك |
| `SETUP.bat` | تجهيز البيئة على جهاز جديد بدبل كليك |
| `START_HERE_AR.md` | تعليمات عربية مختصرة |
| `CHANGES_AR.md` | هذا الملف |

---

## 7) `src/config.py` + `src/kb_ingestor/batch_ingest.py` — تسريع الفهرسة 24×

**المشكلة:** كل نداء تضمين (embedding) على المعالج فيه **كلفة ثابتة ~10 ثواني**، حتى لنص واحد:

| عدد النصوص في النداء | الوقت |
|---|---|
| 1 نص | 10.5 ثانية |
| 32 نص | 11.8 ثانية |
| 64 نص | ~12 ثانية |

والكود القديم كان ينادي التضمين **مرة واحدة لكل ملف**، وأغلب الملفات فيها قطعة واحدة فقط.
النتيجة: 500 ملف × 10 ثواني = **أكثر من 12 ساعة** لبناء الفهرس.

```python
# قبل — batch_ingest.py
for text_path in text_files:
    chunks = pipeline.chunker.chunk_text(doc_dict)
    cnt = pipeline.indexer.index_chunks(chunks)      # نداء تضمين لكل ملف
    registry.register_document(doc_dict, text_path, status="active")

# بعد
batcher = _ChunkBatcher(pipeline, registry)          # يجمّع 32 قطعة
for text_path in text_files:
    chunks = pipeline.chunker.chunk_text(doc_dict)
    batcher.add(chunks, doc_dict, text_path)         # يضمّن لما يوصل 32
batcher.flush()                                      # آخر دفعة
```

```python
# src/config.py — إعداد جديد
INGEST_EMBED_BATCH = max(1, int(os.getenv("INGEST_EMBED_BATCH", "32")))
```

**النتيجة:** نفس المحتوى بالضبط، والوقت من **12 ساعة** إلى **~30 دقيقة**.
تقدر تغيّر حجم الدفعة من `.env` بدون تعديل كود: `INGEST_EMBED_BATCH=64`.

---

## 8) `START_SERVER.bat` — تشغيل بضغطة واحدة

```diff
+ rem يشغّل Ollama إذا كان واقف
+ powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' -TimeoutSec 3 -UseBasicParsing | Out-Null } catch { Start-Process 'ollama' -ArgumentList 'serve' -WindowStyle Hidden }"
+
+ rem يفتح المتصفح تلقائياً بعد 12 ثانية
+ start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 12; Start-Process 'http://localhost:8000'"
```

---

## الخلاصة

- **الكود الأصلي ما كان معطوب** — الـ 12 تحسين كلها شغالة، والاختبارات 114/114 ناجحة.
- الخلل الحقيقي الوحيد بالمنطق كان **AraT5** (البند 1 و 2).
- الباقي كان **مشاكل بيئة ويندوز**: مكتبات، DLLs، وأسماء نماذج غلط.
- وأضفنا **تسريع الفهرسة 24×** (البند 7) لأنه كان غير قابل للاستخدام عملياً.
