# Qwen2.5-7B-Instruct Local Deployment & Hardware Sizing Report (JEA_NEW_RAG)

تقرير هندسي شامل لحساب مواصفات العتاد والضبط الإنتاجي لتشغيل **Qwen2.5-7B-Instruct** محلياً مع نظام **JEA_NEW_RAG** لأحجام التزامن: **1، 10، 50، 100، 250، 500، و750 مستخدم** دون أخطاء (`OOM` أو `Timeout` أو اقتطاع السياق).

---

## 1. المواصفات المعمارية وحسابات الذاكرة (Calculations)

### أ. معمارية `Qwen/Qwen2.5-7B-Instruct`
بحسب ملف `config.json` الرسمي على HuggingFace:
- **عدد المعاملات:** ~7.61B
- **الطبقات (`num_hidden_layers`):** `28`
- **رؤوس الاستعلام (`num_attention_heads`):** `28`
- **رؤوس المفتاح/القيمة (`num_key_value_heads` — GQA):** `4`
- **حجم الطبقة المخفية (`hidden_size`):** `3584` (أي `head_dim = 3584 / 28 = 128`)

### ب. حجم أوزان النموذج في الـ VRAM
| الدقة (Precision / Quantization) | حجم الأوزان التقريبي | التوصية للإنتاج |
|---|---:|---|
| **BF16 / FP16** | ~15.2 GB | **موصى به** لأعلى دقة في العربية واستخراج JSON |
| **INT8 (W8A8)** | ~8.5 – 9.5 GB | بديل جيد عند محدودية الـ VRAM |
| **INT4 / AWQ / Q4_K_M** | ~5.0 – 5.5 GB | مناسب للتجربة أو 1–10 مستخدمين (أبطأ عند التزامن العالي بسبب فك التكميم اللحظي) |

### ج. معادلة استهلاك KV Cache لكل توكن (BF16)
$$\text{KV per token} = 2\text{ (K+V)} \times 28\text{ layers} \times 4\text{ kv\_heads} \times 128\text{ dim} \times 2\text{ bytes} = 57,344\text{ bytes} = \mathbf{56\text{ KB/token}}$$

- عند سياق **8,192 توكن** لكل طلب نشط: `8,192 × 56 KB = 448 MB`
- عند سياق **16,384 توكن** لكل طلب نشط: `16,384 × 56 KB = 896 MB`
- **أثر `--enable-prefix-caching` في vLLM:** الـ System Prompt المشترك (~2,800 توكن في `understanding.py` و`composer.py`) يُحسب ويُخزّن **مرة واحدة فقط** لجميع المستخدمين، ما يخفض الاستهلاك الفعلي لكل طلب متزامن إلى **~300–450 MB** (بدل 896 MB).

### د. بصمة الطلب الواحد في `JEA_NEW_RAG` (من `src/config.py`)
- كل رسالة مستخدم تنفذ **2 إلى 3 استدعاءات LLM**:
  1. `understand()`: ~2,000 توكن إدخال + ~200 توكن إخراج.
  2. `compose()`: `MAX_CONTEXT_CHARS = 16000` (نحو 5,000–7,000 توكن عربي) + System Prompt (~2,800 توكن) + History (`1200` حرف ≈ 400 توكن) + إخراج (~500 توكن) = **~9,000–11,000 توكن**.
  3. `repair()` / `review()` (عند الحاجة فقط): ~5,000 توكن إدخال + ~400 إخراج.
- **شرط أساسي لمنع أخطاء السياق:** لا تستخدم `--max-model-len 4096` مع الإعداد الحالي؛ يجب ضبط `--max-model-len 16384` (أو خفض `MAX_CONTEXT_CHARS` إلى `10000` وضبط `--max-model-len 8192`).
- **النماذج المساعدة في RAG:**
  - `BAAI/bge-m3` (ONNX INT8): ~1 GB RAM.
  - `BAAI/bge-reranker-v2-m3`: ~2.2 GB RAM (أو ~1.1 GB عند نقله إلى GPU/INT8).

---

## 2. التمييز بين «المستخدمين النشطين» و«الطلبات المتزامنة»
- في دردشة الواتساب والويب، **500 مستخدم نشط** يرسلون رسالة كل 15–30 ثانية يولّدون عادةً **25 إلى 60 طلباً متزامناً في نفس الثانية** (Peak Concurrency).
- الجدول التالي محسوب على **الطلبات المتزامنة الفعلية في نفس اللحظة (Concurrent Requests)** لضمان عدم حدوث أي `OOM` أو `Timeout`.

---

## 3. جدول المواصفات الكامل (1، 10، 50، 100، 250، 500، 750 متزامن)

| التزامن (Concurrent) | ما يعادله من مستخدمي واتساب | KV Cache (مع Prefix Caching) | إجمالي VRAM المطلوب (BF16) | كروت الشاشة الموصى بها (GPU) | المعالج والرام (CPU & RAM) | التخزين والشبكة | المعمارية |
|---:|---:|---:|---:|---|---|---|---|
| **1** | 1 – 5 | ~0.5 GB | ~17 GB *(أو ~8 GB بـ Q4)* | 1× `RTX 3090/4090 (24GB)` *(أو RTX 3060 12GB لـ Q4)* | 8 vCPU / 32 GB RAM | 60 GB NVMe | نسخة vLLM واحدة |
| **10** | 50 – 100 | ~4.5 GB | ~21 – 22 GB | 1× `RTX 4090 (24GB)` أو `L4 (24GB)` أو `A10G (24GB)` | 12–16 vCPU / 48–64 GB RAM | 100 GB NVMe / 1 Gbps | نسخة vLLM واحدة |
| **50** | 400 – 500 | ~22 GB | ~40 – 44 GB | 1× `L40S (48GB)` أو `A100 (40/80GB)` أو 2× `RTX 4090` | 16–24 vCPU / 64 GB RAM | 150 GB NVMe / 1–2.5 Gbps | نسخة vLLM + Reranker على GPU |
| **100** | ~1,000 | ~45 GB | ~62 – 70 GB | 1× `A100/H100 (80GB)` أو 2× `L40S (48GB)` | 32 vCPU / 128 GB RAM | 200 GB NVMe / 10 Gbps | 2× vLLM (Data Parallel) |
| **250** | ~2,500 | ~112 GB | ~140 – 160 GB | 2× `H200 (141GB)` أو 1× `B200 (192GB)` أو 2–3× `H100/A100 (80GB)` | 48–64 vCPU / 192–256 GB RAM | 300 GB NVMe / 10 Gbps | Data Parallel خلف Load Balancer |
| **500** | ~5,000 | ~225 GB | ~280 – 320 GB | 2–3× `H200 (141GB)` أو 2× `B200 (192GB)` أو 4× `H100/A100 (80GB)` | 64–96 vCPU / 256–512 GB RAM | 500 GB NVMe / 10+ Gbps | Data Parallel (نسخة لكل GPU) + NGINX |
| **750** | ~7,500 | ~337 GB | ~420 – 480 GB | 3–4× `H200 (141GB)` أو 3× `B200 (192GB)` أو 6× `H100/A100 (80GB)` | 96–128 vCPU / 512 GB RAM | 750 GB–1 TB NVMe / 10–25 Gbps | Data Parallel + Load Balancer |
| **1000** | ~10,000 | ~450 GB | ~580 – 640 GB | 5× `H200 (141GB)` أو 4× `B200 (192GB)` أو 8× `H100/A100 (80GB)` | 128 vCPU / 768 GB RAM | 1 TB NVMe / 25 Gbps | Data Parallel + Load Balancer |

---

## 4. إعداد vLLM الموصى به للإنتاج (Zero-Error Config)

استخدم **vLLM** بدل Ollama لأي حمل فوق 10 مستخدمين، لأنه يدعم **PagedAttention** و**Continuous Batching** و**Prefix Caching**:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --max-num-seqs 128 \
  --max-num-batched-tokens 16384 \
  --port 8000
```

> **ملاحظة لكروت 24 GB VRAM (مثل 10 متزامنين):** إذا احتجت مساحة KV Cache أكبر، أضف `--kv-cache-dtype fp8` أو خفّض `MAX_CONTEXT_CHARS` في `.env` إلى `10000` مع `--max-model-len 8192`.

---

## 5. نقاط الاختناق في `JEA_NEW_RAG` التي يجب معالجتها عند 50+ مستخدم

1. **التوزيع المتعدد (Data Parallel vs Tensor Parallel):**
   - نموذج 7B يكفي كرتاً واحداً (~15.2 GB). عند استخدام أكثر من GPU (100–500 مستخدم)، شغّل **نسخة vLLM مستقلة على كل كرت** خلف Load Balancer (`Data Parallel`) بدلاً من ربطها `Tensor Parallel`؛ هذا يضاعف الإنتاجية (tokens/sec) خطياً بدون خسارة اتصال بين الكروت.
2. **تفعيل ONNX GPU (`CUDAExecutionProvider`) لـ `bge-reranker-v2-m3` و`bge-m3`:**
   - تم تفعيل `CUDAExecutionProvider` تلقائياً في `src/core/devices.py` و`reranker.py` و`ingestion.py`.
   - عند 25+ متزامن، تأكد من تثبيت `onnxruntime-gpu>=1.18.0` على السيرفر لتشغيلهما على GPU (~1.5–2 GB VRAM) وتفادي اختناق `INFERENCE_LOCK` على CPU.
3. **قواعد بيانات SQLite مع تعدد العمال (Multi-Worker FastAPI):**
   - عند تشغيل أكثر من worker لـ FastAPI، فعّل `WAL` mode في SQLite (`session_manager.py`, `ticket_registry.py`) أو انقل الجلسات إلى Redis وتعتمد التذاكر على `JEA_Backend`.
4. **ضبط المراجعة والمهل (`env`):**
   - اضبط `ENABLE_ANSWER_REVIEW=false` تحت الضغط العالي لتقليل استدعاءات LLM بنسبة ~33%.
   - اضبط `LLM_TIMEOUT_SEC=90` وراقب زمن الاستجابة عبر `logs/chat_requests.log`.
