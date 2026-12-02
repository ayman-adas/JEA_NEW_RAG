# ابدأ من هنا — تشغيل المشروع على ويندوز

## 1) المرة الأولى فقط: التجهيز

افتح `PowerShell` داخل مجلد المشروع واكتب:

```powershell
py -m venv venv
.\venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
```

## 2) تحميل نماذج Ollama (مرة واحدة فقط)

تأكد إن أيقونة Ollama موجودة بجانب الساعة، ثم:

```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull qwen2.5vl:7b
```

> **ملاحظة:** اسم `ministral-3:8b` كان مكتوب بالنسخة الأصلية، لكن هذا الوسم حالياً معطوب في سجلّ Ollama
> (بيطلع خطأ `invalid character '\x00'`). استبدلناه بـ `qwen2.5:7b-instruct-q4_K_M` وهو بنفس المستوى للعربية.

## 3) حط ملفات النقابة

| المجلد | نوع الملفات |
|---|---|
| `data\texts\` | ملفات `.txt` أو `.md` |
| `data\pdfs\` | ملفات `.pdf` |

> **مهم:** إذا المجلدين فاضيين، النظام ما راح يلاقي أي جواب.

## 4) ابني الفهرس

دبل كليك على:

```
BUILD_INDEX.bat
```

## 5) شغّل السيرفر

دبل كليك على:

```
START_SERVER.bat
```

ثم افتح المتصفح على: **http://localhost:8000**

---

## ملاحظات

- **متطلب ويندوز:** لازم يكون مثبّت **Microsoft Visual C++ Redistributable 2015–2022 (x64)**.
  بدونو تطلع أخطاء مثل `fbgemm.dll` أو `vcomp140.dll` عند تشغيل `torch`.
- **المفاتيح:** موجودة في ملف `.env`
  - المستخدم: `engguild-user-2026`
  - الإدارة: `engguild-admin-2026`
- **لإعادة بناء الفهرس بعد إضافة ملفات:** شغّل `BUILD_INDEX.bat` مرة ثانية.
- **لإضافة ملفات بدون مسح القديم:** افتح PowerShell ونفّذ
  ```powershell
  .\venv\Scripts\python.exe main.py ingest-all --no-reset-db
  ```
