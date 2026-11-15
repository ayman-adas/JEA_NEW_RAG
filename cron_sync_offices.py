#!/usr/bin/env python3
"""
كود المزامنة والتحديث الآلي لقاعدة المعرفة عبر Cron Job
======================================================
يقوم هذا السكربت بالمهام التالية:
1. جلب أحدث بيانات المكاتب الهندسية (والشبكة الطبية) من واجهات نقابة المهندسين (JEA API).
2. فحص ما إذا كان هناك أي تعديل أو تحديث في البيانات (باستخدام SHA-256 Hash).
3. في حال وجود تغيير فقط:
   - تحديث ملف الـ Markdown الخاص بالمكاتب في مجلد: data/texts/دليل_المكاتب_الهندسية_المعتمدة.md
   - إعادة الفهرسة الآلية للوثيقة في قاعدة ChromaDB وفهرس BM25.
   - إبطال الكاش الدلالي (Semantic Cache) لضمان أن المساعد الذكي يقرأ البيانات الجديدة فوراً.
4. في حال عدم وجود أي تغيير:
   - يطبع إشعاراً ويخرج بأمان (Exit 0) في غضون ثانية واحدة لتوفير موارد السيرفر والـ CPU.

طريقة الإضافة في Linux Crontab (كل 24 ساعة):
--------------------------------------------
افتح التيرمينال واكتب:
    crontab -e

أضف السطر التالي في نهاية الملف (ليعمل كل يوم الساعة 2:00 فجراً):
    0 2 * * * cd /var/www/html/jea_backend/rag && /var/www/html/jea_backend/rag/.venv/bin/python cron_sync_offices.py >> /var/log/jea_cron_sync.log 2>&1
"""

import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

# إعداد مسار المشروع الرئيسي وتحميل متغيرات البيئة من .env
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
sys.path.insert(0, str(BASE_DIR))

# إعداد التسجيل (Logging)
LOG_FILE = BASE_DIR / "data" / "logs" / "cron_sync.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOG_FILE), encoding="utf-8"),
    ],
)
logger = logging.getLogger("cron_sync_offices")

# استيراد إعدادات المشروع
from src.config import (
    JEA_API_BASE_URL,
    JEA_API_TOKEN,
    JEA_CLIENT_SECURITY,
    JEA_GENERAL_PHONE,
    JEA_OFFICES_EXT,
    JEA_PORTAL_URL,
    STORAGE_DIR,
    TEXTS_DIR,
)

# مسار التخزين المؤقت وحفظ الـ Hashes
SYNC_CACHE_DIR = STORAGE_DIR / "external_sync"
SYNC_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_engineering_offices_api() -> list:
    """استدعاء API المكاتب الهندسية المعتمدة من خادم النقابة"""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    url = f"{JEA_API_BASE_URL}/api/OfficesDirectory/GetOfficesData"
    headers = {
        "Authorization": f"Bearer {JEA_API_TOKEN}",
        "client_security": JEA_CLIENT_SECURITY,
        "Content-Type": "application/json",
    }
    params = {"p_eng_key": 0}

    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[502, 503, 504])
    session.mount("http://", HTTPAdapter(max_retries=retries))
    session.mount("https://", HTTPAdapter(max_retries=retries))

    logger.info("جاري الاتصال بـ API المكاتب الهندسية: %s", url)
    resp = session.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()

    data = resp.json()
    items = []
    if isinstance(data, dict) and "Table" in data and isinstance(data["Table"], list):
        items = data["Table"]
    elif isinstance(data, list):
        items = data

    normalized = []
    for o in items:
        normalized.append({
            "bur_ser": o.get("BUR_SER"),
            "name": str(o.get("A_BUR_NAME") or "").strip(),
            "classification": str(o.get("BCLASS") or "").strip(),
            "category": o.get("BCAT"),
            "governorate": str(o.get("PROV") or "").strip(),
            "address": str(o.get("ADDRESS") or "").strip(),
            "tel_no": str(o.get("TEL_NO") or "").strip(),
            "mob_no": str(o.get("MOB_NO") or "").strip(),
            "email": str(o.get("EMAIL") or "").strip(),
            "specializations": str(o.get("SPECIALES") or "").replace("\r", "").strip(),
        })

    logger.info("تم جلب %d مكتب وشركة هندسية معتمدة بنجاح.", len(normalized))
    return normalized


def generate_offices_markdown(offices: list) -> str:
    """توليد ملف Markdown منسق لقاعدة المعرفة والـ RAG"""
    total = len(offices)
    gov_counts = {}
    class_counts = {}

    for o in offices:
        gov = o.get("governorate") or "غير محدد"
        cls_name = o.get("classification") or "أخرى"
        gov_counts[gov] = gov_counts.get(gov, 0) + 1
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

    lines = [
        "<!-- ===== Page 1 ===== -->",
        "",
        "# دليل المكاتب والشركات الهندسية المعتمدة — نقابة المهندسين الأردنيين",
        "",
        "يحتوي هذا الدليل المعتمد على بيانات المكاتب والشركات الهندسية المصنفة والمرخصة لدى نقابة المهندسين الأردنيين.",
        f"- **إجمالي المكاتب والشركات الهندسية المعتمدة:** {total} مكتباً وشركة.",
        f"- **تاريخ آخر تحديث آلي:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "### توزيع المكاتب حسب المحافظات:",
        "| المحافظة | عدد المكاتب المعتمدة |",
        "| :--- | :--- |",
    ]
    for gov, cnt in sorted(gov_counts.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"| {gov} | {cnt} |")

    lines.extend([
        "",
        "### توزيع المكاتب حسب التصنيف النقابي:",
        "| التصنيف النقابي | عدد المكاتب |",
        "| :--- | :--- |",
    ])
    for cls_name, cnt in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"| {cls_name} | {cnt} |")

    lines.extend([
        "",
        "<!-- ===== Page 2 ===== -->",
        "",
        "## آلية البحث والاستعلام عن المكاتب والشركات الهندسية",
        "",
        "يمكن للمستفيدين وأصحاب المشاريع والمهندسين الاستعلام عن المكاتب المعتمدة عبر الخيارات التالية:",
        "1. **اسم المكتب أو الشركة الهندسية:** البحث المباشر باسم المكتب للتحقق من ترخيصه وعنوانه ورقم هاتفه.",
        "2. **المحافظة والمنطقة الجغرافية:** استعراض المكاتب العاملة في كل محافظة (عمان، إربد، الزرقاء، العقبة، البلقاء...).",
        "3. **التخصصات الهندسية المعتمدة:** مكاتب مصنفة في الهندسة الإنشائية، العمارة، الكهروميكانيك، المساحة، إدارة المشاريع، والمياه والصرف الصحي.",
        "4. **تصنيف ومرتبة المكتب:** (مكتب/شركة استشارية، مكتب هندسي، مهندس رأي).",
        "",
        "### عينة من كبرى المكاتب والشركات الاستشارية المعتمدة:",
        "| رقم المكتب | اسم المكتب / الشركة | التصنيف | المحافظة | الهاتف | التخصصات الرئيسية |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for o in offices[:40]:
        clean_specs = (o.get("specializations") or "").replace("\n", "، ").strip()
        if len(clean_specs) > 60:
            clean_specs = clean_specs[:57] + "..."
        lines.append(
            f"| {o.get('bur_ser')} | {o.get('name')} | {o.get('classification')} | "
            f"{o.get('governorate')} | {o.get('tel_no') or o.get('mob_no') or '—'} | {clean_specs or 'عام'} |"
        )

    lines.extend([
        "",
        "<!-- ===== Page 3 ===== -->",
        "",
        "## قنوات الاستعلام والتواصل المباشر مع دائرة المكاتب الهندسية",
        "",
        f"- **هاتف النقابة الموحد (قسم المكاتب الهندسية):** {JEA_GENERAL_PHONE} (فرعي: {JEA_OFFICES_EXT})",
        f"- **رابط بوابة جيت للخدمات الإلكترونية:** `{JEA_PORTAL_URL}`",
        "- **البحث المباشر عبر المساعد الذكي:** يمكن للمستخدم كتابة اسم أي مكتب أو المحافظة للحصول فوراً على بيانات التواصل وتصنيف المكتب.",
    ])

    return "\n".join(lines) + "\n"


def reindex_document(file_path: Path):
    """إعادة فهرسة الوثيقة في ChromaDB و BM25 وتحديث سجل الوثائق"""
    logger.info("جاري إعادة فهرسة الوثيقة: %s في قاعدة الـ RAG...", file_path.name)
    from src.cache_db.document_registry import DocumentRegistry
    from src.cache_db.semantic_cache import get_cache
    from src.kb_ingestor.ingestion import IngestionPipeline

    pipeline = IngestionPipeline()
    registry = DocumentRegistry()

    # 1. معالجة وتوليد الشنك والتضمينات للوثيقة
    res = pipeline.process_file(file_path)

    # 2. تسجيل الوثيقة في سجل الـ Registry
    registry.register_document(res["document"], file_path, status="active")

    # 3. إبطال الكاش الدلالي القديم
    get_cache().clear()

    logger.info(
        "✔ تم بنجاح تحديث قاعدة المعرفة: %d شنك جديد تم توليده وتخزينه.",
        res.get("indexed_count", 0),
    )


def sync_offices():
    """الدالة الرئيسية لمزامنة المكاتب الهندسية مع الكشف الذكي عن التغيير"""
    try:
        # 1. جلب البيانات من الـ API
        offices = fetch_engineering_offices_api()
        if not offices:
            logger.warning("لم يتم استلام أي بيانات من الـ API. تم إنهاء المزامنة بدون تعديل.")
            return

        # 2. فحص التغيير عبر Hash
        json_payload = json.dumps(offices, sort_keys=True, ensure_ascii=False)
        new_hash = hashlib.sha256(json_payload.encode("utf-8")).hexdigest()

        hash_file = SYNC_CACHE_DIR / "offices_hash.txt"
        old_hash = hash_file.read_text(encoding="utf-8").strip() if hash_file.exists() else ""

        # حفظ نسخة الـ JSON دائماً للبحث السريع في الذاكرة
        json_cache_path = SYNC_CACHE_DIR / "engineering_offices.json"
        from src.services.jea_sync_service import JeaDataSyncService
        JeaDataSyncService._write_text_file(json_cache_path, json_payload)

        # 3. المقارنة
        if new_hash == old_hash:
            logger.info("✔ لا توجد أي تغييرات في بيانات المكاتب الهندسية (الـ Hash متطابق). تم تخطي إعادة الفهرسة.")
            return

        logger.info("تم رصد تحديث في بيانات المكاتب الهندسية! جاري تحديث قاعدة المعرفة...")

        # 4. توليد ملف الـ Markdown وحفظه
        md_text = generate_offices_markdown(offices)
        target_md = TEXTS_DIR / "دليل_المكاتب_الهندسية_المعتمدة.md"
        from src.services.jea_sync_service import JeaDataSyncService
        JeaDataSyncService._write_text_file(target_md, md_text)

        # 5. حفظ الـ Hash الجديد
        JeaDataSyncService._write_text_file(hash_file, new_hash)

        # 6. تشغيل الفهرسة للوثيقة الجديدة فوراً
        reindex_document(target_md)

        logger.info("🎉 اكتملت عملية المزامنة والتحديث بنجاح تام.")

    except Exception as exc:
        logger.error("❌ فشلت عملية المزامنة: %s", exc, exc_info=True)
        sys.exit(1)


def sync_medical():
    """مزامنة دليل الشبكة الطبية المعتمدة"""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    try:
        url = f"{JEA_API_BASE_URL}/api/MobService_Health/GetHealthJea"
        headers = {
            "Authorization": f"Bearer {JEA_API_TOKEN}",
            "client_security": JEA_CLIENT_SECURITY,
            "Content-Type": "application/json",
        }
        session = requests.Session()
        session.mount("http://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1)))
        logger.info("جاري الاتصال بـ API الشبكة الطبية: %s", url)
        resp = session.get(url, headers=headers, timeout=30)
        resp.raise_for_status()

        data = resp.json()
        items = data.get("Table", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        if not items:
            logger.warning("لم يتم استلام أي بيانات للشبكة الطبية.")
            return

        normalized = []
        for e in items:
            normalized.append({
                "hospital_no": e.get("HOSPITAL_NO"),
                "type_name": str(e.get("HOSPITAL_TYPE_NAME") or "").strip(),
                "name": str(e.get("HOSPITAL_NAME") or "").strip(),
                "specialty": str(e.get("SPECIALTY_NAME") or "").strip(),
                "sub_specialty": str(e.get("SUB_SPECIALTY_NAME") or "").strip(),
                "governorate": str(e.get("GOVERNORATE_NAME") or "").strip(),
                "area": str(e.get("AREA_NAME") or "").strip(),
                "address": str(e.get("ADDRESS") or "").strip(),
                "phone": str(e.get("CLINIC_PHONE") or e.get("PHONE_CLINIC") or "").strip(),
            })

        logger.info("تم جلب %d جهة طبية معتمدة بنجاح.", len(normalized))

        # فحص الـ Hash
        json_payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
        new_hash = hashlib.sha256(json_payload.encode("utf-8")).hexdigest()
        hash_file = SYNC_CACHE_DIR / "medical_hash.txt"
        old_hash = hash_file.read_text(encoding="utf-8").strip() if hash_file.exists() else ""

        from src.services.jea_sync_service import JeaDataSyncService
        JeaDataSyncService._write_text_file(SYNC_CACHE_DIR / "medical_network.json", json_payload)

        if new_hash == old_hash:
            logger.info("✔ لا توجد أي تغييرات في بيانات الشبكة الطبية. تم تخطي إعادة الفهرسة.")
            return

        logger.info("تم رصد تحديث في بيانات الشبكة الطبية! جاري تحديث المستند...")
        from src.services.jea_sync_service import JeaDataSyncService
        md_text = JeaDataSyncService.generate_medical_markdown(normalized)
        target_md = TEXTS_DIR / "دليل_الجهات_الطبية_المعتمدة.md"
        JeaDataSyncService._write_text_file(target_md, md_text)
        JeaDataSyncService._write_text_file(hash_file, new_hash)
        reindex_document(target_md)
        logger.info("🎉 اكتمل تحديث وفهرسة دليل الشبكة الطبية بنجاح.")

    except Exception as exc:
        logger.error("❌ فشلت مزامنة الشبكة الطبية: %s", exc)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="JEA Data Sync Cron Runner")
    parser.add_argument("--all", action="store_true", help="Sync all datasets (offices + medical network)")
    parser.add_argument("--medical", action="store_true", help="Sync medical network only")
    args = parser.parse_args()

    if args.medical:
        sync_medical()
    elif args.all:
        sync_offices()
        sync_medical()
    else:
        sync_offices()


if __name__ == "__main__":
    main()
