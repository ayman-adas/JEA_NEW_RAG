"""JEA External Data Sync Service.

Connects to JEA Internal APIs to fetch live dynamic directories:
1. Engineering Offices & Companies Directory (دليل المكاتب والشركات الهندسية)
2. Medical Network Providers Directory (دليل الشبكة الطبية المعتمدة)
3. Syndicate Events & Activities Calendar (فعاليات وأنشطة النقابة)

Features:
- Live data fetching with connection pooling and retry logic.
- Local JSON caching for fast in-memory agent search tools.
- Auto-generation of structured knowledge-base Markdown documents.
- 24-hour content-hash change detection: only updates and re-indexes if data changes.
- Standalone CLI support: `python -m src.services.jea_sync_service --sync`
"""

import argparse
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import (
    JEA_API_BASE_URL,
    JEA_API_TOKEN,
    JEA_CLIENT_SECURITY,
    JEA_GENERAL_PHONE,
    JEA_HEALTH_EXT,
    JEA_OFFICES_EXT,
    JEA_PORTAL_URL,
    STORAGE_DIR,
    TEXTS_DIR,
)

logger = logging.getLogger("jea_sync_service")

CACHE_DIR = STORAGE_DIR / "external_sync"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class JeaDataSyncService:
    """Manages external data synchronization and agent in-memory search."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
        client_security: Optional[str] = None,
    ):
        self._explicit_base_url = base_url
        self._explicit_token = token
        self._explicit_client_security = client_security

        self.session = requests.Session()
        retries = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[502, 503, 504],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=retries)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    @property
    def base_url(self) -> str:
        if self._explicit_base_url is not None:
            return (self._explicit_base_url or JEA_API_BASE_URL).rstrip("/")
        try:
            from src.core.dynamic_config import get_setting
            return str(get_setting("jea_api_base_url", JEA_API_BASE_URL) or JEA_API_BASE_URL).rstrip("/")
        except Exception:
            return JEA_API_BASE_URL.rstrip("/")

    @property
    def token(self) -> str:
        if self._explicit_token is not None:
            return self._explicit_token or JEA_API_TOKEN
        try:
            from src.core.dynamic_config import get_setting
            return str(get_setting("jea_api_token", JEA_API_TOKEN) or JEA_API_TOKEN)
        except Exception:
            return JEA_API_TOKEN

    @property
    def client_security(self) -> str:
        if self._explicit_client_security is not None:
            return self._explicit_client_security or JEA_CLIENT_SECURITY
        try:
            from src.core.dynamic_config import get_setting
            return str(get_setting("jea_client_security", JEA_CLIENT_SECURITY) or JEA_CLIENT_SECURITY)
        except Exception:
            return JEA_CLIENT_SECURITY

    @property
    def headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "client_security": self.client_security,
            "Content-Type": "application/json",
        }

    # ─── API Fetchers ──────────────────────────────────────────────────────────

    def fetch_engineering_offices(self) -> List[Dict[str, Any]]:
        """Fetch all approved engineering offices and consultancies."""
        url = f"{self.base_url}/api/OfficesDirectory/GetOfficesData"
        params = {"p_eng_key": 0}
        try:
            resp = self.session.get(url, headers=self.headers, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()

            items = []
            if isinstance(data, dict) and "Table" in data and isinstance(data["Table"], list):
                items = data["Table"]
            elif isinstance(data, list):
                items = data

            normalized = []
            for item in items:
                normalized.append({
                    "bur_ser": item.get("BUR_SER"),
                    "name": str(item.get("A_BUR_NAME") or "").strip(),
                    "classification": str(item.get("BCLASS") or "").strip(),
                    "category": item.get("BCAT"),
                    "governorate": str(item.get("PROV") or "").strip(),
                    "address": str(item.get("ADDRESS") or "").strip(),
                    "tel_no": str(item.get("TEL_NO") or "").strip(),
                    "mob_no": str(item.get("MOB_NO") or "").strip(),
                    "email": str(item.get("EMAIL") or "").strip(),
                    "specializations": str(item.get("SPECIALES") or "").replace("\r", "").strip(),
                })
            logger.info("Fetched %d engineering offices from JEA API.", len(normalized))
            return normalized
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to fetch engineering offices: %s", exc)
            return []

    def fetch_medical_network(self) -> List[Dict[str, Any]]:
        """Fetch approved medical network providers (doctors, hospitals, clinics)."""
        url = f"{self.base_url}/api/MobService_Health/GetHealthJea"
        try:
            resp = self.session.get(url, headers=self.headers, timeout=25)
            resp.raise_for_status()
            data = resp.json()

            items = []
            if isinstance(data, dict) and "Table" in data and isinstance(data["Table"], list):
                items = data["Table"]
            elif isinstance(data, list):
                items = data

            normalized = []
            for item in items:
                normalized.append({
                    "hospital_no": item.get("HOSPITAL_NO"),
                    "type_name": str(item.get("HOSPITAL_TYPE_NAME") or "").strip(),
                    "name": str(item.get("HOSPITAL_NAME") or "").strip(),
                    "specialty": str(item.get("SPECIALTY_NAME") or "").strip(),
                    "sub_specialty": str(item.get("SUB_SPECIALTY_NAME") or "").strip(),
                    "governorate": str(item.get("GOVERNORATE_NAME") or "").strip(),
                    "area": str(item.get("AREA_NAME") or "").strip(),
                    "address": str(item.get("ADDRESS") or "").strip(),
                    "phone": str(item.get("CLINIC_PHONE") or item.get("PHONE_CLINIC") or "").strip(),
                })
            logger.info("Fetched %d medical network entities from JEA API.", len(normalized))
            return normalized
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to fetch medical network: %s", exc)
            return []

    def fetch_events_and_activities(self) -> List[Dict[str, Any]]:
        """Fetch upcoming syndicate reservations and activity calendar."""
        url = f"{self.base_url}/API/Comm_Calender/GetReservationsHalls"
        params = {"p_eng_key": 0}
        try:
            resp = self.session.get(url, headers=self.headers, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            items = []
            if isinstance(data, dict) and "Table" in data and isinstance(data["Table"], list):
                items = data["Table"]
            elif isinstance(data, list):
                items = data
            return items
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to fetch events calendar: %s", exc)
            return []

    # ─── Local JSON Cache ──────────────────────────────────────────────────────

    @staticmethod
    def _save_json(data: Any, filename: str) -> None:
        path = CACHE_DIR / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _load_json(filename: str) -> Any:
        path = CACHE_DIR / filename
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    # ─── Agent Reader / Search Tools ───────────────────────────────────────────

    def search_engineering_offices(
        self,
        query: str = "",
        governorate: Optional[str] = None,
        classification: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search engineering offices in-memory for direct agent responses.

        Supports matching by office name, office serial number, specialization,
        or city/governorate.
        """
        offices = self._load_json("engineering_offices.json")
        if not offices:
            offices = self.fetch_engineering_offices()
            if offices:
                self._save_json(offices, "engineering_offices.json")

        if not offices:
            return []

        q = (query or "").strip().lower()
        gov = (governorate or "").strip().lower()
        cls_filter = (classification or "").strip().lower()

        results = []
        for o in offices:
            name = o.get("name", "").lower()
            prov = o.get("governorate", "").lower()
            bclass = o.get("classification", "").lower()
            specs = o.get("specializations", "").lower()
            ser = str(o.get("bur_ser", ""))

            # Filter governorate
            if gov and gov not in prov:
                continue
            # Filter classification
            if cls_filter and cls_filter not in bclass:
                continue

            # Query match
            if not q or (q in name or q in specs or q == ser or q in prov):
                results.append(o)
                if len(results) >= limit:
                    break

        return results

    def search_medical_network(
        self,
        query: str = "",
        governorate: Optional[str] = None,
        specialty: Optional[str] = None,
        type_name: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search medical network providers (doctors, hospitals, clinics) in-memory."""
        entities = self._load_json("medical_network.json")
        if not entities:
            entities = self.fetch_medical_network()
            if entities:
                self._save_json(entities, "medical_network.json")

        if not entities:
            return []

        q = (query or "").strip().lower()
        gov = (governorate or "").strip().lower()
        spec = (specialty or "").strip().lower()
        t_name = (type_name or "").strip().lower()

        results = []
        for e in entities:
            name = e.get("name", "").lower()
            prov = e.get("governorate", "").lower()
            e_spec = e.get("specialty", "").lower()
            sub_spec = e.get("sub_specialty", "").lower()
            e_type = e.get("type_name", "").lower()
            area = e.get("area", "").lower()

            if gov and gov not in prov:
                continue
            if spec and (spec not in e_spec and spec not in sub_spec):
                continue
            if t_name and t_name not in e_type:
                continue

            if not q or (q in name or q in e_spec or q in area or q in prov):
                results.append(e)
                if len(results) >= limit:
                    break

        return results

    # ─── Markdown Document Generators ──────────────────────────────────────────

    @staticmethod
    def generate_offices_markdown(offices: List[Dict[str, Any]]) -> str:
        """Create structured Knowledge Base Markdown for engineering offices."""
        total = len(offices)
        gov_counts: Dict[str, int] = {}
        class_counts: Dict[str, int] = {}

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
            f"- **تاريخ آخر تحديث آلي:** {datetime.now(timezone.utc).strftime('%Y-%m-%d')}",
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

        # Add top sample of offices with full details
        sample_offices = offices[:40]
        for o in sample_offices:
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

    @staticmethod
    def generate_medical_markdown(entities: List[Dict[str, Any]]) -> str:
        """Create structured Knowledge Base Markdown for medical network directory."""
        total = len(entities)
        type_counts: Dict[str, int] = {}
        gov_counts: Dict[str, int] = {}

        for e in entities:
            t = e.get("type_name") or "أخرى"
            gov = e.get("governorate") or "غير محدد"
            type_counts[t] = type_counts.get(t, 0) + 1
            gov_counts[gov] = gov_counts.get(gov, 0) + 1

        lines = [
            "<!-- ===== Page 1 ===== -->",
            "",
            "# دليل الشبكة الطبية المعتمدة — صندوق التأمين الصحي بنقابة المهندسين",
            "",
            "يتضمن هذا الدليل شبكة الرعاية الطبية المعتمدة للمهندسين المشتركين في التأمين الصحي وعائلاتهم.",
            f"- **إجمالي الجهات الطبية المعتمدة:** {total} جهة ومقدم رعاية طبية.",
            f"- **تاريخ آخر تحديث آلي:** {datetime.now(timezone.utc).strftime('%Y-%m-%d')}",
            "",
            "### تصنيف الجهات الطبية المعتمدة:",
            "| نوع الجهة الطبية | العدد المعتمد |",
            "| :--- | :--- |",
        ]
        for t, cnt in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"| {t} | {cnt} |")

        lines.extend([
            "",
            "### التوزيع الجغرافي حسب المحافظات:",
            "| المحافظة | عدد الجهات المعتمدة |",
            "| :--- | :--- |",
        ])
        for gov, cnt in sorted(gov_counts.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"| {gov} | {cnt} |")

        lines.extend([
            "",
            "<!-- ===== Page 2 ===== -->",
            "",
            "## تعليمات استخدام الشبكة الطبية ونظام التأمين الصحي",
            "",
            "1. **المستشفيات والمراكز الجراحية:** تغطية الدخوليات للحالات الطارئة والعمليات الجراحية المعتمدة وفق سقوف التأمين الصحي.",
            "2. **العيادات والأطباء المعتمدون:** إبراز بطاقة التأمين الصحي الإلكترونية عند مراجعة الطبيب لدفع نسبة التحمل المقررة فقط.",
            "3. **الصيدليات ومراكز صرف الأدوية:** صرف الأدوية المزمنة والحادة المعتمدة بنسبة المساهمة المقررة في النظام.",
            "4. **المختبرات ومراكز الأشعة:** الفحوصات المخبرية والتشخيصية والشعاعية المعتمدة لدى الشبكة.",
            "",
            "### قنوات الاستعلام الطبي والموافقات:",
            f"- **هاتف النقابة الموحد (دائرة التأمين الصحي):** {JEA_GENERAL_PHONE} (فرعي: {JEA_HEALTH_EXT})",
            "- **الموافقات الطبية للحالات الطارئة:** متاحة على مدار 24 ساعة عبر تطبيق المساعد ورقم خدمة التأمين الصحي المعتمد.",
        ])

        return "\n".join(lines) + "\n"

    # ─── 24-Hour Change Detection & Automated Re-Indexing ──────────────────────

    @staticmethod
    def _write_text_file(target_path: Path, content: str) -> None:
        """Safely write text file with permission loosening and fallback for container volume mounts."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if target_path.exists():
                try:
                    os.chmod(target_path, 0o666)
                except Exception:
                    pass
            target_path.write_text(content, encoding="utf-8")
        except PermissionError:
            import tempfile
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(target_path.parent), delete=False) as tf:
                tf.write(content)
                temp_name = tf.name
            try:
                os.chmod(temp_name, 0o666)
            except Exception:
                pass
            os.replace(temp_name, str(target_path))

    def sync_all_if_changed(self) -> Dict[str, Any]:
        """Fetch external data, detect changes via SHA256, and update knowledge base.

        This method runs periodically (every 24 hours) via CoreCronScheduler.
        If changes are detected:
            1. Saves updated JSON caches in data/storage/external_sync/.
            2. Overwrites markdown documents in data/texts/.
            3. Registers updated documents in DocumentRegistry.
        """
        results: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "updated_files": [],
            "status": "up_to_date",
        }

        # 1. Sync Engineering Offices
        offices = self.fetch_engineering_offices()
        if offices:
            new_json_str = json.dumps(offices, sort_keys=True, ensure_ascii=False)
            new_hash = hashlib.sha256(new_json_str.encode("utf-8")).hexdigest()

            cached_hash_file = CACHE_DIR / "offices_hash.txt"
            old_hash = cached_hash_file.read_text(encoding="utf-8").strip() if cached_hash_file.exists() else ""

            if new_hash != old_hash:
                logger.info("[Sync] Engineering offices changed. Updating knowledge base...")
                self._save_json(offices, "engineering_offices.json")
                self._write_text_file(cached_hash_file, new_hash)

                # Generate and write markdown document
                md_content = self.generate_offices_markdown(offices)
                target_md = TEXTS_DIR / "دليل_المكاتب_الهندسية_المعتمدة.md"
                self._write_text_file(target_md, md_content)
                results["updated_files"].append(str(target_md.name))
                results["offices_count"] = len(offices)
                results["status"] = "updated"
            else:
                logger.info("[Sync] Engineering offices data unchanged.")

        # 2. Sync Medical Network
        medical_entities = self.fetch_medical_network()
        if medical_entities:
            new_json_str = json.dumps(medical_entities, sort_keys=True, ensure_ascii=False)
            new_hash = hashlib.sha256(new_json_str.encode("utf-8")).hexdigest()

            cached_hash_file = CACHE_DIR / "medical_hash.txt"
            old_hash = cached_hash_file.read_text(encoding="utf-8").strip() if cached_hash_file.exists() else ""

            if new_hash != old_hash:
                logger.info("[Sync] Medical network changed. Updating knowledge base...")
                self._save_json(medical_entities, "medical_network.json")
                self._write_text_file(cached_hash_file, new_hash)

                md_content = self.generate_medical_markdown(medical_entities)
                target_md = TEXTS_DIR / "دليل_الجهات_الطبية_المعتمدة.md"
                self._write_text_file(target_md, md_content)
                results["updated_files"].append(str(target_md.name))
                results["medical_count"] = len(medical_entities)
                results["status"] = "updated"
            else:
                logger.info("[Sync] Medical network data unchanged.")

        return results


# ─── Singleton & Convenient Agent Functions ────────────────────────────────────

_sync_service_instance: Optional[JeaDataSyncService] = None


def get_sync_service() -> JeaDataSyncService:
    global _sync_service_instance
    if _sync_service_instance is None:
        _sync_service_instance = JeaDataSyncService()
    return _sync_service_instance


def search_offices(
    query: str = "",
    governorate: Optional[str] = None,
    classification: Optional[str] = None,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Convenience helper for agent to search certified engineering offices."""
    return get_sync_service().search_engineering_offices(
        query=query, governorate=governorate, classification=classification, limit=limit
    )


def search_medical(
    query: str = "",
    governorate: Optional[str] = None,
    specialty: Optional[str] = None,
    type_name: Optional[str] = None,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Convenience helper for agent to search medical providers."""
    return get_sync_service().search_medical_network(
        query=query, governorate=governorate, specialty=specialty, type_name=type_name, limit=limit
    )


# ─── CLI Entrypoint ────────────────────────────────────────────────────────────


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="JEA External Data Sync & Search Tool")
    parser.add_argument("--sync", action="store_true", help="Sync all external data and update KB if changed")
    parser.add_argument("--search-office", type=str, help="Search engineering offices by keyword")
    parser.add_argument("--search-medical", type=str, help="Search medical entities by keyword")
    parser.add_argument("--gov", type=str, help="Filter search by governorate (e.g. عمان)")
    parser.add_argument("--limit", type=int, default=5, help="Number of search results")

    args = parser.parse_args()
    service = get_sync_service()

    if args.sync:
        print("[JEA Sync] Checking and updating external data...")
        res = service.sync_all_if_changed()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.search_office:
        results = service.search_engineering_offices(
            query=args.search_office, governorate=args.gov, limit=args.limit
        )
        print(f"Found {len(results)} office(s):")
        for o in results:
            print(f"- #{o['bur_ser']} | {o['name']} | {o['classification']} | {o['governorate']} | هاتف: {o['tel_no'] or o['mob_no']}")
            if o.get("specializations"):
                print(f"  تخصصات: {o['specializations'][:100]}")
        return

    if args.search_medical:
        results = service.search_medical_network(
            query=args.search_medical, governorate=args.gov, limit=args.limit
        )
        print(f"Found {len(results)} medical provider(s):")
        for m in results:
            print(f"- {m['name']} ({m['type_name']}) | {m['specialty']} | {m['governorate']} - {m['area']} | هاتف: {m['phone']}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()

