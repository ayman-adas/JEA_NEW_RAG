"""JEA User Personal Query Service.

Handles personalized inquiries in chat based on user number (engineer number / national id)
and user type (engineer, beneficiary, engineering office, employee):
1. Financial Inquiry (الاستعلام المالي والذمم المستحقة)
2. Health Insurance Cards & Beneficiaries (بطاقة التأمين الصحي والمستفيدين)
3. Historical Pension Statements (كشف مسددات صندوق التقاعد)
4. Engineer Accredited Experiences (عرض الخبرات الهندسية المعتمدة)
5. User Profile / Syndicate Registration (البيانات النقابية المسجلة)
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import (
    JEA_API_BASE_URL,
    JEA_API_TOKEN,
    JEA_CLIENT_SECURITY,
    JEA_GENERAL_PHONE,
    JEA_HEALTH_EXT,
    JEA_PORTAL_URL,
    JEA_RETIREMENT_EXT,
    JEA_SUBSCRIBERS_EXT,
)

logger = logging.getLogger("jea_user_query_service")

# Mapping user type descriptions and codes
USER_TYPE_MAP = {
    "مهندس": 2,
    "engineer": 2,
    "1": 2,
    "2": 2,
    "صديق نقابة": 3,
    "friend": 3,
    "3": 3,
    "مكتب": 5,
    "مكتب هندسي": 5,
    "office": 5,
    "5": 5,
    "موظف": 7,
    "employee": 7,
    "7": 7,
    "مستفيد": 2,
    "وريث": 2,
    "زائر": 0,
    "ضيف": 0,
    "guest": 0,
    "0": 0,
}

USER_TYPE_NAMES = {
    2: "مهندس",
    3: "صديق نقابة",
    5: "مكتب هندسي",
    7: "موظف",
    0: "زائر / غير محدد",
}


class JeaUserQueryService:
    """Processes user-specific dynamic GET queries from JEA upstream APIs."""

    def __init__(
        self,
        base_url: str = JEA_API_BASE_URL,
        token: str = JEA_API_TOKEN,
        client_security: str = JEA_CLIENT_SECURITY,
    ):
        self.base_url = (base_url or JEA_API_BASE_URL).rstrip("/")
        self.token = token or JEA_API_TOKEN
        self.client_security = client_security or JEA_CLIENT_SECURITY

        self.session = requests.Session()
        retries = Retry(total=2, backoff_factor=0.5, status_forcelist=[502, 503, 504])
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=retries)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    @property
    def headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "client_security": self.client_security,
            "Content-Type": "application/json",
        }

    # ─── Identity & Intent Resolution ──────────────────────────────────────────

    def extract_identity(
        self,
        user_context: Optional[Dict[str, Any]] = None,
        text: str = "",
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[Optional[str], int, Optional[str]]:
        """Extracts (engineer_number, user_type_code, phone) from context or text."""
        ctx = user_context or {}
        num = (
            ctx.get("engineer_number")
            or ctx.get("p_eng_key")
            or ctx.get("user_id")
            or ctx.get("national_id")
            or ctx.get("number")
        )
        if num is not None:
            num = str(num).strip()
            if num.lower() in ("none", "null", "0", ""):
                num = None

        # Fallback: Extract from user text if not in context
        if not num and text:
            # Pattern: رقمي 12345 or رقم المهندس 12345 or #12345
            match = re.search(
                r"(?:رقمي|الرقم|الهندسي|رقم\s*المهندس|عضويتي|رقم\s*العضوية|key|id)[\s:#]*([0-9]{3,10})",
                text,
                re.IGNORECASE,
            )
            if match:
                num = match.group(1).strip()
            else:
                # Standalone 4 to 8 digit number
                match_digits = re.search(r"\b([0-9]{4,8})\b", text)
                if match_digits:
                    num = match_digits.group(1).strip()

        # Fallback: Check history for previous mention of number
        if not num and history:
            for turn in reversed(history):
                if isinstance(turn, dict) and turn.get("role") == "user":
                    c = turn.get("content", "")
                    m = re.search(
                        r"(?:رقمي|الرقم|الهندسي|رقم\s*المهندس|عضويتي)[\s:#]*([0-9]{3,10})",
                        c,
                        re.IGNORECASE,
                    )
                    if m:
                        num = m.group(1).strip()
                        break

        # Resolve User Type
        raw_type = ctx.get("user_type") or ctx.get("type") or ctx.get("p_srctyp") or ""
        type_code = 2  # default: Engineer (مهندس)
        if raw_type:
            raw_type_str = str(raw_type).strip().lower()
            type_code = USER_TYPE_MAP.get(raw_type_str, 2)
        else:
            # Check text for user type keywords
            if text:
                t_lower = text.lower()
                for k, v in USER_TYPE_MAP.items():
                    if k in t_lower and len(k) > 2:
                        type_code = v
                        break

        phone = ctx.get("phone") or ctx.get("mobile")
        if not phone and text:
            phone_m = re.search(r"\b(07[789]\d{7})\b", text)
            if phone_m:
                phone = phone_m.group(1).strip()

        return num, type_code, phone

    def detect_inquiry_intent(self, query: str) -> Optional[str]:
        """Classifies if query is asking for personal account/service data."""
        if not query:
            return None
        q = query.lower()

        # 1. Financial Inquiry
        fin_keywords = [
            "استعلام مالي",
            "وضعي المالي",
            "ذممي",
            "ذمم",
            "الذمم المالية",
            "كم علي التزامات",
            "كم علي فلوس",
            "مستحقاتي",
            "المستحقات",
            "اشتراكي السنوي",
            "رسوم النقابة",
            "المبالغ المطلوبة",
            "كشف الحساب المالي",
            "financial inquiry",
            "my dues",
            "my balance",
        ]
        if any(k in q for k in fin_keywords):
            return "financial"

        # 2. Health Cards
        health_keywords = [
            "بطاقة التأمين",
            "بطاقة التأمين الصحي",
            "كرت التأمين",
            "تأميني الصحي",
            "المستفيدين بالتأمين",
            "سقف التأمين",
            "أفراد عائلتي بالتأمين",
            "صلاحية التأمين",
            "health card",
            "insurance card",
        ]
        if any(k in q for k in health_keywords):
            return "health_card"

        # 3. Pension Statement
        pension_keywords = [
            "مسددات التقاعد",
            "كشف التقاعد",
            "كم مسدد للتقاعد",
            "المبالغ المسددة للتقاعد",
            "اشتراكات التقاعد",
            "مسددات صندوق التقاعد",
            "pension statement",
            "historical pension",
        ]
        if any(k in q for k in pension_keywords):
            return "pension_statement"

        # 4. Experience View
        exp_keywords = [
            "عرض خبراتي",
            "خبراتي",
            "خبراتي المعتمدة",
            "سنوات الخبرة",
            "الخبرات المعتمدة",
            "خبراتي المسجلة",
            "accredited experience",
            "my experience",
        ]
        if any(k in q for k in exp_keywords):
            return "experience"

        # 5. User Profile / Registration info
        profile_keywords = [
            "بياناتي النقابية",
            "ملفي الشخصي",
            "معلوماتي المسجلة",
            "رقمي في النقابة",
            "رقم هاتفي المسجل",
            "my profile",
        ]
        if any(k in q for k in profile_keywords):
            return "profile"

        return None

    # ─── API Callers & Data Formatters ─────────────────────────────────────────

    def get_financial_inquiry(self, eng_key: str) -> Dict[str, Any]:
        """Calls 4 JEA financial endpoints and computes balances."""
        params = {"p_eng_key": eng_key}

        # 1. Basic Info
        url1 = f"{self.base_url}/API/FinancialInquiry/GetFinInquiry1"
        r1 = self.session.get(url1, headers=self.headers, params=params, timeout=15)
        r1.raise_for_status()
        d1 = r1.json().get("Table", [])
        basic = d1[0] if (d1 and isinstance(d1, list)) else {}

        # 2. Receivables
        url2 = f"{self.base_url}/API/FinancialInquiry/GetFinInquiry2"
        r2 = self.session.get(url2, headers=self.headers, params=params, timeout=15)
        d2 = r2.json().get("Table", []) if r2.status_code == 200 else []

        # 3. Retirement dues
        url3 = f"{self.base_url}/API/FinancialInquiry/GetFinInquiry3"
        r3 = self.session.get(url3, headers=self.headers, params=params, timeout=15)
        d3 = r3.json().get("Table", []) if r3.status_code == 200 else []

        # 4. Deposits
        url4 = f"{self.base_url}/API/FinancialInquiry/GetFinInquiry4"
        r4 = self.session.get(url4, headers=self.headers, params=params, timeout=15)
        d4 = r4.json().get("Table", []) if r4.status_code == 200 else []

        # Sum totals
        receivables_sum = sum(
            float(item.get("TOTAL") or item.get("total") or 0) for item in d2
        )
        retirement_sum = sum(
            float(item.get("TOTAL") or item.get("total") or 0) for item in d3
        )
        deposits_sum = sum(
            float(item.get("AMT") or item.get("amt") or 0) for item in d4
        )
        net_dues = receivables_sum + retirement_sum - deposits_sum

        return {
            "basic": basic,
            "receivables": d2,
            "retirement": d3,
            "deposits": d4,
            "receivables_sum": round(receivables_sum, 3),
            "retirement_sum": round(retirement_sum, 3),
            "deposits_sum": round(deposits_sum, 3),
            "net_dues": round(net_dues, 3),
        }

    def format_financial_inquiry(self, eng_key: str, data: Dict[str, Any]) -> str:
        """Formats financial data into structured Arabic response."""
        basic = data.get("basic", {})
        eng_name = basic.get("V_ENG_NAME") or "الزميل المهندس"
        momares = basic.get("V_ENG_MOMARES") or "—"
        slice_val = basic.get("V_CURR_SLICE") or "—"
        sys_date = basic.get("V_SYSDATE") or ""

        rec_sum = data["receivables_sum"]
        ret_sum = data["retirement_sum"]
        dep_sum = data["deposits_sum"]
        net_sum = data["net_dues"]

        lines = [
            f"### 💳 كشف الاستعلام المالي المباشر (رقم: {eng_key})",
            "",
            f"- **الاسم:** {eng_name}",
            f"- **الرقم الهندسي:** {eng_key}",
            f"- **حالة الممارسة النقابية:** {momares}",
            f"- **الشريحة التقاعدية الحالية:** {slice_val}",
            "",
            "#### 📊 تفاصيل الذمم والالتزامات المالية:",
            f"- **ذمم صندوق النقابة (الاشتراكات السنوية والرسوم):** {rec_sum} د.أ",
            f"- **ذمم صندوق التقاعد:** {ret_sum} د.أ",
            f"- **الأمانات والودائع الدائنة:** {dep_sum} د.أ",
            "",
            "---",
            f"💰 **صافي الذمم المطلوبة للسداد: {net_sum} د.أ**",
            "",
        ]

        # Recent transactions if available
        rec_list = data.get("receivables", [])
        if rec_list:
            lines.append("##### تفاصيل الحركات المطلوبة:")
            for item in rec_list[:5]:
                desc = item.get("TRANS_DESC") or item.get("trans_desc") or "حركة مالية"
                tot = item.get("TOTAL") or item.get("total") or 0
                lines.append(f"- {desc}: {tot} د.أ")
            lines.append("")

        lines.extend([
            "> [!NOTE]",
            f"> صَدر هذا الكشف آلياً من النظام المالي لنقابة المهندسين الأردنيين ({sys_date}).",
            "",
            "**للدفع الإلكتروني أو الاستفسار:**",
            "- الدفع عبر إي فواتيركم (eFAWATEERcom) - نقابة المهندسين الأردنيين.",
            f"- هاتف دائرة المشتركين والتحصيل: `{JEA_GENERAL_PHONE}` فرعي `{JEA_SUBSCRIBERS_EXT}`.",
        ])

        return "\n".join(lines)

    def get_health_cards(self, eng_key: str, user_type: int = 2) -> List[Dict[str, Any]]:
        """Calls GET_Cards_health endpoint."""
        url = f"{self.base_url}/api/MobService_Health/GET_Cards_health"
        params = {"p_eng_key": eng_key, "p_fincrd_srctyp_val": user_type}
        r = self.session.get(url, headers=self.headers, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        return data.get("Table", []) if isinstance(data, dict) else []

    def format_health_cards(self, eng_key: str, cards: List[Dict[str, Any]]) -> str:
        """Formats health cards into structured Arabic response."""
        if not cards:
            return (
                f"### 🏥 بطاقة التأمين الصحي (رقم: {eng_key})\n\n"
                f"لم يتم العثور على بطاقات تأمين صحي نشطة مسجلة للرقم الهندسي ({eng_key}).\n\n"
                "**للاشتراك أو تجديد التأمين الصحي:**\n"
                f"- التواصل مع دائرة التأمين الصحي: `{JEA_GENERAL_PHONE}` فرعي `{JEA_HEALTH_EXT}`."
            )

        c0 = cards[0]
        sub_name = c0.get("SUBSCRIBER_NAME") or c0.get("NAME_ENG") or "المشترك"
        degree = c0.get("DEGREE") or c0.get("MM_TYPE") or "درجة أولى"
        program = c0.get("PROGRAM") or c0.get("GRADE") or "تأمين أساسي"
        expiry = c0.get("EXPIRY_DATE") or c0.get("DATE_END") or "سارية"

        lines = [
            f"### 🏥 بيانات بطاقة التأمين الصحي (رقم: {eng_key})",
            "",
            f"- **اسم المشترك الرئيسي:** {sub_name}",
            f"- **فئة وبرنامج التأمين:** {program} / {degree}",
            f"- **تاريخ انتهاء البطاقة:** {expiry}",
            f"- **عدد الأفراد المشمولين:** {len(cards)} فرد",
            "",
            "#### المستفيدون المشمولون بالبطاقة:",
        ]

        for idx, item in enumerate(cards, 1):
            name = item.get("BEN_NAME") or item.get("BENNAME") or sub_name
            rel = item.get("RELATION") or item.get("REL_NAME") or "المشترك نفسه"
            c_id = item.get("CARD_ID") or item.get("FINCRD_ID") or "—"
            lines.append(f"{idx}. **{name}** ({rel}) — بطاقة رقم: `{c_id}`")

        lines.extend([
            "",
            "**تعليمات الاستخدام:**",
            "- إبراز البطاقة الإلكترونية أو بطاقة الأحوال لدى المستشفيات والمراكز الطبية المعتمدة.",
            f"- للاستفسار أو الموافقات الطبية الطارئة: `{JEA_GENERAL_PHONE}` فرعي `{JEA_HEALTH_EXT}`.",
        ])
        return "\n".join(lines)

    def get_pension_statement(self, eng_key: str) -> Dict[str, Any]:
        """Calls pension validation and historical payments."""
        url = f"{self.base_url}/API/HistoricalRtrPaid/EngRtrValidation"
        params = {"p_eng_key": eng_key}
        r = self.session.get(url, headers=self.headers, params=params, timeout=15)
        val_data = r.json().get("Table", []) if r.status_code == 200 else []
        return val_data[0] if (val_data and isinstance(val_data, list)) else {}

    def format_pension_statement(self, eng_key: str, data: Dict[str, Any]) -> str:
        """Formats pension statement response."""
        if not data:
            return (
                f"### 🏛️ كشف مسددات صندوق التقاعد (رقم: {eng_key})\n\n"
                f"لم يتم العثور على حركات تقاعد مسجلة لهذا الرقم ({eng_key}).\n"
                f"- هاتف دائرة التقاعد: `{JEA_GENERAL_PHONE}` فرعي `{JEA_RETIREMENT_EXT}`."
            )

        name = data.get("A_ENG_NAME") or data.get("ENG_NAME") or "الزميل المهندس"
        status = data.get("RTR_STATUS") or "مشترك"
        slice_name = data.get("RTR_SLICE") or "—"
        paid_m = data.get("PAID_MONTHS") or data.get("TOTAL_MONTHS") or 0
        tot_amt = data.get("TOTAL_AMT") or 0

        return (
            f"### 🏛️ كشف مسددات صندوق التقاعد (رقم: {eng_key})\n\n"
            f"- **الاسم:** {name}\n"
            f"- **الرقم الهندسي:** {eng_key}\n"
            f"- **حالة الاشتراك التقاعدي:** {status}\n"
            f"- **الشريحة التقاعدية:** {slice_name}\n"
            f"- **إجمالي الأشهر المسددة:** {paid_m} شهر\n"
            f"- **إجمالي المبالغ المسددة للصندوق:** {tot_amt} د.أ\n\n"
            "**للاطلاع على كشف الحساب المفصل:** يرجى الدخول لبوابة نقابة المهندسين (jeagate.org) أو مراجعة دائرة التقاعد."
        )

    def get_experiences(self, eng_key: str) -> List[Dict[str, Any]]:
        """Calls ShowExpert endpoint."""
        url = f"{self.base_url}/api/ShowEngExpert/ShowExpert"
        params = {"p_eng_key": eng_key}
        r = self.session.get(url, headers=self.headers, params=params, timeout=15)
        data = r.json().get("Table", []) if r.status_code == 200 else []
        return data if isinstance(data, list) else []

    def format_experiences(self, eng_key: str, exps: List[Dict[str, Any]]) -> str:
        """Formats accredited engineering experiences."""
        if not exps:
            return (
                f"### 📋 سجل الخبرات الهندسية المعتمدة (رقم: {eng_key})\n\n"
                f"لا توجد خبرات هندسية معتمدة مسجلة حالياً للرقم الهندسي ({eng_key}).\n\n"
                "**لاعتماد خبرة هندسية جديدة:**\n"
                "- تقديم طلب عبر خدمة (اعتماد خبرات مهندس) من خلال بوابة جيت الإلكترونية أو تطبيق النقابة."
            )

        lines = [
            f"### 📋 سجل الخبرات الهندسية المعتمدة (رقم: {eng_key})",
            "",
            f"- **إجمالي الخبرات المعتمدة:** {len(exps)} خبرة مسجلة.",
            "",
            "#### تفاصيل الخبرات:",
        ]

        for i, e in enumerate(exps, 1):
            comp = e.get("COMPANY_NAME") or e.get("INSTITUTION") or "مؤسسة هندسية"
            role = e.get("JOB_TITLE") or e.get("SPECIALTY") or "مهندس"
            f_date = e.get("FROM_DATE") or ""
            t_date = e.get("TO_DATE") or "حتى الآن"
            country = e.get("COUNTRY") or "الأردن"
            lines.append(f"{i}. **{comp}** — {role} ({country})\n   الفترة: من {f_date} إلى {t_date}")

        return "\n".join(lines)

    # ─── Master Handler ────────────────────────────────────────────────────────

    def handle_personal_inquiry(
        self,
        query: str,
        user_context: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
        lang: str = "ar",
    ) -> Optional[Dict[str, Any]]:
        """Handles a chat message if it relates to personal service data."""
        intent = self.detect_inquiry_intent(query)
        if not intent:
            return None

        eng_key, user_type, phone = self.extract_identity(user_context, query, history)

        # If number is missing, prompt the user specifically for their number
        if not eng_key:
            inquiry_names = {
                "financial": "الاستعلام المالي وجلب كشف الذمم والمستحقات",
                "health_card": "استعراض بيانات بطاقة التأمين الصحي والمستفيدين",
                "pension_statement": "استخراج كشف مسددات واشتراكات صندوق التقاعد",
                "experience": "عرض سجل الخبرات الهندسية المعتمدة",
                "profile": "استعراض بياناتك النقابية المسجلة",
            }
            target_service = inquiry_names.get(intent, "إتمام الاستعلام")
            prompt_msg = (
                f"لإتمام **{target_service}** المباشر من أنظمة النقابة، "
                "يرجى تزويدي بـ **الرقم الهندسي** (أو رقم العضوية).\n\n"
                "*مثال:* يمكنك كتابة `رقمي 12345` أو اختيار نوع الدخول (مهندس، مكتب، مستفيد)."
            )
            return {
                "answer": prompt_msg,
                "type": "missing_number_prompt",
                "sources": [],
            }

        logger.info(
            "Executing personal inquiry '%s' for user #%s (type: %d)",
            intent,
            eng_key,
            user_type,
        )

        try:
            if intent == "financial":
                data = self.get_financial_inquiry(eng_key)
                answer = self.format_financial_inquiry(eng_key, data)
            elif intent == "health_card":
                cards = self.get_health_cards(eng_key, user_type)
                answer = self.format_health_cards(eng_key, cards)
            elif intent == "pension_statement":
                stmt = self.get_pension_statement(eng_key)
                answer = self.format_pension_statement(eng_key, stmt)
            elif intent == "experience":
                exps = self.get_experiences(eng_key)
                answer = self.format_experiences(eng_key, exps)
            elif intent == "profile":
                data = self.get_financial_inquiry(eng_key)
                answer = self.format_financial_inquiry(eng_key, data)
            else:
                return None

            return {
                "answer": answer,
                "type": intent,
                "sources": [
                    {
                        "title": f"أنظمة نقابة المهندسين الإلكترونية — خدمة {intent}",
                        "text": f"استعلام مباشر للرقم {eng_key} بتاريخ حديث.",
                        "score": 1.0,
                    }
                ],
            }

        except Exception as exc:
            logger.error(
                "Personal inquiry '%s' failed for user #%s: %s",
                intent,
                eng_key,
                exc,
                exc_info=True,
            )
            err_msg = (
                f"تعذر استرداد البيانات من أنظمة النقابة حالياً للرقم ({eng_key}).\n\n"
                f"يرجى التأكد من صحة الرقم الهندسي أو المحاولة لاحقاً، أو التواصل مباشرة مع هاتف النقابة: `{JEA_GENERAL_PHONE}`."
            )
            return {
                "answer": err_msg,
                "type": "error",
                "sources": [],
            }


# Singleton accessor
_service_instance: Optional[JeaUserQueryService] = None


def get_user_query_service() -> JeaUserQueryService:
    global _service_instance
    if _service_instance is None:
        _service_instance = JeaUserQueryService()
    return _service_instance
