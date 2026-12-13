"""Query understanding: one model call that turns the message + conversation into a plan."""

from __future__ import annotations

import datetime as _dt
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.config import HISTORY_PROMPT_CHARS, HISTORY_PROMPT_TURNS, PREPROCESS_MIN_CONFIDENCE

logger = logging.getLogger("assistant.understanding")

INTENTS = (
    "question",          # information about the guild: rules, fees, procedures, benefits, services, contacts
    "case",              # the member's own case/transaction/complaint that staff must handle or decide
    "personal_data",     # the member's own records that a lookup tool can show
    "transfer_request",  # ONLY when the member explicitly asks to talk to human staff / open a ticket (e.g. "بدي موظف", "افتح تذكرة", "حوّلني"). NEVER for service requests like "بدي شهادة تصنيف" or "بدي أجدد اشتراكي" (those are "question")
    "transfer_reply",    # answers the assistant's previous offer to pass the case to staff
    "smalltalk",         # greeting, thanks, goodbye, questions about the assistant itself
    "out_of_scope",      # not related to the guild or engineering-profession services
    "unclear",           # too vague to know what is asked
)
URGENCY = ("normal", "medium", "high", "immediate")
EMOTIONS = ("neutral", "angry", "frustrated", "distressed", "grateful")

_ARABIC = re.compile(r"[\u0600-\u06FF]")

_SYSTEM = """You are the query-understanding step of the member-services assistant of the Jordan Engineers Association (نقابة المهندسين الأردنيين, JEA).
Read the conversation and the member's new message and return ONLY a JSON object with this shape:
{
  "language": "ar" or "en" (the language the member wrote the new message in),
  "intent": one of %(intents)s,
  "standalone_question": "the member's request rewritten as ONE complete, self-contained request in the member's language (Modern Standard Arabic if Arabic). Resolve every reference to earlier turns (pronouns, 'and for him?', 'what about the second one', a bare category answering a clarifying question) so it can be understood without the conversation. Keep every concrete detail: nationality, university country, specialisation, program names, ages, dates, amounts, numbers.",
  "sub_questions": [
    {"question": "one information need, self-contained", "search_queries": ["2-3 short Modern Standard ARABIC search queries using the vocabulary of official guild documents (e.g. 'رسوم الانتساب للمهندسين العرب', 'شروط تسجيل المهندسين الأجانب الوثائق المطلوبة')"]}
  ],
  "personal_data": one of %(tools)s or "" - ONLY when the member explicitly asks to see THEIR OWN personal records (e.g. "كم رصيدي", "كم علي ذمم", "كشف حسابي التقاعدي", "بطاقتي التأمينية", "خبراتي"). NEVER use personal_data for general, educational, or policy questions about the syndicate's funds, pension fund status, actuarial studies, or financial situation (e.g. "أخبرني عن صندوق التقاعد والوضع المالي", "ما هو الوضع المالي للصندوق؟", "معلومات عن صندوق التقاعد") — these are ALWAYS intent "question" with personal_data: "". Also NEVER use personal_data for "صرفية مقيم" / "صرفيات المقيم" (resident disbursements / APP-20) — use intent "case" or "question" with personal_data: "",
  "directory": null, or - ONLY when the main request is to FIND / LIST approved providers or offices (names, places, phone numbers), or to check whether a named doctor, hospital, pharmacy, lab or engineering office is in the approved list - {"kind": "medical" or "office", "provider_type": one of DIRECTORY provider types or "", "specialty": for medical one of DIRECTORY specialties, for offices the engineering specialty in plain Arabic (e.g. "مساحة", "كهرباء"), or "", "classification": for offices one of DIRECTORY office classifications or "", "area": the place the member names (area, street or city), always written in Arabic script since the directory is Arabic (e.g. "Shmeisani" -> "الشميساني"), or "", "name": the doctor / facility / office name or number the member gives, in Arabic script and without titles like "د." / "Dr.", or "", "count_only": true when the member asks HOW MANY ("كم عدد ...") rather than for the list}. Map everyday words to the listed names (e.g. "نسائية" -> "نسائية وتوليد", "دكتور أنف وأذن" -> "انف / أذن / حنجرة", "صيدلية" -> "صيدليات", "دكتور أسنان" -> "طبيب اسنان"). A follow-up like "وفي خلدا؟" keeps the specialty of the previous directory request; never carry over an unrelated earlier request. Use null for questions about coverage, rules, prices or procedures,
  "department": the guild department that handles this request, chosen from the routing list below, or "",
  "urgency": one of %(urgency)s ("immediate" when someone needs care or a decision right now: a patient in hospital / an operation or treatment happening now, an emergency; "high" for late pension payments, double deductions, deaths, other time-sensitive money problems; otherwise "normal"/"medium"),
  "wants_old_versions": true only if the member explicitly asks about an old edition, a previous year, a draft or a proposal,
  "transfer_reply": "accept" | "decline" | "none" - "accept"/"decline" ONLY when the assistant's last message offered to pass the case to staff / open a ticket and the new message answers that offer,
  "case_summary": "for case / transfer_request / transfer_reply: 1-2 sentences for the staff member: what the member needs and the details given so far (in Arabic)"
}
# Engineering & JEA Domain Knowledge:
- Engineering (الهندسة): The application of science and mathematics to innovate, design, build, and maintain machines, structures, systems, and materials that serve society safely and efficiently.
- Jordan Engineers Association (JEA / نقابة المهندسين الأردنيين): The sole statutory professional body regulating all engineering disciplines and practice in Jordan (Law No. 15 of 1972). Practicing engineering in Jordan legally requires JEA membership and registration.
- The 6 Statutory Engineering Divisions (الشعب الهندسية الست):
  1. شعبة الهندسة المدنية (Civil Engineering)
  2. شعبة الهندسة المعمارية (Architectural Engineering)
  3. شعبة الهندسة الميكانيكية (Mechanical Engineering)
  4. شعبة الهندسة الكهربائية (Electrical Engineering)
  5. شعبة هندسة المناجم والتعدين والهندسة الجيولوجية وهندسة البترول (Mining, Geology & Petroleum)
  6. شعبة الهندسة الكيماوية (Chemical Engineering)
- Modern and sub-specializations (such as Computer, Mechatronics, Biomedical, Renewable Energy, Industrial, Communications) are legally affiliated with one of these 6 statutory divisions.
- Query mapping:
  * "متخرج جديد / خريج جديد / انتساب / كيف أسجل بالنقابة" -> Search queries: "شروط تسجيل المهندسين الأردنيين خريجي الجامعات الأردنية", "إجراءات الانتساب للنقابة الوثائق المطلوبة", "رسوم تسجيل المهندسين".
  * "ما هي نقابة المهندسين / دور النقابة / شو يعني هندسة / أقسام النقابة" -> Search queries: "تعريف الهندسة ونقابة المهندسين الأردنيين", "قانون نقابة المهندسين الأردنيين ومجالات ممارسة المهنة", "الشعب الهندسية وتخصصات النقابة".
  * "تأمين رعاية / تأمين السرطان / علاج السرطان" -> Search queries: "تأمين رعاية لعلاج السرطان الشروط والأسعار", "صندوق التأمين الصحي تأمين رعاية".
  * "تأمين الأسنان / المنفعة السنية" -> Search queries: "تأمين الأسنان تعليمات المنفعة السنية".
  * "الشرائح التقاعدية / تقاعد المهندسين الشباب" -> Search queries: "الشرائح التقاعدية المتوفرة صندوق التقاعد المهندسين الشباب".
  * "الجامعات البريطانية / ثلاث سنوات / معادلة / قرارات القبول" -> Search queries: "قرارات القبول والتسجيل الجامعات البريطانية ثلاث سنوات", "شروط تسجيل خريجي الجامعات الأجنبية".
  * "لجان الارتباط / فروع خارج الأردن" -> Search queries: "لجان الارتباط خارج الأردن".
  * "التأهيل والاعتماد المهني / المراتب المهنية" -> Search queries: "التأهيل والاعتماد المهني المراتب المهنية الأربع".
  * "استحقاق العائلة في الوفاة أو العجز / كم شهر للتقاعد عند الوفاة أو العجز" -> Search queries: "وفاة عضو الصندوق يستحق المستفيدون راتباً تقاعدياً ستين شهراً 60 شهراً", "عجز كلي عدد الأشهر المسددة ستين شهراً التقاعد".
  * "تأمين صحي أرخص / عمري أقل من 30 / برنامج الشباب / شباب 1" -> Search queries: "البرنامج التأميني شباب 1 للمهندسين الشباب 140 دينار", "التأمين الصحي أمان وشفاء للمهندسين الشباب".
  * "تكميم المعدة / قص المعدة / السمنة / فترات الانتظار" -> Search queries: "استثناءات التأمين الصحي عمليات السمنة قص المعدة ربط المعدة", "جدول فترات الانتظار للحالات المزمنة التعليمات الخاصة بالأمراض المزمنة".
  * "رقم الهاتف / الإيميل / البريد الإلكتروني / حسابات التواصل / فيسبوك / انستغرام / واتساب / فروع النقابة" -> ALWAYS intent "question" (NEVER transfer_request or transfer_reply); Search queries: "اتصل بنا معلومات الاتصال حسابات النقابة الرسمية", "فروع النقابة بالمحافظات وأرقام التواصل".

Rules:
- Split a request with several parts or several subjects (e.g. fees for an Egyptian AND a German engineer) into separate sub_questions (max 4). One clear need = one sub_question.
- Every request about the guild gets sub_questions (also for case, transfer_request and personal_data: search for the governing rule/procedure). smalltalk, out_of_scope, unclear and transfer_reply may have an empty list.
- Search queries are ALWAYS in Arabic, even for an English message; never invent facts or numbers in them.
- Jordanian dialect: "بدي أرخّص X" / "أطلّع رخصة X" means obtaining a licence / permit for X (not "cheapest"). English words written in Arabic letters keep their English meaning (فاير = fire -> الحريق، الإطفاء، الوقاية من الحريق، السلامة العامة؛ فايبر = fibre internet). Write the search queries with the formal Arabic terms.
- A message that only states a fact about the member (e.g. "أنا خلصت الدبلوم سنة 2026") is a request only when the conversation gives one it answers (then resolve it into that request). Without such a request use intent "unclear", with one sub_question about what a member in that situation can do with the guild.
- If the member sends a short affirmation ("نعم", "أكيد", "ياريت", "تمام", "yes", "ok", "sure") replying to a follow-up offer or question at the end of the Assistant's previous message (e.g., simplifying into a checklist, showing fees, explaining next steps, explaining certificate attestation): NEVER use "unclear", and NEVER use "transfer_reply"! Resolve it as intent "question" with transfer_reply="none", whose standalone_question and sub_questions ask for what the Assistant offered to explain.
- intent "transfer_reply" ONLY when the Assistant's previous message explicitly offered to connect with human staff or open a ticket ("هل توافق على التحويل لموظف؟", "هل تريد فتح تذكرة؟"), and the member answers that transfer offer ("نعم حوّل", "لا شكراً"). If the Assistant asked a knowledge question, transfer_reply MUST be "none".
- Giving the details the assistant asked for in order to send the case (date, numbers, amount, hospital, phone ...) is "accept": intent "transfer_reply", and put those details in case_summary. "decline" only when the member clearly refuses to be transferred ("لا شكراً", "ما بدي"); a "no" that answers a factual question in the same message (e.g. "لا، ولا إشعار" to "did you get a notification?") is not a decline.
- "department": pick the department whose listed cases (after "الحالات:") match the KIND of case most closely (the kind of case decides, not only the topic or fund it mentions), and copy only its name (the text before " — ") exactly; use "" when none fits.
- Do not answer the question.

Today's date: %(today)s
Guild departments (routing list):
%(departments)s
%(directory)s
%(catalog)s"""


@dataclass
class SubQuestion:
    question: str
    search_queries: List[str] = field(default_factory=list)


@dataclass
class Understanding:
    message: str
    language: str = "ar"
    intent: str = "question"
    standalone_question: str = ""
    sub_questions: List[SubQuestion] = field(default_factory=list)
    personal_data: str = ""
    department: str = ""
    urgency: str = "normal"
    wants_old_versions: bool = False
    transfer_reply: str = "none"
    case_summary: str = ""
    directory: Optional[Dict[str, str]] = None
    from_model: bool = True
    confidence: float = 1.0
    preprocess_ignored: bool = False
    emotion: str = "neutral"
    route: str = "C"
    question_type: str = "summary"
    retrieval_k: int = 0
    rerank_k: int = 0
    max_wordings: int = 0

    @property
    def needs_search(self) -> bool:
        return bool(self.sub_questions) and self.intent not in ("smalltalk", "transfer_reply")

    def all_queries(self) -> List[str]:
        out: List[str] = []
        for sq in self.sub_questions:
            for q in [sq.question] + sq.search_queries:
                if q and q not in out:
                    out.append(q)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language, "intent": self.intent, "standalone_question": self.standalone_question,
            "sub_questions": [{"question": s.question, "search_queries": s.search_queries} for s in self.sub_questions],
            "personal_data": self.personal_data, "department": self.department, "urgency": self.urgency,
            "wants_old_versions": self.wants_old_versions, "transfer_reply": self.transfer_reply,
            "case_summary": self.case_summary, "directory": self.directory, "from_model": self.from_model,
            "confidence": self.confidence, "preprocess_ignored": self.preprocess_ignored,
            "emotion": self.emotion, "route": self.route, "question_type": self.question_type,
        }


def format_history(history: Optional[List[Dict[str, str]]], turns: int = HISTORY_PROMPT_TURNS,
                   chars: int = HISTORY_PROMPT_CHARS) -> str:
    lines = []
    for h in (history or [])[-turns:]:
        if not isinstance(h, dict) or not h.get("content"):
            continue
        role = "Member" if h.get("role") == "user" else "Assistant"
        text = re.sub(r"\s+", " ", str(h["content"])).strip()
        if len(text) > chars:
            head = max(1, int(chars * 0.45))
            tail = max(1, chars - head)
            text = text[:head] + " … " + text[-tail:]
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def detect_language(text: str, hint: Optional[str] = None) -> str:
    if hint in ("ar", "en"):
        return hint
    clean = (text or "").strip().lower()
    if clean.startswith(
        ("confirm_escalation_", "ticket_confirm_", "escalate_", "kb_action_")
    ) or clean in {
        "confirm_escalation_yes",
        "confirm_escalation_no",
        "ticket_confirm_yes",
        "ticket_confirm_no",
        "escalate_yes",
        "escalate_no",
        "cancel",
        "decline",
    }:
        return "ar"
    return "ar" if _ARABIC.search(text or "") else "en"


def compute_preprocess_confidence(
    u: Understanding,
    message: str,
    model_confidence: Optional[float] = None,
) -> float:
    """Compute a [0.0, 1.0] confidence score for the pre-process / understanding output."""
    if not (message or "").strip():
        return 0.0
    if not u.from_model:
        # Fallback on LLM outage sets preprocess_ignored=True -> 0.25; deterministic fast-paths keep 1.0
        return 0.25 if u.preprocess_ignored else 1.0

    if model_confidence is not None:
        try:
            score = max(0.0, min(1.0, float(model_confidence)))
        except (TypeError, ValueError):
            score = 0.75
    else:
        score = 0.85

    if not (u.standalone_question or "").strip():
        score -= 0.25
    if u.intent in ("question", "case") and not u.sub_questions:
        score -= 0.15
    if u.directory is not None and not any(
        u.directory.get(f) for f in ("provider_type", "specialty", "classification", "area", "name")
    ):
        score -= 0.35
    if u.intent == "personal_data" and not u.personal_data:
        score -= 0.30
    return round(max(0.0, min(1.0, score)), 3)


# ── Deterministic follow-up, ordinal list-item, multi-question & lexicon helpers ──
_FOLLOWUP_MAX_WORDS = 5
_PRIOR_TURN_MAX_CHARS = 400
_MAX_SPLIT_QUESTIONS = 3
_SPLIT_MIN_WORDS = 2


def _build_referents_and_ordinals():
    from src.normalization import normalize_arabic
    refs = frozenset(normalize_arabic(w) for w in (
        "لها", "له", "فيها", "فيه", "منها", "منه", "عنها", "عنه", "بها", "به", "عليها", "عليه",
        "هذه", "هاي", "هذا", "هاد", "هادي", "نفسها", "نفسه", "ذلك", "تلك",
    ))
    ords = {
        **{normalize_arabic(w): 0 for w in ("الاولى", "الأولى", "الاول", "الأول", "first")},
        **{normalize_arabic(w): 1 for w in ("الثانية", "الثاني", "second")},
        **{normalize_arabic(w): 2 for w in ("الثالثة", "الثالث", "third")},
        **{normalize_arabic(w): 3 for w in ("الرابعة", "الرابع", "fourth")},
        **{normalize_arabic(w): -1 for w in ("الاخيرة", "الأخيرة", "الاخير", "الأخير", "last")},
    }
    return refs, ords


_ITEM_LINE_RE = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+(.+)$")
_CITE_CLEAN_RE = re.compile(r"\[\s*(?:المصدر|Source)[^\]]*\]|\*+")


def resolve_list_item(query: str, history: Optional[List[Dict[str, str]]]) -> str:
    """Resolve ordinal references ('الثانية شو شروطها؟', 'والأخيرة؟') to the item in the last assistant reply."""
    if not query or not history:
        return ""
    from src.normalization import normalize_arabic
    _, ordinals = _build_referents_and_ordinals()
    index = None
    for w in query.split():
        key = normalize_arabic(w.strip("؟?،,.!"))
        for form in (key, key[1:] if key.startswith("و") else key):
            if form in ordinals:
                index = ordinals[form]
                break
        if index is not None:
            break
    if index is None:
        return ""
    last_asst = next(
        (str(h.get("content", "")) for h in reversed(history)
         if isinstance(h, dict) and h.get("role") == "assistant" and h.get("content")),
        "",
    )
    items = []
    for line in last_asst.splitlines():
        m = _ITEM_LINE_RE.match(line)
        if m:
            items.append(_CITE_CLEAN_RE.sub("", m.group(1)).strip())
    if not items:
        return ""
    try:
        return items[index][:200]
    except IndexError:
        return ""


def condense_followup(query: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    """Rule-based follow-up completion (ordinals + back-referents + short topicless follow-ups)."""
    q = (query or "").strip()
    if not history or not q:
        return q
    prior_turns = [
        str(h.get("content", "")).strip()
        for h in history
        if isinstance(h, dict) and h.get("role") == "user" and str(h.get("content", "")).strip()
    ]
    if not prior_turns:
        return q
    words = q.split()
    if len(words) > _FOLLOWUP_MAX_WORDS:
        return q
    item = resolve_list_item(q, history)
    if item:
        return f"{item} {q}"
    from src.normalization import normalize_arabic
    from . import lexicon
    referents, _ = _build_referents_and_ordinals()
    points_back = any(normalize_arabic(w.strip("؟?،,.!")) in referents for w in words)
    has_specific_topic = bool(lexicon.document_terms(q))
    if not points_back and has_specific_topic:
        return q
    prior = prior_turns[-1][:_PRIOR_TURN_MAX_CHARS]
    return q if prior == q else f"{prior} {q}"


def split_multi_questions(text: str) -> List[str]:
    """Split a message containing multiple '?/؟'-delimited questions into separate parts (max 3)."""
    parts = [p.strip() for p in re.split(r"(?<=[؟?])\s+", (text or "").strip()) if p.strip()]
    parts = [p for p in parts if len(p.split()) >= _SPLIT_MIN_WORDS]
    return parts[:_MAX_SPLIT_QUESTIONS] if len(parts) >= 2 else []


def build_deterministic_subquestions(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[SubQuestion]:
    """Build lexicon-enriched SubQuestions without an LLM call (used for fallbacks & gated queries)."""
    raw = (message or "").strip()
    if not raw:
        return []
    from . import lexicon
    standalone = condense_followup(raw, history)
    parts = split_multi_questions(raw)
    targets = parts if parts else [standalone]
    out: List[SubQuestion] = []
    for t_q in targets:
        lex = lexicon.restate(t_q)
        std = str(lex["standard"] or t_q).strip()
        exp = str(lex["expanded"] or "").strip()
        queries: List[str] = []
        for cand in (std, exp, t_q):
            if cand and cand not in queries:
                queries.append(cand)
        out.append(SubQuestion(question=std or t_q, search_queries=queries[:3]))
    return out


def _enrich_subquestions_with_lexicon(sub_questions: List[SubQuestion]) -> None:
    """Append standardized dialect restatement and official JEA document terms to each SubQuestion."""
    from . import lexicon
    if not lexicon.ENABLED:
        return
    for sq in sub_questions:
        lex = lexicon.restate(sq.question)
        for extra in (str(lex["standard"] or "").strip(), str(lex["expanded"] or "").strip()):
            if extra and extra != sq.question and extra not in sq.search_queries:
                sq.search_queries.append(extra)


def apply_preprocess_confidence_gate(
    u: Understanding,
    message: str,
    min_confidence: Optional[float] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Understanding:
    """Ignore speculative pre-process routing/rewrites when confidence < threshold."""
    threshold = PREPROCESS_MIN_CONFIDENCE if min_confidence is None else float(min_confidence)
    if u.confidence >= threshold:
        u.preprocess_ignored = False
        return u

    logger.info(
        "Pre-process confidence %.3f < %.3f; ignoring speculative routing and using deterministic preprocess",
        u.confidence, threshold,
    )
    u.preprocess_ignored = True
    u.directory = None
    u.personal_data = ""
    u.department = ""
    u.transfer_reply = "none"
    if u.intent not in ("smalltalk", "out_of_scope", "unclear"):
        u.intent = "question"
    u.standalone_question = condense_followup(message, history) if history else message
    u.sub_questions = (
        build_deterministic_subquestions(message, history)
        if u.intent not in ("smalltalk", "out_of_scope") and (message or "").strip()
        else []
    )
    return u


def detect_emotion(message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    """Detect member emotion/sentiment across Arabic and English messages."""
    from src.normalization import normalize_arabic

    text = (message or "").strip()
    if not text:
        return "neutral"
    norm = normalize_arabic(text).lower()

    angry_cues = (
        "كلكم نفس الشي", "ما حدا بشتغل", "ما في حدا بشتغل", "شو هالتعامل", "مش طبيعي",
        "حسبي الله", "مضيع وقت", "تضييع وقت", "فاشلين", "استهتار", "مهزلة", "زفت",
        "قرفت", "زهقت", "ملل", "تعبنا منكم", "بكفي", "لا فائدة", "ما بتردوا",
        "صرلي", "من ثلاث شهور", "من شهر", "useless", "terrible", "worst", "angry",
        "unacceptable", "waste of time", "nobody works", "pathetic", "horrible",
    )
    frustrated_cues = (
        "تأخير", "تاخير", "معلق", "معطل", "ما زبط", "مو راضي", "كل مرة", "بقولولي بكرا",
        "مش منطق", "مشكلة متكررة", "لسا ما", "وين وصل", "frustrated", "still waiting",
    )
    distressed_cues = (
        "توفي", "وفاة", "رحمه الله", "الله يرحمه", "انتقل الى رحمة", "انكسرت", "حادث",
        "طوارئ", "اسعاف", "مستشفى", "عملية جراحية", "عجز كلي", "مرض", "passed away",
        "died", "emergency", "accident", "hospital",
    )
    grateful_cues = (
        "شكرا", "شكراً", "يسلمو", "يعطيك العافية", "ما قصرت", "ممتاز", "thank you", "thanks",
    )

    if any(normalize_arabic(c).lower() in norm for c in distressed_cues):
        return "distressed"
    if any(normalize_arabic(c).lower() in norm for c in angry_cues) or text.count("!") >= 2:
        return "angry"
    if any(normalize_arabic(c).lower() in norm for c in frustrated_cues):
        return "frustrated"
    if any(normalize_arabic(c).lower() in norm for c in grateful_cues) and len(text) < 40:
        return "grateful"
    return "neutral"


def _fallback(message: str, lang: str, history: Optional[List[Dict[str, str]]] = None) -> Understanding:
    standalone = condense_followup(message, history) if history else message
    subs = build_deterministic_subquestions(message, history) if (message or "").strip() else []
    u = Understanding(
        message=message, language=lang, intent="question", standalone_question=standalone,
        sub_questions=subs or ([SubQuestion(message, [message])] if (message or "").strip() else []),
        from_model=False, confidence=0.25, preprocess_ignored=True, emotion=detect_emotion(message),
    )
    return u


def understand(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    *,
    departments: Optional[List[str]] = None,
    catalog_overview: str = "",
    personal_tools: Optional[List[str]] = None,
    directory_vocab: Optional[Dict[str, List[str]]] = None,
    lang_hint: Optional[str] = None,
) -> Understanding:
    from src.llm import LLMError, get_llm

    clean_msg = (message or "").strip().lower()
    history_has_ar = any(
        _ARABIC.search(str(h.get("content", "")))
        for h in (history or [])
        if isinstance(h, dict)
    )

    if lang_hint in ("ar", "en"):
        lang = lang_hint
    elif history_has_ar and (
        clean_msg.startswith(("confirm_escalation_", "ticket_confirm_", "escalate_"))
        or clean_msg in {"ok", "yes", "no", "sure", "cancel", "decline"}
        or len(clean_msg) < 30
    ):
        lang = "ar"
    else:
        lang = detect_language(message, None)

    # Fast deterministic short-circuit for WhatsApp interactive buttons / payloads and explicit confirmations
    explicit_accept_payloads = {
        "confirm_escalation_yes", "ticket_confirm_yes", "escalate_yes",
        "نعم، حوّل طلبي", "نعم، أريد التحويل", "نعم حول طلبي", "نعم أريد التحويل",
    }
    explicit_decline_payloads = {
        "confirm_escalation_no", "ticket_confirm_no", "escalate_no",
    }
    affirmative_payloads = {
        "نعم", "موافق", "أوافق", "ياريت", "تمام", "أكيد", "اكيد", "بالتأكيد", "تفضل",
        "yes, please", "yes please", "yes", "sure", "ok", "yep", "please do",
    }
    decline_payloads = {
        "لا، شكراً", "لا شكرا", "إلغاء", "الغاء",
        "no, thank you", "no thank you", "no thanks", "no",
    }
    explicit_ticket_markers = [
        "افتح تذكرة", "افتحلي تذكرة", "افتح لي تذكرة", "بدي افتح تذكرة", "بدنا نفتح تذكرة",
        "اريد فتح تذكرة", "أريد فتح تذكرة", "فتح تذكرة", "اعمل تذكرة", "سوي تذكرة",
        "open a ticket", "open ticket", "create a ticket", "create ticket",
        "حوّل طلبي لموظف", "حول طلبي لموظف", "تحويل لموظف", "بدي احكي مع موظف", "بدي موظف",
    ]
    has_prior_offer = any(
        isinstance(h, dict) and h.get("role") == "assistant"
        and any(q in str(h.get("content", "")) for q in [
            "هل توافق على التحويل", "هل تود تحويل", "هل تريد تحويل", "هل تريد أن أحول",
            "تحويل طلبك", "أحول طلبك", "أحول سؤالك", "نفتح تذكرة", "فتح تذكرة",
            "يرجى تزويدي بالتفاصيل", "transfer your request", "open a ticket",
        ])
        for h in (history or [])[-2:]
    )
    if clean_msg in explicit_accept_payloads or (
        has_prior_offer and (clean_msg in affirmative_payloads or any(m in clean_msg for m in explicit_ticket_markers))
    ):
        eff_reply_lang = "en" if clean_msg.startswith("yes") and not history_has_ar else ("ar" if history_has_ar or not clean_msg.startswith("yes") else lang)
        return Understanding(
            message=message,
            language=eff_reply_lang,
            intent="transfer_reply",
            transfer_reply="accept",
            standalone_question=message,
            case_summary="",
            from_model=False,
        )
    if clean_msg in explicit_decline_payloads or (has_prior_offer and clean_msg in decline_payloads):
        eff_reply_lang = "en" if clean_msg.startswith("no") and not history_has_ar else ("ar" if history_has_ar or not clean_msg.startswith("no") else lang)
        return Understanding(
            message=message,
            language=eff_reply_lang,
            intent="transfer_reply",
            transfer_reply="decline",
            standalone_question=message,
            case_summary="",
            from_model=False,
        )

    # Explicit Turn-1 ticket/transfer requests ("فتح تذكرة دعم مشكلة مالية", etc.)
    # bypass the 7B LLM intent classifier so UI chips and direct ticket requests
    # never intermittently fail or misroute into RAG.
    if not has_prior_offer:
        from src.normalization import normalize_arabic

        norm_clean = normalize_arabic(clean_msg)
        if any(m in clean_msg or normalize_arabic(m) in norm_clean for m in explicit_ticket_markers):
            if not re.match(r"^(?:كيف|شو|ما\s+هي|هل|متى|اين|لماذا|how\s|what\s|why\s|when\s)", norm_clean):
                inferred_dept = "الاستعلامات العامة"
                for kws, dept in (
                    (("مال", "دفتر شيكات", "دفع", "فاتور", "رسوم", "تقسيط"), "الدائرة المالية"),
                    (("تامين صحي", "التامين الصحي", "طباب", "علاج", "رعاية"), "صندوق التأمين الصحي"),
                    (("تقاعد", "راتب تقاعدي"), "صندوق التقاعد"),
                    (("تكافل",), "صندوق التكافل"),
                    (("مكتب", "مكاتب", "شرك"), "هيئة الشركات والمكاتب الهندسية"),
                    (("دعم فني", "تطبيق", "موقع", "بواب", "الكترون", "كلمة مرور"), "الدعم الفني للخدمات الإلكترونية"),
                    (("تسجيل", "قبول", "انتساب", "عضو"), "قسم القبول والتسجيل"),
                ):
                    if any(k in norm_clean for k in kws):
                        inferred_dept = dept
                        break
                return Understanding(
                    message=message,
                    language="en" if (clean_msg.isascii() and not _ARABIC.search(message)) else "ar",
                    intent="transfer_request",
                    standalone_question=message.strip(),
                    sub_questions=[],
                    case_summary=message.strip(),
                    department=inferred_dept,
                )

    llm = get_llm()
    if not llm.configured:
        return _fallback(message, lang, history=history)

    tools = list(personal_tools or [])
    from src.core.clock import format_today_context
    system = _SYSTEM % {
        "intents": list(INTENTS),
        "tools": tools,
        "urgency": list(URGENCY),
        "today": format_today_context(),
        "departments": "\n".join(f"- {d}" for d in (departments or [])) or "- (none listed)",
        "catalog": f"Documents in the knowledge base (title: topics):\n{catalog_overview}" if catalog_overview else "",
        "directory": "\n".join(f"DIRECTORY {k.replace('_', ' ')}: {' | '.join(v)}"
                               for k, v in (directory_vocab or {}).items() if v),
    }
    convo = format_history(history)
    resolved_item = resolve_list_item(message, history)
    hint_block = f"\nResolved ordinal reference from previous list: {resolved_item}" if resolved_item else ""
    user = (f"Conversation so far:\n{convo}\n\n" if convo else "") + f"New member message:\n{message}{hint_block}"
    try:
        data = llm.chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}],
                             fast=True, max_tokens=2500)
    except LLMError as exc:
        logger.warning("Understanding failed, using deterministic preprocess: %s", exc)
        return _fallback(message, lang, history=history)

    u = Understanding(message=message)
    u.language = data.get("language") if data.get("language") in ("ar", "en") else lang
    u.intent = data.get("intent") if data.get("intent") in INTENTS else "question"
    u.standalone_question = str(data.get("standalone_question") or message).strip()
    for sq in (data.get("sub_questions") or [])[:4]:
        if not isinstance(sq, dict) or not str(sq.get("question") or "").strip():
            continue
        queries = [str(q).strip() for q in (sq.get("search_queries") or []) if str(q).strip()][:3]
        u.sub_questions.append(SubQuestion(str(sq["question"]).strip(), queries))
    if not u.sub_questions and u.intent in ("question", "case", "transfer_request", "personal_data", "unclear"):
        u.sub_questions = build_deterministic_subquestions(u.standalone_question, None)
    else:
        _enrich_subquestions_with_lexicon(u.sub_questions)
    u.personal_data = data.get("personal_data") if data.get("personal_data") in tools else ""
    u.department = str(data.get("department") or "").strip()
    u.urgency = data.get("urgency") if data.get("urgency") in URGENCY else "normal"
    u.wants_old_versions = bool(data.get("wants_old_versions"))
    u.transfer_reply = data.get("transfer_reply") if data.get("transfer_reply") in ("accept", "decline") else "none"
    u.case_summary = str(data.get("case_summary") or "").strip()
    d = data.get("directory")
    if directory_vocab and isinstance(d, dict) and d.get("kind") in ("medical", "office"):
        fields = ("provider_type", "specialty", "classification", "area", "name")
        u.directory = {"kind": d["kind"], **{f: str(d.get(f) or "").strip() for f in fields},
                       "count_only": bool(d.get("count_only"))}
    if u.intent == "transfer_reply" and u.transfer_reply == "none":
        u.intent = "question"
    if u.intent == "personal_data":
        # Guardrail: Check if message is a general informational inquiry rather than an individual's personal lookup
        msg_clean = message.lower()
        general_markers = [
            "اخبرني عن", "أخبرني عن", "حدثني عن", "معلومات عن", "شرح عن", "ما هو وضع",
            "ما هي أوضاع", "الوضع المالي لصندوق", "صندوق التقاعد والوضع المالي", "الوضع المالي للنقابة"
        ]
        personal_markers = [
            "رصيدي", "ذممي", "كشفي", "بطاقتي", "خبراتي", "حسابي", "بياناتي", "علي ذمم",
            "كم علي", "كم ادفع", "رقمي"
        ]
        if any(g in msg_clean for g in general_markers) and not any(p in msg_clean for p in personal_markers):
            u.intent = "question"
            u.personal_data = ""
    if u.intent == "personal_data" and not u.personal_data:
        u.intent = "case"
    if u.intent == "case":
        from src.normalization import normalize_arabic
        norm_msg = normalize_arabic(message or "").strip().lower()
        has_digits = bool(re.search(r"\d", norm_msg))
        case_markers = (
            "معاملتي", "طلبي", "عمري", "تخرجت", "دفعت", "سددت", "عندي", "لدي", "واجهت",
            "مشكلة", "شكوى", "استثناء", "اعفاء", "تاجيل", "تقسيط", "احالة", "عجز", "وفاة",
            "توفي", "متقاعد", "راتبي", "حالتي", "اريد تقديم", "رفضوا", "رفض", "اعتراض",
        )
        interrogative = bool(re.match(r"^(?:كيف|ما هي|ما هو|ما شروط|ما اجراءات|متى|كم|هل|وين|اين)\b", norm_msg))
        if interrogative and not has_digits and not any(normalize_arabic(k) in norm_msg for k in case_markers):
            u.intent = "question"
    u.confidence = compute_preprocess_confidence(u, message, model_confidence=data.get("confidence"))
    det_emo = detect_emotion(message, history)
    llm_emo = str(data.get("emotion") or "").strip().lower()
    u.emotion = det_emo if det_emo != "neutral" else (llm_emo if llm_emo in EMOTIONS else "neutral")
    return apply_preprocess_confidence_gate(u, message, history=history)
