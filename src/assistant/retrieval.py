"""Evidence gathering: per-sub-question hybrid search + rerank, plus matching flows."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.config import FLOW_EXAMPLES_K, MAX_CONTEXT_CHARS, RERANK_TOP_K, RETRIEVAL_TOP_K

from .flows import Flow, FlowLibrary, get_flow_library
from .understanding import Understanding

logger = logging.getLogger("assistant.retrieval")

_ARABIC = re.compile(r"[\u0600-\u06FF]")
# A parent passage longer than this is replaced by its child chunk in the prompt.
_MAX_PASSAGE_CHARS = 4800
# Context kept for published website answers (they take precedence over documents).
_WEBSITE_CHARS = 6000
_FUND_TOPICS = (
    ("صندوق التقاعد", ("تقاعد", "تقاعدي", "تقاعدية")),
    ("صندوق التكافل الاجتماعي", ("تكافل", "تكافلي", "تكافلية")),
    ("صندوق التأمين الصحي", ("التامين الصحي", "تامين صحي")),
    ("صندوق التأمين الاجتماعي", ("التامين الاجتماعي", "تامين اجتماعي")),
    ("صندوق المسؤولية الاجتماعية", ("المسؤوليه الاجتماعيه", "مسؤوليه اجتماعيه")),
)


def _target_fund(text: str) -> str:
    """Return the fund name if the query specifically targets one guild fund, else ''."""
    from src.normalization import normalize_arabic

    norm = normalize_arabic(text or "").lower()
    hits = [name for name, kws in _FUND_TOPICS if any(k in norm for k in kws)]
    return hits[0] if len(hits) == 1 else ""


def _is_wrong_fund_text(target_fund: str, text: str) -> bool:
    """True when ``text`` discusses another guild fund without mentioning ``target_fund``."""
    if not target_fund or not text:
        return False
    from src.normalization import normalize_arabic

    norm = normalize_arabic(text).lower()
    target_kws = next((kws for name, kws in _FUND_TOPICS if name == target_fund), ())
    if any(k in norm for k in target_kws):
        return False
    return any(
        any(k in norm for k in kws)
        for name, kws in _FUND_TOPICS
        if name != target_fund
    )


def _passage(parent: str, child: str, limit: int = _MAX_PASSAGE_CHARS) -> str:
    """The parent section, or a window of it centred on the matched child when it is too long."""
    if not parent or len(parent) <= limit:
        return parent or child
    pos = parent.find(child[:200]) if child else -1
    if pos < 0:
        return child or parent[:limit]
    extra = max(0, limit - len(child))
    start = max(0, pos - extra // 2)
    end = min(len(parent), start + limit)
    start = max(0, end - limit)
    # Cut on line boundaries so no sentence or table row is split.
    if start > 0:
        nl = parent.find("\n", start)
        start = nl + 1 if 0 <= nl < pos else start
    if end < len(parent):
        nl = parent.rfind("\n", pos + len(child), end)
        end = nl if nl > pos else end
    return parent[start:end].strip()


@dataclass
class Evidence:
    n: int
    kind: str                 # "official" | "website" (published scenario answer)
    title: str
    text: str
    source_id: str = ""
    file_name: str = ""
    chunk_id: str = ""
    section: str = ""
    page: int = 0
    status: str = "current"
    year: Optional[int] = None
    relevance: float = 0.0
    sub_question: int = 0
    flow_code: str = ""

    def header(self) -> str:
        bits = [self.title]
        if self.section and self.section not in self.title:
            bits.append(self.section)
        if self.page:
            bits.append(f"ص {self.page}")
        if self.kind == "website":
            bits.append("محتوى منشور على موقع النقابة (من دليل سيناريوهات المساعد)")
        elif self.status != "current":
            bits.append({"superseded": "نسخة قديمة حلت محلها نسخة أحدث",
                         "draft": "مسودة / مشروع غير نافذ"}.get(self.status, self.status))
        return " | ".join(bits)

    def to_source(self) -> Dict[str, Any]:
        """Citation card shape used by the API (see ``citations.build_citations``)."""
        return {
            "chunk_id": self.chunk_id or self.flow_code, "source_id": self.source_id or self.flow_code,
            "file_name": self.file_name, "doc_title": self.title, "title": self.title,
            "text": self.text, "parent_text": self.text, "section": self.section, "page": self.page,
            "status": self.status, "final_score": self.relevance, "kind": self.kind,
        }


@dataclass
class EvidencePack:
    evidence: List[Evidence] = field(default_factory=list)
    examples: List[Flow] = field(default_factory=list)
    best_relevance: float = 0.0

    def by_number(self, n: int) -> Optional[Evidence]:
        return next((e for e in self.evidence if e.n == n), None)


def expand_health_insurance_queries(text: str) -> List[str]:
    """Expand healthcare insurance queries to match official brochure terminology and tables."""
    if not text:
        return []
    expansions = []

    # 1. Age bracket expansion
    age_m = re.search(r"\b(?:عمر|عمره|عمرها|سن|سنة|عام|عاما)\s*(\d{1,2})\b", text) or re.search(r"\b(\d{1,2})\s*(?:سنة|سنوات|عام|عاما)\b", text)
    bracket = ""
    if age_m:
        try:
            age = int(age_m.group(1))
            if age < 17:
                bracket = "أقل من 17"
            elif 17 <= age < 30:
                bracket = "من 17 إلى أقل من 30"
            elif 30 <= age < 35:
                bracket = "من 30 إلى أقل من 35"
            elif 35 <= age < 40:
                bracket = "من 35 إلى أقل من 40"
            elif 40 <= age < 50:
                bracket = "من 40 إلى أقل من 50"
            elif 50 <= age < 60:
                bracket = "من 50 إلى أقل من 60"
            elif 60 <= age < 65:
                bracket = "من 60 إلى أقل من 65"
            elif 65 <= age < 70:
                bracket = "من 65 إلى أقل من 70"
            else:
                bracket = "من 70 فما فوق"
        except ValueError:
            pass

    from src.normalization import normalize_arabic

    norm = normalize_arabic(text)
    explicit_other_insurance = ("تامين اجتماعي" in norm or "التامين الاجتماعي" in norm)
    is_health = any(w in norm for w in (
        "تامين صحي", "التامين الصحي", "امان", "شفاء", "مستشفى", "عيادات", "والدين",
        "صحي", "طبي", "علاج", "مزمن", "مزمنة", "شبكة طبية", "الشبكة الطبية",
        "منفعة سنية", "المنفعة السنية", "تامين الاسنان", "تامين رعاية", "رعاية",
        "حمل", "ولادة", "تكميم", "معالجة", "منتفع", "دفتر عائلة",
        "الدرجة الخاصة", "الدرجة الاولى", "الدرجة الثانية", "درجة خاصة", "درجة اولى", "درجة ثانية",
    )) or (("تامين" in norm) and not explicit_other_insurance and not any(w in norm for w in ("تقاعد", "تكافل")))
    if not is_health:
        return []

    is_inside_outside = any(w in text for w in ("داخل وخارج", "شامل", "امان", "أمان", "عيادات", "أدوية", "ادوية"))
    is_inpatient_only = any(w in text for w in ("داخل المستشفى فقط", "شفاء", "اقامة فقط", "إقامة فقط"))
    is_parents = any(w in text for w in ("والدين", "الوالدين", "والدي", "ابوي", "امي", "الأب", "الأم"))
    is_general_programs = (any(w in text for w in ("برامج", "برنامج", "انواع", "أنواع")) and any(w in text for w in ("تأمين", "تامين", "صحي"))) or any(p in text for p in ("برامج التأمين", "برامج التامين"))

    if is_general_programs:
        expansions.append("برامج التأمين الصحي المتاحة أمان وشفاء والمهندسين الشباب وبوليصة الوالدين")
        expansions.append("برنامج تأمين صحي للمهندسين وعائلاتهم أمان وشفاء")

    if is_inside_outside or (not is_inpatient_only and is_health):
        q = "الاقساط التأمينية للبرنامج الأول امان داخل وخارج المستشفى"
        if bracket:
            q += f" {bracket}"
        expansions.append(q)
        if bracket:
            expansions.append(f"برامج المهندسين وعائلاتهم أمان {bracket} الدرجة الأولى الخاصة 2026")

    if is_inpatient_only or is_health:
        q = "الاقساط التأمينية للبرنامج الثاني شفاء داخل المستشفى فقط"
        if bracket:
            q += f" {bracket}"
        expansions.append(q)

    if is_parents:
        expansions.append("تعليمات برنامج تأمين الوالدين نسب التغطية داخل المستشفى لجميع سنوات الاشتراك 2020 و2021 و2022 و2023 و2026")
        expansions.append("بوليصة تأمين الوالدين نسب التغطية للأمراض المزمنة وباستثناء الأمراض المزمنة والاشتراكات")

    if any(w in text for w in ("سقف", "سقوف", "درجة خاصة", "خاصة", "حدود", "سقف التغطية")):
        expansions.append("سقف التغطية داخل المستشفى وخارج المستشفى الدرجة الخاصة الأولى الثانية")
        expansions.append("برنامج أمان داخل وخارج المستشفى والحمل والولادة الدرجة الخاصة")

    if any(w in text for w in ("نسبة", "نسب", "تغطية", "مستشفى", "مزمن", "شبكة", "أول اشتراك")):
        expansions.append("نسب التغطية داخل المستشفى باستثناء الامراض المزمنة 85% وللأمراض المزمنة")
        expansions.append("نسب التغطية التأمينية داخل المستشفى الشبكة الطبية المعتمدة للأمراض المزمنة")

    if any(w in text for w in ("عائلة", "عائلت", "اسرة", "أسرة", "أفراد", "افراد", "زوج", "اولاد", "أولاد", "ابناء", "أبناء", "منتفع", "اضافة", "إضافة")):
        expansions.append("الشروط العامة للإشتراك في التأمين الصحي إحضار دفتر عائلة ساري المفعول صورة شخصية ملونة براءة ذمة")
        expansions.append("إدخال المنتفعين الأولاد الذكور غير المتزوجين البنات العازبات أو المطلقات شريطة وجود دفتر العائلة")

    return expansions


def expand_pension_queries(text: str) -> List[str]:
    """Expand pension subscription queries to match Bylaw Article 12, brackets (Article 14), and fund FAQs."""
    if not text:
        return []
    from src.normalization import normalize_arabic

    norm = normalize_arabic(text)
    if not any(w in norm for w in ("تقاعد", "تقاعدي", "تقاعدية", "شريحة", "شرائح")):
        return []
    expansions: List[str] = []
    if any(w in norm for w in ("اشترك", "اشتراك", "يشترك", "تشترك", "التحاق", "انتساب", "الزام", "اجبار", "كيف", "شروط", "عضو", "حكم", "سجل", "تسجيل", "انضم", "انضمام")):
        expansions.append("المادة 12 العضوية يعتبر العضو في النقابة مشتركا حكما في صندوق التقاعد اعتبارا من تاريخ اشتراكه بالنقابة")
        expansions.append("الزامية الاشتراك في صندوق التقاعد للمهندسين شريحة 350 شريحة 150 التخرج")
    if any(w in norm for w in ("شريحة", "شرائح", "قسط", "اقساط", "مبلغ", "متوفرة", "جدول")):
        expansions.append("الشرائح التقاعدية المتوفرة 150 200 280 350 400 500 600 800 1000 سنوات التخرج")
        expansions.append("المادة 14 القسط التقاعدي الشهري الشريحة الأساسية 150 الشرائح المجمدة 200 280 400")
    return expansions


def expand_solidarity_queries(text: str) -> List[str]:
    """Expand Social Solidarity Fund queries so definitions, benefits, and fees rank cleanly."""
    if not text:
        return []
    from src.normalization import normalize_arabic

    norm = normalize_arabic(text)
    if not any(w in norm for w in ("تكافل", "التكافل")):
        return []
    return [
        "صندوق التكافل الاجتماعي أهداف تأسيس شروط الاشتراك رسوم الانتساب عشرة دنانير 200 دينار رصيد تكافل",
        "نظام صندوق التكافل الاجتماعي للعام 2020 حالات استحقاق مبلغ التكافل الاجتماعي بالصندوق",
    ]


def expand_office_registration_queries(text: str) -> List[str]:
    """Normalize diverse phrasings of engineering office/firm registration queries."""
    if not text:
        return []
    from src.normalization import normalize_arabic

    norm = normalize_arabic(text)
    has_office = any(w in norm for w in ("مكتب", "مكاتب", "شركة هندسية", "شركات هندسية", "استشاري"))
    has_intent = any(w in norm for w in (
        "سجل", "فتح", "رخص", "اسس", "نشا", "شروط", "شرط", "متطلب",
        "وثائق", "وثيقة", "اوراق", "مواعيد", "تصنيف", "ممارس", "اجراء",
    ))
    if not (has_office and has_intent):
        return []
    return [
        "المادة 4 شروط التسجيل في سجل المكاتب أردني الجنسية متفرغا 7 سنوات 3 سنوات تصميم",
        "المتطلبات القانونية لتسجيل المكاتب الهندسية الشروط الفنية لتسجيل المكاتب الهندسية",
        "الوثائق المطلوبة لتسجيل مكتب أو شركة هندسية مواعيد تسجيل المكاتب الهندسية الجديدة",
    ]


def _expand_domain_queries(text: str) -> List[str]:
    """Collect all domain-specific query expansions for retrieval and embedding."""
    return (
        expand_health_insurance_queries(text)
        + expand_pension_queries(text)
        + expand_solidarity_queries(text)
        + expand_office_registration_queries(text)
    )


class EvidenceRetriever:
    def __init__(self, retriever=None, reranker=None, flows: Optional[FlowLibrary] = None):
        self._retriever = retriever
        self._reranker = reranker
        self._flows = flows
        self._lock = threading.Lock()

    @property
    def retriever(self):
        if self._retriever is None:
            with self._lock:
                if self._retriever is None:
                    from src.pipeline.stage_02_retrieve.retriever_agent import RetrieverAgent

                    self._retriever = RetrieverAgent()
        return self._retriever

    @property
    def reranker(self):
        if self._reranker is None:
            with self._lock:
                if self._reranker is None:
                    from src.pipeline.stage_03_verify_rerank.reranker import CrossEncoderReranker

                    self._reranker = CrossEncoderReranker()
        return self._reranker

    @property
    def flows(self) -> FlowLibrary:
        if self._flows is None:
            self._flows = get_flow_library()
        return self._flows

    # ------------------------------------------------------------------ #
    @staticmethod
    def _rerank_query(question: str, queries: List[str], domain_extra: Optional[List[str]] = None) -> str:
        # The documents are Arabic; an English question scores far too low against them.
        if _ARABIC.search(question or ""):
            from . import lexicon
            base = question
            if lexicon.ENABLED:
                lex = lexicon.restate(question)
                if lexicon.RERANK_WITH_TERMS and lex.get("expanded"):
                    base = str(lex["expanded"])
                elif lex.get("standard"):
                    base = str(lex["standard"])
            if domain_extra:
                extra = str(domain_extra[0] or "").strip()
                if extra and extra not in base:
                    return f"{base} — {extra}"
            return base
        arabic = next((q for q in queries if _ARABIC.search(q)), "")
        return f"{arabic} ({question})" if arabic else question

    def _embed_all(self, texts: List[str]) -> Dict[str, Any]:
        """One embedding batch for every query of the turn (documents and scenarios share it)."""
        unique = list(dict.fromkeys(t.strip() for t in texts if t and t.strip()))
        if not unique:
            return {}
        try:
            # Queries are short; max_length=256 avoids truncating multi-clause Arabic queries while staying fast
            vecs = self.retriever.embed(unique, max_length=256) if hasattr(self.retriever, "embed") else []
        except TypeError:
            vecs = self.retriever.embed(unique)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Query embedding failed: %s", exc)
            return {}
        return {t: v for t, v in zip(unique, vecs) if v is not None}

    def search_official(self, u: Understanding, vectors: Optional[Dict[str, Any]] = None,
                        is_voice: bool = False, timings: Optional[Dict[str, Any]] = None) -> List[List[Dict[str, Any]]]:
        """Ranked passages per sub-question with adaptive depth from Complexity Router."""
        vectors = vectors or {}
        per_sub: List[List[Dict[str, Any]]] = []
        retrieval_k = int(getattr(u, "retrieval_k", 0) or 0) or RETRIEVAL_TOP_K
        if is_voice:
            top_k = 3
        else:
            top_k = int(getattr(u, "rerank_k", 0) or 0) or RERANK_TOP_K
        max_wordings = int(getattr(u, "max_wordings", 0) or 0)
        search_time = 0.0
        rerank_time = 0.0
        from . import lexicon
        for sq in u.sub_questions:
            joined_q = f"{sq.question} {' '.join(sq.search_queries)} {u.standalone_question}"
            domain_extra = _expand_domain_queries(joined_q)
            lex_extra: List[str] = []
            if lexicon.ENABLED and _ARABIC.search(sq.question or ""):
                lex = lexicon.restate(sq.question)
                for cand in (str(lex.get("standard") or "").strip(), str(lex.get("expanded") or "").strip()):
                    if cand and cand != sq.question and cand not in domain_extra and cand not in lex_extra:
                        lex_extra.append(cand)
            base_wordings = [sq.question] + [
                q for q in sq.search_queries
                if q != sq.question and q not in domain_extra and q not in lex_extra
            ] + lex_extra
            if max_wordings > 0:
                if max_wordings == 1 and sq.question and not _ARABIC.search(sq.question):
                    # Preserve an Arabic search wording for English queries since the KB is Arabic
                    arabic_first = next((q for q in sq.search_queries if _ARABIC.search(q or "")), None)
                    base_wordings = [arabic_first] if arabic_first else base_wordings[:1]
                else:
                    # Keep standardized + lexicon-expanded form if dialect was rewritten, even on Route B
                    base_wordings = base_wordings[:max_wordings]
                    for lx in lex_extra[:1]:
                        if lx not in base_wordings:
                            base_wordings.append(lx)
            queries = [q for q in domain_extra] + base_wordings
            try:
                t0 = time.perf_counter()
                fused = self.retriever.retrieve_multi(queries, top_k=retrieval_k,
                                                      include_inactive=u.wants_old_versions,
                                                      query_vecs=[vectors.get(q.strip()) for q in queries])
                search_time += (time.perf_counter() - t0) * 1000.0
                if is_voice:
                    # Voice fast path: bypass cross-encoder transformer forward pass for sub-second response
                    ranked = fused[:top_k]
                else:
                    t1 = time.perf_counter()
                    rq = self._rerank_query(sq.question, sq.search_queries, domain_extra=domain_extra)
                    ranked = self.reranker.rerank(rq, fused, top_k=top_k)
                    # CRAG Relevance Gate: if top rerank score is weak (< 0.35), run one corrective expanded search
                    best_rel = max((float(c.get("relevance") or 0.0) for c in ranked), default=0.0)
                    if best_rel < 0.35 and u.standalone_question:
                        corr_queries = list(dict.fromkeys([u.standalone_question, sq.question] + list(sq.search_queries or [])))
                        corr_fused = self.retriever.retrieve_multi(
                            corr_queries, top_k=max(retrieval_k, RETRIEVAL_TOP_K),
                            include_inactive=u.wants_old_versions,
                            query_vecs=[vectors.get(q.strip()) for q in corr_queries],
                        )
                        if corr_fused:
                            corr_ranked = self.reranker.rerank(rq, corr_fused, top_k=top_k)
                            corr_best = max((float(c.get("relevance") or 0.0) for c in corr_ranked), default=0.0)
                            if corr_best > best_rel:
                                ranked = corr_ranked
                    rerank_time += (time.perf_counter() - t1) * 1000.0
            except Exception as exc:  # noqa: BLE001
                logger.warning("Search failed for %r: %s", sq.question, exc)
                ranked = []
            per_sub.append(ranked)
        if timings is not None:
            timings["search_official"] = round(timings.get("search_official", 0.0) + search_time, 1)
            timings["rerank"] = round(timings.get("rerank", 0.0) + rerank_time, 1)
        return per_sub

    def gather(self, u: Understanding, exclude_flows: Tuple[str, ...] = (), is_voice: bool = False,
               timings: Optional[Dict[str, Any]] = None) -> EvidencePack:
        pack = EvidencePack()
        target_fund = _target_fund(f"{u.message} {u.standalone_question}")
        flow_queries = [u.standalone_question] + [sq.question for sq in u.sub_questions]
        vectors: Dict[str, Any] = {}
        if u.needs_search:
            t_emb = time.perf_counter()
            embed_queries = list(u.all_queries()) + list(flow_queries)
            for sq in u.sub_questions:
                joined_q = f"{sq.question} {' '.join(sq.search_queries)} {u.standalone_question}"
                embed_queries.extend(_expand_domain_queries(joined_q))
            vectors = self._embed_all(embed_queries)
            if timings is not None:
                timings["embedding"] = round((time.perf_counter() - t_emb) * 1000.0, 1)
        if u.needs_search and u.intent != "personal_data":
            from concurrent.futures import ThreadPoolExecutor

            queries = [q for q in flow_queries if q and q.strip()]
            qvecs = [vectors[q.strip()] for q in queries if q.strip() in vectors]

            def _run_flows():
                t0 = time.perf_counter()
                res = self.flows.search(
                    queries,
                    k=FLOW_EXAMPLES_K,
                    exclude=exclude_flows,
                    query_vectors=qvecs if len(qvecs) == len(queries) else None,
                )
                return res, round((time.perf_counter() - t0) * 1000.0, 1)

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_flows = pool.submit(_run_flows)
                per_sub = self.search_official(u, vectors, is_voice=is_voice, timings=timings)
                flow_hits, flows_ms = fut_flows.result()
            catalog = getattr(self.retriever, "catalog", None) if per_sub else None
            website: List[Flow] = []
            budget = MAX_CONTEXT_CHARS
            web_budget = _WEBSITE_CHARS
            top_flow_score = flow_hits[0][1] if flow_hits else 0.0
            for flow, score in flow_hits:
                if _is_wrong_fund_text(target_fund, f"{flow.section} {flow.title} {flow.assistant_text()}"):
                    continue
                pack.examples.append(flow)
                answer = flow.assistant_text()
                # لا تضف الفلو كمصدر حقائق إلا إذا كان قريباً فعلاً من السؤال ومن أعلى فلو
                is_strong_flow = score >= 0.55 and score >= (top_flow_score - 0.12)
                if is_strong_flow and flow.citable and flow.kind == "dialogue" and answer and len(answer) <= web_budget:
                    web_budget -= len(answer)
                    budget -= len(answer)
                    website.append(flow)
            if timings is not None:
                timings["flows_search"] = flows_ms
        else:
            per_sub = self.search_official(u, vectors, is_voice=is_voice, timings=timings) if u.needs_search else []
            catalog = getattr(self.retriever, "catalog", None) if per_sub else None

            # Published website answers take precedence over documents, so their room is kept first.
            website = []
            budget = MAX_CONTEXT_CHARS
            if u.intent != "personal_data":
                queries = [q for q in flow_queries if q and q.strip()]
                qvecs = [vectors[q.strip()] for q in queries if q.strip() in vectors]
                web_budget = _WEBSITE_CHARS
                t_flows = time.perf_counter()
                for flow, _ in self.flows.search(queries, k=FLOW_EXAMPLES_K, exclude=exclude_flows,
                                                 query_vectors=qvecs if len(qvecs) == len(queries) else None):
                    if _is_wrong_fund_text(target_fund, f"{flow.section} {flow.title} {flow.assistant_text()}"):
                        continue
                    pack.examples.append(flow)
                    answer = flow.assistant_text()
                    if flow.citable and flow.kind == "dialogue" and answer and len(answer) <= web_budget:
                        web_budget -= len(answer)
                        budget -= len(answer)
                        website.append(flow)
                if timings is not None:
                    timings["flows_search"] = round((time.perf_counter() - t_flows) * 1000.0, 1)

        # Round-robin over sub-questions in relevance order, one passage per parent.
        seen_parents = set()
        seen_signatures = set()
        depth = max((len(r) for r in per_sub), default=0)
        for rank in range(depth):
            for si, ranked in enumerate(per_sub):
                if rank >= len(ranked):
                    continue
                c = ranked[rank]
                rel = float(c.get("relevance") or 0.0)
                top_rel = float(ranked[0].get("relevance") or 0.0)
                # إذا عندنا نتائج قوية، تجاهل المقاطع البعيدة عشان ما تخلط مواضيع مختلفة
                if not is_voice and top_rel >= 0.50 and rel < max(0.25, top_rel * 0.45):
                    continue
                key = c.get("parent_id") or c.get("chunk_id")
                if key in seen_parents:
                    continue
                child_text = c.get("text") or ""
                if _is_wrong_fund_text(target_fund, f"{c.get('section', '')} {child_text}"):
                    continue
                parent = c.get("parent_text") or ""
                text = _passage(parent, child_text)
                if _is_wrong_fund_text(target_fund, f"{c.get('section', '')} {text}"):
                    continue
                # Cross-document content deduplication (full start+end signature so shared headers aren't dropped)
                words = text.split()
                sig = (" ".join(words[:18]), " ".join(words[-18:])) if len(words) > 25 else " ".join(words)
                if sig and sig in seen_signatures:
                    continue
                if len(text) > budget:
                    continue
                seen_parents.add(key)
                if sig:
                    seen_signatures.add(sig)
                budget -= len(text)
                doc = catalog.get(c.get("source_id", "")) if catalog else None
                pack.evidence.append(Evidence(
                    n=len(pack.evidence) + 1, kind="official",
                    title=(doc or {}).get("title") or c.get("doc_title") or c.get("file_name", ""),
                    text=text, source_id=c.get("source_id", ""), file_name=c.get("file_name", ""),
                    chunk_id=c.get("chunk_id", ""), section=c.get("section", ""), page=int(c.get("page") or 0),
                    status=c.get("status", "current"), year=(doc or {}).get("year"),
                    relevance=float(c.get("relevance") or 0.0), sub_question=si,
                ))
                pack.best_relevance = max(pack.best_relevance, float(c.get("relevance") or 0.0))

        # Legal Cross-Reference Fetcher: pull referenced articles ("المادة X") from the same document
        corpus = getattr(getattr(self.retriever, "bm25", None), "corpus", None)
        if corpus and pack.evidence and budget > 200:
            art_ref_re = re.compile(r"المادة\s*\(?\s*(\d{1,3})\s*\)?")
            added_refs = 0
            for ev in list(pack.evidence[:2]):
                if ev.kind != "official" or not ev.source_id:
                    continue
                for art_num in dict.fromkeys(art_ref_re.findall(ev.text or "")):
                    if added_refs >= 2 or budget <= 200:
                        break
                    art_def_re = re.compile(rf"(?:^|\n)\s*(?:#+\s*)?\*?\*?المادة\s*\(?\s*{art_num}\s*\)?(?:\s*[:\-–]|$|\*)")
                    for c in corpus:
                        if c.get("source_id") != ev.source_id:
                            continue
                        key = c.get("parent_id") or c.get("chunk_id")
                        if key in seen_parents:
                            continue
                        c_text = c.get("parent_text") or c.get("text") or ""
                        if art_def_re.search(c_text) or art_def_re.search(c.get("section", "")):
                            passage = _passage(c.get("parent_text") or "", c.get("text") or "")
                            if len(passage) <= budget:
                                seen_parents.add(key)
                                budget -= len(passage)
                                doc = catalog.get(ev.source_id) if catalog else None
                                pack.evidence.append(Evidence(
                                    n=len(pack.evidence) + 1, kind="official",
                                    title=(doc or {}).get("title") or c.get("doc_title") or ev.title,
                                    text=passage, source_id=ev.source_id, file_name=c.get("file_name", ""),
                                    chunk_id=c.get("chunk_id", ""), section=c.get("section", ""),
                                    page=int(c.get("page") or 0), status=c.get("status", "current"),
                                    year=(doc or {}).get("year"), relevance=ev.relevance, sub_question=ev.sub_question,
                                ))
                                added_refs += 1
                            break

        for flow in website:
            pack.evidence.append(Evidence(
                n=len(pack.evidence) + 1, kind="website", title=f"{flow.section}: {flow.title}",
                text=flow.assistant_text(), flow_code=flow.code, relevance=0.0,
            ))
        return pack
