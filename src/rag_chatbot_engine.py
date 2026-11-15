"""Central RAG orchestrator for the Eng-Guild chatbot.

One pipeline serves every channel (REST, streaming UI, voice, CLI):

    understand -> retrieve (original + MSA wording) -> rerank -> confidence gate
    -> (one corrective round when borderline) -> grounded answer -> verification

Answer verification is the last step: every ``[المصدر N]`` must point to a source
that was supplied, and every number in the answer must appear in those sources.
If the check fails the answer is retried once and then replaced by a safe
"could not confirm" message, so the bot never states an unsupported figure.
"""

import json
import logging
import re
import time
from contextlib import nullcontext
from typing import Any, Dict, Generator, List, Optional

from src.cache_db.semantic_cache import get_cache
from src.config import (
    INACTIVE_DOC_KEYWORDS,
    RERANK_TOP_K,
    RETRIEVAL_TOP_K,
    UNANSWERED_LOG_PATH,
)
from src.core.localization import resolve_language, t
from src.core.message_moderation import message_moderator
from src.core.smalltalk import classify_smalltalk
from src.monitoring.diagnostic_report import DiagnosticAnalyzer
from src.monitoring.profiler import PipelineProfiler
from src.monitoring.tracing import RequestTracer
from src.normalization import light_clean_arabic, normalize_arabic
from src.pipeline.stage_01_understand.query_preprocessor import QueryPreprocessor
from src.pipeline.stage_03_verify_rerank.confidence import DeterministicConfidenceEvaluator
from src.pipeline.stage_03_verify_rerank.reranker import PriorityReranker
from src.pipeline.stage_04_answer.answer_router import AnswerRouter
from src.pipeline.stage_04_answer.citations import build_citations
from src.pipeline.stage_04_answer.generator_agent import (
    ResponseGeneratorAgent,
    answer_language,
    validate_answer,
)
from src.services.moderation_notifier import ModerationAlertDispatcher

logger = logging.getLogger("rag_engine")

ABSTAIN_MESSAGE = t("ABSTAIN_MESSAGE", "ar")
DETERMINISTIC_MESSAGE = t("DETERMINISTIC_MESSAGE", "ar")

# What the model itself says when the sources do not contain the answer.
_ABSTENTION_PHRASES = ("لم أتمكن من العثور", "I couldn't find that information")
_TRANSFER_PHRASES = (
    "تحويل إلى", "تحويل الى", "تحويل ملفك", "تحويل حالتك", "تحويلك إلى", "تحويلك الى",
    "احول ملفك", "احول حالتك", "احولك الى", "احولك إلى", "ساحول ملفك", "سأحول ملفك",
    "ساحول حالتك", "سأحول حالتك", "موظف القبول والتسجيل", "موظف الشؤون النقابية",
    "موظف التقاعد", "موظف التأمين", "قسم القبول والتسجيل", "دائرة الشؤون النقابية",
    "صندوق التقاعد", "صندوق التأمين الصحي", "الدائرة المالية", "الدائرة العقارية",
    "وحدة الشكاوى", "⇢ التحويل", "التحويل لموظف", "تحويل لموظف", "اسأل لك موظف",
    "أسأل لك موظف",
)

_STRICT_NOTE = {
    "ar": "\nتنبيه: استخدم فقط الأرقام الواردة حرفياً في المصادر، وأشر فقط إلى أرقام مصادر موجودة. إن لم يرد الرقم فاذكر أنه غير متوفر.",
    "en": "\nNote: use only numbers that appear verbatim in the sources and cite only source numbers that exist. If a number is not given, say it is not available.",
}


class RAGChatbotEngine:
    """Central orchestrator: Understand -> Retrieve -> Rerank -> Verify -> Answer."""

    def __init__(self):
        self.nlp_pipeline = QueryPreprocessor()
        self.cache = get_cache()  # shared with the admin routes and start-up
        self.reranker = PriorityReranker()
        # Heavy retriever (loads embedding model + Chroma) is created lazily so
        # engine construction stays cheap and imports never fail in CI.
        self._retriever = None
        self.confidence_eval = DeterministicConfidenceEvaluator()
        self.router = AnswerRouter()
        self.generator = ResponseGeneratorAgent()
        self._translation_cache: Dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # Lazy heavy components
    # ------------------------------------------------------------------ #
    @property
    def retriever(self):
        if self._retriever is None:
            from src.pipeline.stage_02_retrieve.retriever_agent import RetrieverAgent
            self._retriever = RetrieverAgent()
        return self._retriever

    def warmup(self) -> Dict[str, bool]:
        """Eagerly load models so the first request is not penalised."""
        status: Dict[str, bool] = {}
        try:
            status["reranker"] = bool(self.reranker.warmup())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reranker warmup failed: %s", exc)
            status["reranker"] = False
        try:
            _ = self.retriever.collection
            status["retriever"] = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Retriever warmup failed: %s", exc)
            status["retriever"] = False
        try:
            status["arat5"] = bool(self.nlp_pipeline.arat5_rewriter.warmup())
        except Exception as exc:  # noqa: BLE001
            logger.warning("AraT5 warmup failed: %s", exc)
            status["arat5"] = False
        return status

    # ------------------------------------------------------------------ #
    # Retrieval pipeline (shared by chat, streaming, evaluation)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _wants_inactive(text: str) -> bool:
        low = (text or "").lower()
        return any(k.lower() in low for k in INACTIVE_DOC_KEYWORDS)

    def _search(
        self,
        query_obj: Dict[str, Any],
        user_query: str,
        query_vec: Optional[List[float]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Search every wording of the question and merge the results."""
        own_wording = light_clean_arabic(user_query)
        queries = [
            # The vector computed for the cache lookup belongs to the user's own wording.
            {"text": q, "vec": query_vec if q == own_wording else None}
            for q in query_obj.get("search_queries") or [own_wording]
        ]
        return self.retriever.retrieve_multi(
            queries, top_k=top_k, include_inactive=self._wants_inactive(user_query)
        )

    _ARABIC_LETTERS = re.compile(r"[؀-ۿ]")

    def _add_arabic_wording(self, query_obj: Dict[str, Any]) -> None:
        """English question -> add an Arabic search wording.

        The documents are Arabic, and the cross-encoder scores an English question
        against an Arabic chunk far too low (about 0.05 for a clear match), so the
        chunk would be dropped. An Arabic wording searched and reranked first fixes that.
        """
        source = (query_obj.get("standalone_query") or query_obj.get("original_query") or "").strip()
        if not source or self._ARABIC_LETTERS.search(source):
            return
        if self._apply_wording(query_obj, self._llm_wording(source, english=True)):
            query_obj["_wording_added"] = True

    def _llm_wording(self, source: str, english: bool) -> str:
        """Short Modern Standard Arabic search query for the question (cached)."""
        key = ("en" if english else "ar", source)
        if key not in self._translation_cache:
            task = "Translate" if english else "Rewrite in Modern Standard Arabic"
            prompt = (
                f"{task} this question as a short Modern Standard Arabic search query for a "
                "Jordanian engineers' association knowledge base. Keep numbers and names, and "
                "turn dialect words into standard words. Output only the Arabic query.\n\n" + source
            )
            try:
                text, _ok = self.generator.generate(prompt)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Arabic wording failed: %s", exc)
                text = ""
            lines = (text or "").strip().splitlines()
            if len(self._translation_cache) > 500:
                self._translation_cache.clear()
            self._translation_cache[key] = lines[0].strip() if lines else ""
        return self._translation_cache[key]

    def _apply_wording(self, query_obj: Dict[str, Any], arabic: str) -> bool:
        """Make ``arabic`` the first search wording and the reranker query."""
        if not arabic or not self._ARABIC_LETTERS.search(arabic):
            return False
        query_obj["canonical_msa"] = arabic
        query_obj["search_queries"] = [arabic] + [
            q for q in query_obj.get("search_queries") or [] if q != arabic
        ]
        return True

    def _msa_retry(self, user_query, query_obj, base_candidates, base_confidence):
        """Weak first pass on an Arabic question: restate it in standard Arabic and
        retry once. The dialect wording often retrieves the right chunk but the
        cross-encoder scores it far too low. Kept only if confidence improves."""
        source = (query_obj.get("standalone_query") or user_query or "").strip()
        alt_obj = dict(query_obj)
        if not source or not self._apply_wording(alt_obj, self._llm_wording(source, english=False)):
            return None
        if normalize_arabic(alt_obj["canonical_msa"]) == normalize_arabic(source):
            return None
        try:
            reranked = self._rerank(alt_obj, self._search(alt_obj, user_query, None, top_k=RETRIEVAL_TOP_K))
            alt_conf = self.confidence_eval.evaluate(reranked, alt_obj)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Standard-Arabic retry failed: %s", exc)
            return None
        if alt_conf["score"] > base_confidence.get("score", 0.0):
            return alt_obj, reranked, alt_conf
        return None

    def _rerank(self, query_obj: Dict[str, Any], fused: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        search_query = query_obj.get("canonical_msa") or query_obj.get("normalized_text") or ""
        ranked = self.reranker.rerank(search_query, fused, top_k=RERANK_TOP_K)
        return self.reranker.filter_by_threshold(ranked)

    def _corrective_retrieve(
        self,
        user_query: str,
        query_obj: Dict[str, Any],
        query_vec: Optional[List[float]],
        base_candidates: List[Dict[str, Any]],
        base_confidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        """One corrective round for borderline (MEDIUM) confidence.

        Retry with a pool twice as large. The result replaces the first attempt
        only if the calibrated confidence strictly improves.
        """
        try:
            fused = self._search(query_obj, user_query, query_vec, top_k=RETRIEVAL_TOP_K * 2)
            reranked = self._rerank(query_obj, fused)
            alt_conf = self.confidence_eval.evaluate(reranked, query_obj)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Corrective retrieval failed: %s", exc)
            return {"corrected": False, "candidates": base_candidates,
                    "confidence": base_confidence, "reason": "correction_error"}

        if alt_conf["score"] > base_confidence.get("score", 0.0):
            return {"corrected": True, "candidates": reranked,
                    "confidence": alt_conf, "reason": "improved_confidence"}
        return {"corrected": False, "candidates": base_candidates,
                "confidence": base_confidence, "reason": "no_improvement"}

    def retrieve_context(
        self,
        user_query: str,
        history: Optional[List[Dict[str, str]]] = None,
        query_vec: Optional[List[float]] = None,
        profiler: Optional[PipelineProfiler] = None,
    ) -> Dict[str, Any]:
        """Understand -> retrieve -> rerank -> confidence -> route (+ one correction).

        Returns the evidence and the routing decision; it does NOT call the LLM.
        """
        def stage(name: str):
            return profiler.time_stage(name) if profiler else nullcontext()

        with stage("normalization"):
            query_obj = self.nlp_pipeline.process(user_query, history=history)
            self._add_arabic_wording(query_obj)

        logger.info("--------------------------------------------------------------------------------")
        logger.info("[STEP 1: QUERY UNDERSTANDING & PREPROCESSING]")
        logger.info("  * Standalone Query : %s", query_obj.get("standalone_query"))
        logger.info("  * Language / Conf  : %s (%.2f)", query_obj.get("language"), query_obj.get("language_confidence", 0.0))
        logger.info("  * Intent / Conf    : %s (%.2f)", query_obj.get("intent"), query_obj.get("intent_confidence", 0.0))
        logger.info("  * Search Queries   : %s", query_obj.get("search_queries"))

        with stage("dense_search"):  # the whole hybrid search: dense + BM25 + fusion
            fused = self._search(query_obj, user_query, query_vec, top_k=RETRIEVAL_TOP_K)
        if profiler:
            profiler.record_stage("fusion", 0.0, {"n_candidates": len(fused)})

        logger.info("--------------------------------------------------------------------------------")
        logger.info("[STEP 2: HYBRID RETRIEVAL (BM25 + DENSE)]")
        logger.info("  * Total Fused Candidates: %d", len(fused))
        for i, c in enumerate(fused[:5], 1):
            fn = c.get("file_name") or c.get("doc_title") or c.get("source_id") or "doc"
            score = float(c.get("score") or c.get("fusion_score") or 0.0)
            txt = (c.get("text") or c.get("chunk_text") or "").replace("\n", " ")[:120]
            logger.info("    [%d] Score: %.4f | Doc: %s | Text: %s...", i, score, fn, txt)

        with stage("rerank"):
            candidates = self._rerank(query_obj, fused)

        conf_res = self.confidence_eval.evaluate(candidates, query_obj)
        route_res = self.router.route(query_obj, conf_res, candidates_count=len(candidates))

        logger.info("--------------------------------------------------------------------------------")
        logger.info("[STEP 3: RERANKING & CONFIDENCE EVALUATION]")
        logger.info("  * Candidates After Cross-Encoder: %d", len(candidates))
        for i, c in enumerate(candidates[:5], 1):
            fn = c.get("file_name") or c.get("doc_title") or "doc"
            final_score = float(c.get("final_score") or c.get("cross_encoder_score") or 0.0)
            txt = (c.get("text") or c.get("parent_text") or "").replace("\n", " ")[:120]
            logger.info("    [%d] FinalScore: %.4f | Doc: %s | Text: %s...", i, final_score, fn, txt)
        logger.info("  * Confidence Decision: %s (Score: %.4f)", conf_res.get("decision"), conf_res.get("score", 0.0))
        logger.info("  * Selected Route     : %s (Reason: %s)", route_res.get("route"), route_res.get("reason"))

        correction_info: Dict[str, Any] = {"corrected": False, "reason": "not_attempted"}
        if route_res["route"] == "QUERY_EXPANSION":
            correction = self._corrective_retrieve(user_query, query_obj, query_vec, candidates, conf_res)
            correction_info = {"corrected": correction["corrected"], "reason": correction["reason"]}
            if correction["corrected"]:
                candidates = correction["candidates"]
                conf_res = correction["confidence"]
                route_res = self.router.route(query_obj, conf_res, candidates_count=len(candidates))

        if conf_res.get("decision") != "HIGH" and not query_obj.get("_wording_added"):
            retry = self._msa_retry(user_query, query_obj, candidates, conf_res)
            if retry:
                query_obj, candidates, conf_res = retry
                route_res = self.router.route(query_obj, conf_res, candidates_count=len(candidates))
                correction_info = {"corrected": True, "reason": "standard_arabic_wording"}

        return {
            "query_obj": query_obj,
            "candidates": candidates,
            "confidence": conf_res,
            "route_res": route_res,
            "route": route_res["route"],
            "crag": correction_info,
        }

    # ------------------------------------------------------------------ #
    # Answering
    # ------------------------------------------------------------------ #
    # A question that names the guild itself or any of its domains/services is in-domain.
    _GUILD_HINTS = (
        "نقاب", "مهندس", "هندس", "jea", "guild", "engineer", "association", "syndicate",
        "تقاعد", "تامين", "تكافل", "رعايه", "امان", "شفاء", "والدين", "شباب",
        "فايبر", "خلوي", "امنيه", "اورانج", "زين", "قرض", "قروض", "اراضي", "شقق",
        "دوره", "دورات", "اكاديميه", "فيديك", "ريفيت", "بيم", "مكتب", "مكاتب",
        "تدقيق", "شكوى", "اشتراك", "انتساب", "تسجيل", "تطبيق", "دفع موحد",
        "براءه ذمه", "مرسم", "عضويه", "مزاوله", "خبره", "مصري", "عربي", "اجنبي",
        "الماني", "بريطاني", "شريحه", "شرائح", "مرتبه", "استشاري", "مستشفى", "عياده",
        "طبيب", "صيدليه", "مختبر", "عمليه", "ولاده", "حمل", "اسنان", "مزمن", "كشفيه"
    )

    @classmethod
    def _unanswered_kind(cls, ctx: Dict[str, Any], user_query: str = "", history: Optional[List[Dict[str, str]]] = None) -> str:
        """``offtopic`` when nothing relevant was found AND no guild topic or
        guild name was mentioned; otherwise ``indomain`` (a guild question the
        documents do not answer)."""
        # An ongoing conversation with prior turns is already within syndicate domain
        if history and len(history) > 0:
            return "indomain"
        intents = ctx["query_obj"].get("intent") or []
        text = normalize_arabic(user_query)
        names_guild = any(h in text for h in cls._GUILD_HINTS)
        if not ctx["candidates"] and intents == ["GENERAL"] and not names_guild:
            return "offtopic"
        return "indomain"

    def _unanswered_reply(self, user_query: str, ctx: Dict[str, Any], lang: str, history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        kind = self._unanswered_kind(ctx, user_query, history=history)
        self._log_unanswered(user_query, kind, ctx)
        if kind == "offtopic":
            return {"answer": t("OFFTOPIC_MESSAGE", lang=lang), "can_escalate": False, "unanswered_kind": kind}
        answer = t("ABSTAIN_MESSAGE", lang=lang) + "\n\n" + t("TICKET_OFFER", lang=lang)
        return {"answer": answer, "can_escalate": True, "unanswered_kind": kind}

    @staticmethod
    def _log_unanswered(user_query: str, kind: str, ctx: Dict[str, Any]) -> None:
        """Keep a list of questions the documents could not answer (find missing documents)."""
        try:
            UNANSWERED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "query": user_query,
                "kind": kind,
                "top_score": ctx["confidence"].get("score"),
                "intent": ctx["query_obj"].get("intent"),
            }
            with open(UNANSWERED_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not log unanswered query: %s", exc)

    def _build_prompt(self, user_query, ctx, history):
        query_obj = ctx["query_obj"]
        return self.generator.build_prompt(
            query=user_query,
            standalone_query=query_obj.get("canonical_msa"),
            sources=ctx["candidates"],
            detected_accent=query_obj.get("language"),
            history=history,
            partial_evidence=ctx["route"] == "QUERY_EXPANSION",
        )

    def _verify_or_retry(self, prompt: str, answer: str, sources_used, lang: str, query: str = "") -> Dict[str, Any]:
        """Validate the answer; retry once with a strict note; else a safe message."""
        logger.info("--------------------------------------------------------------------------------")
        logger.info("[STEP 5: ANSWER VERIFICATION & GUARDRAILS]")
        check = validate_answer(answer, sources_used, query=query)
        logger.info("  * Verification Result: OK = %s", check.get("ok"))
        if check["ok"]:
            return {"answer": answer, "verified": True, "check": check}

        logger.warning("  * Verification FAILED! Details:")
        if check.get("bad_citations"):
            logger.warning("    - Bad citations: %s", check.get("bad_citations"))
        if check.get("unsupported_numbers"):
            logger.warning("    - Unsupported numbers: %s", check.get("unsupported_numbers"))
        if check.get("contradictions"):
            logger.warning("    - Contradictions: %s", check.get("contradictions"))

        logger.info("  * Retrying LLM once with corrective feedback note...")
        note = _STRICT_NOTE.get(lang, _STRICT_NOTE["ar"])
        if check.get("contradictions"):
            contradictions_list = check.get("contradictions", [])
            if "foreign_engineer_assigned_jordanian_fee" in contradictions_list:
                note += "\nتنبيه في الرسوم: السؤال يخص مهندساً أجنبياً! انقل الرسوم والشروط بدقة من وثيقة تسجيل المهندسين الأجانب المرفقة، ولا تنسب إليه رسوم فئة أخرى."
            elif "arab_engineer_assigned_jordanian_fee" in contradictions_list:
                note += "\nتنبيه في الرسوم: السؤال يخص مهندساً عربياً! انقل الرسوم والشروط بدقة من وثيقة تسجيل المهندسين العرب المرفقة، ولا تنسب إليه رسوم فئة أخرى."
            elif "jordanian_assigned_foreign_or_arab_fee" in contradictions_list:
                note += "\nتنبيه في الرسوم: السؤال يخص مهندساً أردنياً! انقل الرسوم والشروط بدقة من وثيقة تسجيل المهندسين الأردنيين المرفقة."
            else:
                note += "\nتنبيه صارم: السؤال يخص الانتساب أو التسجيل لعضو جديد، لا تشترط العضوية المسبقة أو تسديد الاشتراكات السنوية أو المراتب المهنية!"
        retry_out = self.generator.generate(prompt + note)
        retry_text = retry_out[0] if isinstance(retry_out, tuple) else (retry_out or "")
        if retry_text:
            retry_check = validate_answer(retry_text, sources_used, query=query)
            logger.info("  * Retry Verification Result: OK = %s", retry_check.get("ok"))
            if retry_check["ok"]:
                return {"answer": retry_text, "verified": True, "check": retry_check}
            check = retry_check
        return {"answer": t("UNVERIFIED_MESSAGE", lang=lang), "verified": False, "check": check}

    def _generate(self, user_query: str, ctx: Dict[str, Any], history, lang: str) -> Dict[str, Any]:
        prompt, sources_used = self._build_prompt(user_query, ctx, history)
        if not prompt:
            return {"answer": t("ABSTAIN_MESSAGE", lang=lang), "sources_used": [],
                    "verified": False, "flagged": False, "check": None}

        logger.info("--------------------------------------------------------------------------------")
        logger.info("[STEP 4: PROMPT GENERATION & LLM INFERENCE]")
        logger.info("  * Sources in Prompt: %d | Prompt Chars: %d", len(sources_used), len(prompt))
        for i, s in enumerate(sources_used, 1):
            logger.info("    [Source %d] %s (relevance: %.4f)", i, s.get("title") or s.get("file_name"), float(s.get("relevance", 0.0)))

        t0 = time.time()
        gen_out = self.generator.generate(prompt)
        gen_time = time.time() - t0
        text = gen_out[0] if isinstance(gen_out, tuple) else (gen_out or "")
        logger.info("  * LLM Output Received in %.2fs (length: %d chars)", gen_time, len(text))
        if text:
            logger.info("  * Raw LLM Output: %s...", text.replace("\n", " ")[:150])

        flagged = bool(getattr(self.generator, "last_flag_detected", False))
        if not text:  # the language model is unreachable: say so, do not invent
            return {"answer": t("GENERATION_ERROR", lang=lang), "sources_used": sources_used,
                    "verified": False, "flagged": False, "check": None, "llm_error": True}
        result = self._verify_or_retry(prompt, text, sources_used, lang, query=user_query)
        return {**result, "sources_used": sources_used, "flagged": flagged}

    @classmethod
    def needs_ticket_offer(cls, answer: str, verified: bool, llm_error: bool = False) -> bool:
        """True when the user did not get a confirmed answer or when transfer/escalation is needed."""
        if llm_error:
            return False
        ans = answer or ""
        if (not verified) or any(p in ans for p in _ABSTENTION_PHRASES):
            return True
        if any(p in ans for p in _TRANSFER_PHRASES):
            return True
        return False

    def _finish(
        self,
        request_id: str,
        user_query: str,
        session_id: Optional[str],
        history,
        lang: str,
        ctx: Dict[str, Any],
        answer: str,
        verified: bool,
        flagged: bool,
        sources_used: List[Dict[str, Any]],
        query_vec,
    ) -> Dict[str, Any]:
        """Moderation alert + cache write, identical for every channel."""
        route = ctx["route"]
        if flagged:
            ModerationAlertDispatcher.dispatch(
                request_id=request_id,
                query=user_query,
                flag_type="offensive_deescalated",
                answer=answer,
                language=lang,
                extra_metadata={"route": route, "sources_count": len(sources_used)},
            )
            return {"flagged": True, "flag_type": "offensive_deescalated"}
        # Cache only verified, fully grounded answers to self-contained questions.
        if answer and verified and route == "GENERATION" and not history:
            self.cache.put(user_query, answer, sources_used, query_vec=query_vec,
                           session_id=session_id, lang=lang)
        return {"flagged": False, "flag_type": "none"}

    # ------------------------------------------------------------------ #
    # Main entry points
    # ------------------------------------------------------------------ #
    def _short_circuit(self, user_query: str, lang: str) -> Optional[Dict[str, Any]]:
        """Replies that need no search: blocked input and small talk."""
        blocked, reason = message_moderator.is_blocked(user_query)
        if blocked:
            return {"answer": message_moderator.blocked_response(lang=lang), "route": "MODERATION_BLOCKED",
                    "moderation": {"flagged": True, "flag_type": reason}}
        kind = classify_smalltalk(user_query)
        if kind:
            key = {"greeting": "SMALLTALK_GREETING", "thanks": "SMALLTALK_THANKS", "bye": "SMALLTALK_BYE"}[kind]
            return {"answer": t(key, lang=lang), "route": "SMALLTALK",
                    "moderation": {"flagged": False, "flag_type": "none"}}
        return None

    def _embed_for_cache(self, user_query: str, profiler: PipelineProfiler):
        query_vec = None
        with profiler.time_stage("embedding"):
            try:
                if hasattr(self.retriever, "embedder"):
                    query_vec = self.retriever.embedder.embed_single_text(user_query)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Query embedding failed: %s", exc)
        return query_vec

    def process_query(
        self,
        user_query: str,
        history: List[Dict[str, str]] = None,
        session_id: str = None,
        lang: Optional[str] = None,
    ) -> Dict[str, Any]:
        request_id = RequestTracer.generate_request_id()
        profiler = PipelineProfiler(request_id)
        history = history or []
        eff_lang = lang if lang in ("ar", "en") else answer_language(user_query, resolve_language(text=user_query))

        logger.info("================================================================================")
        logger.info("[RAG REQUEST START] ID: %s | Session: %s | Lang: %s", request_id, session_id or "none", eff_lang)
        logger.info("  * Incoming User Query: '%s'", user_query)
        if history:
            logger.info("  * Conversation History: %d prior turns", len(history))
        logger.info("================================================================================")

        def simple_response(answer, route, moderation, **extra):
            report = profiler.generate_report()
            try:
                profiler.write_request_log(user_query, answer, cache_hit=False, route=route)
            except Exception:  # noqa: BLE001
                pass
            return {
                "request_id": request_id, "query": {"original": user_query}, "answer": answer,
                "sources": [], "confidence": {"confidence_level": route}, "route": {"route": route},
                "crag": {"corrected": False}, "moderation": moderation, "cache_hit": False,
                "profiling": report, "diagnostics": {}, "text_breakdown": profiler.format_text_breakdown(),
                **extra,
            }

        early = self._short_circuit(user_query, eff_lang)
        if early:
            return simple_response(early["answer"], early["route"], early["moderation"])

        # ── Cache (self-contained questions only: a follow-up depends on its history)
        query_vec = self._embed_for_cache(user_query, profiler)
        if not history:
            with profiler.time_stage("cache"):
                cached_res = self.cache.get(user_query, query_vec=query_vec, session_id=session_id, lang=eff_lang)
            if cached_res:
                report = profiler.generate_report()
                profiler.write_request_log(user_query, cached_res["answer"], cache_hit=True, route="CACHE")
                return {
                    "request_id": request_id, "query": {"original": user_query},
                    "answer": cached_res["answer"], "sources": cached_res.get("sources", []),
                    "cache_hit": True, "moderation": {"flagged": False, "flag_type": "none"},
                    "profiling": report, "text_breakdown": profiler.format_text_breakdown(),
                }

        ctx = self.retrieve_context(user_query, history, query_vec, profiler)
        route = ctx["route"]
        sources_used: List[Dict[str, Any]] = []
        verified = False
        flagged = False
        extra: Dict[str, Any] = {"can_escalate": False}

        with profiler.time_stage("generation"):
            if route == "DETERMINISTIC":
                reply = self._unanswered_reply(user_query, ctx, eff_lang, history=history)
                answer_text = reply["answer"]
                extra = {"can_escalate": reply["can_escalate"], "unanswered_kind": reply["unanswered_kind"]}
            else:
                out = self._generate(user_query, ctx, history, eff_lang)
                answer_text = out["answer"]
                sources_used = out["sources_used"]
                verified = out["verified"]
                flagged = out["flagged"]
                extra["verification"] = out.get("check")
                extra["llm_error"] = bool(out.get("llm_error"))
                if self.needs_ticket_offer(answer_text, verified, extra["llm_error"]):
                    extra["can_escalate"] = True
                    answer_text = answer_text + "\n\n" + t("TICKET_OFFER", lang=eff_lang)

        citations = build_citations(answer_text, sources_used) if (sources_used and verified) else []
        moderation_info = self._finish(
            request_id, user_query, session_id, history, eff_lang, ctx,
            answer_text, verified, flagged, citations, query_vec,
        )

        profiler.record_stage("generation", profiler.stage_latencies.get("generation", 0.0), {
            "route": route, "moderation_flagged": flagged, "crag_corrected": ctx["crag"]["corrected"],
        })
        report = profiler.generate_report()
        diagnostics = DiagnosticAnalyzer.analyze_trace(report)
        profiler.write_request_log(user_query, answer_text, cache_hit=False, route=route)

        logger.info("================================================================================")
        logger.info("[RAG REQUEST FINISHED] ID: %s | Route: %s | Verified: %s", request_id, route, verified)
        logger.info("  * Final Answer: %s...", (answer_text or "").replace("\n", " ")[:200])
        logger.info("================================================================================")

        return {
            "request_id": request_id,
            "query": ctx["query_obj"],
            "answer": answer_text,
            "sources": citations,
            "confidence": ctx["confidence"],
            "route": ctx["route_res"],
            "crag": ctx["crag"],
            "moderation": moderation_info,
            "cache_hit": False,
            "profiling": report,
            "diagnostics": diagnostics,
            "text_breakdown": profiler.format_text_breakdown(),
            **extra,
        }

    def process_query_stream(
        self,
        user_query: str,
        history: List[Dict[str, str]] = None,
        session_id: str = None,
        lang: Optional[str] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Same pipeline as :meth:`process_query`, yielded as events.

        Events: ``meta`` (sources), ``token`` (text), ``replace`` (final text when
        verification changed the streamed answer) and ``done``.
        """
        request_id = RequestTracer.generate_request_id()
        profiler = PipelineProfiler(request_id)
        history = history or []
        eff_lang = lang if lang in ("ar", "en") else answer_language(user_query, resolve_language(text=user_query))

        logger.info("================================================================================")
        logger.info("[RAG REQUEST START] ID: %s | Session: %s | Lang: %s", request_id, session_id or "none", eff_lang)
        logger.info("  * Incoming User Query: '%s'", user_query)
        if history:
            logger.info("  * Conversation History: %d prior turns", len(history))
        logger.info("================================================================================")
        no_moderation = {"flagged": False, "flag_type": "none"}

        early = self._short_circuit(user_query, eff_lang)
        if early:
            yield {"type": "token", "token": early["answer"]}
            yield {"type": "done", "answer": early["answer"], "moderation": early["moderation"],
                   "language": eff_lang, "can_escalate": False}
            return

        query_vec = self._embed_for_cache(user_query, profiler)
        if not history:
            cached_res = self.cache.get(user_query, query_vec=query_vec, session_id=session_id, lang=eff_lang)
            if cached_res:
                yield {"type": "meta", "request_id": request_id, "sources": cached_res.get("sources", []),
                       "cache_hit": True, "moderation": no_moderation}
                yield {"type": "token", "token": cached_res["answer"]}
                yield {"type": "done", "answer": cached_res["answer"], "moderation": no_moderation,
                       "language": eff_lang, "can_escalate": False, "text_breakdown": "Cache Hit",
                       "sources": cached_res.get("sources", []), "cache_hit": True}
                return

        ctx = self.retrieve_context(user_query, history, query_vec, profiler)
        route = ctx["route"]

        if route == "DETERMINISTIC":
            reply = self._unanswered_reply(user_query, ctx, eff_lang, history=history)
            yield {"type": "meta", "request_id": request_id, "sources": [], "cache_hit": False}
            yield {"type": "token", "token": reply["answer"]}
            yield {"type": "done", "answer": reply["answer"], "moderation": no_moderation,
                   "language": eff_lang, "can_escalate": reply["can_escalate"]}
            profiler.write_request_log(user_query, reply["answer"], cache_hit=False, route=route)
            return

        prompt, sources_used = self._build_prompt(user_query, ctx, history)
        # The sources shown to the user are the ones the finished answer cites; they go out with "done".
        yield {"type": "meta", "request_id": request_id, "cache_hit": False, "sources": []}

        streamed = ""
        if prompt:
            for token in self.generator.generate_stream(prompt):
                streamed += token
                yield {"type": "token", "token": token}
        flagged = bool(getattr(self.generator, "last_flag_detected", False))

        verified = False
        final = streamed
        if not streamed.strip():
            final = t("GENERATION_ERROR", lang=eff_lang)
            yield {"type": "replace", "answer": final}
        else:
            result = self._verify_or_retry(prompt, streamed, sources_used, eff_lang, query=user_query)
            verified = result["verified"]
            if result["answer"] != streamed:
                final = result["answer"]
                yield {"type": "replace", "answer": final}

        can_escalate = bool(streamed.strip()) and self.needs_ticket_offer(final, verified)
        if can_escalate:
            final = final + "\n\n" + t("TICKET_OFFER", lang=eff_lang)
            yield {"type": "replace", "answer": final}

        citations = build_citations(final, sources_used) if verified else []
        moderation_info = self._finish(
            request_id, user_query, session_id, history, eff_lang, ctx,
            final, verified, flagged, citations, query_vec,
        )
        profiler.write_request_log(user_query, final, cache_hit=False, route=route)
        yield {"type": "done", "answer": final, "moderation": moderation_info, "language": eff_lang,
               "can_escalate": can_escalate, "sources": citations, "cache_hit": False,
               "text_breakdown": profiler.format_text_breakdown()}
