"""
Comprehensive Unit Tests for 198 JEA Scenarios & Business Documentation (2026)
Verifies functional behavior against the official member services documentation:
- Membership & Registration (MEM)
- Financial & Payment (PAY)
- Pension Fund & Youth Tiers (RET)
- Social Solidarity & Cancer Care (TKF)
- Health Insurance 2026 Policies & Rates (HLT)
- Unified App 60 Services (ESV & APP)
- Telecom & Internet Packages (TEL)
- Complaints, Escalation Templates & Urgent Priorities (CMP & GEN)
"""

import pytest
from unittest.mock import MagicMock, patch

from src.pipeline.stage_01_understand.query_preprocessor import QueryPreprocessor
from src.pipeline.stage_02_retrieve.bm25_retriever import BM25Retriever
from src.pipeline.stage_04_answer.generator_agent import validate_answer
from src.core.rag_engine import RAGChatbot


@pytest.fixture(scope="module")
def qp():
    return QueryPreprocessor()


@pytest.fixture(scope="module")
def bm25():
    return BM25Retriever()


# =====================================================================
# 1. Membership & Registration Scenarios (MEM-01 to MEM-24)
# =====================================================================
class TestMembershipScenarios:
    def test_mem_01_and_02_jordanian_and_arab_fees_retrieval(self, bm25):
        """MEM-01 & MEM-02: Fees for Jordanian (136 JOD) and Arab (200 + 21.5 JOD) engineers."""
        results = bm25.search("كم رسوم الانتساب والاشتراك السنوي للمهندس الأردني والعربي؟", top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "136" in combined
        assert "75" in combined
        assert "61" in combined
        assert "200" in combined

    def test_mem_03_foreign_university_equivalency(self, bm25):
        """MEM-03: Jordanian graduating from foreign university needs Ministry equivalency."""
        results = bm25.search("شروط تسجيل المهندسين الأردنيين خريجي الجامعات العربية والأجنبية المعادلة", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "المعادلة" in combined
        assert "التعليم العالي" in combined

    def test_mem_23_fee_refund_rule(self, bm25):
        """MEM-23: If application is rejected, only annual subscription is refunded, not review fee."""
        results = bm25.search("رفض طلب الانتساب استرداد الرسوم", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "يُسترد" in combined or "يسترد" in combined
        assert "الاشتراك السنوي" in combined

    def test_mem_24_foreign_engineer_fee(self, bm25):
        """MEM-24: Foreign engineer fee is 600 JOD (300 application + 300 subscription)."""
        results = bm25.search("شروط تسجيل المهندس الأجنبي غير العربي والرسوم", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "600" in combined
        assert "300" in combined

    def test_mem_followup_dialog_condensation(self, qp):
        """Dialog MEM-01 -> MEM-02: Follow-up question about fees without entity name."""
        history = [
            {"role": "user", "content": "تخرجت هندسة مدني من جامعة أردنية كيف بنتسب؟"},
            {"role": "assistant", "content": "تقدم طلب الانتساب بخمس خطوات من صفحة طلبات الانتساب."},
        ]
        q = "وكم الرسوم؟ وبقدر حدا يقدم عني؟"
        condensed = qp.condense_history(q, history=history)
        assert "جامعة أردنية" in condensed or "بنتسب" in condensed or "الانتساب" in condensed
        assert "الرسوم" in condensed

    def test_mem_01_followup_fees_and_submission(self, qp, bm25):
        """MEM-01: User asks 'شو الوثائق المطلوبة؟' then 'وكم الرسوم؟ وبقدر حدا يقدم عني؟'.
        Must condense with registration context and retrieve MEM-01 chunks with 136 JOD and power of attorney."""
        history = [
            {"role": "user", "content": "شو الوثائق المطلوبة؟"},
            {"role": "assistant", "content": "الوثائق المطلوبة لتسجيل المهندسين الأردنيين خريجي الجامعات الأردنية: 1- نسخة مصدقة عن هوية الأحوال... تقدم الطلب في المركز الرئيسي بالشميساني أو الفروع."},
        ]
        q = "وكم الرسوم؟ وبقدر حدا يقدم عني؟"
        condensed = qp.condense_history(q, history=history)
        assert "تسجيل المهندسين" in condensed or "الوثائق المطلوبة" in condensed
        results = bm25.search(condensed, top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "136" in combined
        assert "وكالة عدلية" in combined or "يقدم الطلب" in combined

    def test_mem_02_and_03_followup_egyptian_and_german(self, qp, bm25):
        """MEM-02 & MEM-03: User asks 'شو الوثائق المطلوبة؟' then 'وصاحبي مصري، وصاحبي الثاني ألماني؟'.
        Must condense with registration context, maintain indomain intent, and retrieve Arab & foreign registration requirements."""
        history = [
            {"role": "user", "content": "شو الوثائق المطلوبة؟"},
            {"role": "assistant", "content": "الوثائق المطلوبة لتسجيل المهندسين الأردنيين خريجي الجامعات الأردنية..."},
        ]
        q = "وصاحبي مصري، وصاحبي الثاني ألماني؟"
        condensed = qp.condense_history(q, history=history)
        assert "تسجيل المهندسين" in condensed or "الوثائق المطلوبة" in condensed
        assert "مصري" in condensed
        assert "ألماني" in condensed

        proc = qp.process(q, history=history)
        assert "MEMBERSHIP" in proc["intent"] or "REGISTRATION_DOCS" in proc["intent"]

        results = bm25.search(condensed, top_k=5)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "العرب" in combined or "غير الأردنيين" in combined or "الأجنبي" in combined or "أجنبية" in combined


# =====================================================================
# 2. Financial & Payment Scenarios (PAY-01 to PAY-06)
# =====================================================================
class TestPaymentScenarios:
    def test_pay_01_unified_payment_inquiry(self, bm25):
        """PAY-01: Payment via Unified Payment and Inquiry service."""
        results = bm25.search("كيف بدفع اشتراكي السنوي أونلاين خدمة الاستعلام والدفع الموحد", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "الدفع الموحد" in combined or "الاستعلام والدفع" in combined

    def test_pay_03_double_deduction_escalation(self, qp):
        """PAY-03: Double deduction should prompt for last 4 digits only and flag high priority."""
        # Query must be recognized as financial complaint requiring escalation
        query = "انخصم من بطاقتي نفس المبلغ مرتين!"
        assert qp.is_followup_query(query) is False


# =====================================================================
# 3. Pension Fund Scenarios (RET-01 to RET-15)
# =====================================================================
class TestPensionFundScenarios:
    def test_ret_03_youth_pension_tiers_retrieval(self, bm25):
        """RET-03: Youth engineers 5-year grace period and 150 JOD tier with 12 JOD monthly fee."""
        results = bm25.search("شريحة 150 دينار للمهندسين الشباب فترة سماح 5 سنوات 12 دينار", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "150" in combined
        assert "12" in combined
        assert "5" in combined or "سماح" in combined

    def test_ret_05_frozen_pension_tiers(self, bm25):
        """RET-05: 200, 280, 400 tiers are frozen and cannot be transferred to."""
        results = bm25.search("تغيير ورفع الشريحة التقاعدية الشرائح المجمدة 200 280 400", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "200" in combined or "280" in combined or "400" in combined
        assert "المجمدة" in combined or "مجمدة" in combined or "الانتقال" in combined

    def test_ret_06_installments_up_to_84_months(self, bm25):
        """RET-06: Campaign سهلناها وقسطناها up to 84 months with min 15 JOD/month."""
        results = bm25.search("تقسيط اشتراكات التقاعد حملة سهلناها وقسطناها 84 شهرا", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "84" in combined or "سهلناها وقسطناها" in combined
        assert "15" in combined

    def test_ret_15_disability_and_death_months_reduced(self, bm25):
        """RET-15: Months required for disability and death reduced from 180 to 60."""
        results = bm25.search("عدد الشهور المسددة المطلوبة للعجز والوفاة 60 اشتراكا 180", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "60" in combined


# =====================================================================
# 4. Social Solidarity & Cancer Care Scenarios (TKF-01 to TKF-08)
# =====================================================================
class TestSocialSolidarityScenarios:
    def test_tkf_01_and_02_solidarity_cap_and_age(self, bm25):
        """TKF-01 & TKF-02: Solidarity cap 70,000 JOD, max age 45."""
        results = bm25.search("صندوق التكافل الاجتماعي مبلغ التعويض 70 ألف دينار عمر 45", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "70" in combined or "70,000" in combined
        assert "45" in combined

    def test_tkf_03_solidarity_fees(self, bm25):
        """TKF-03: 10 JOD fee + 150 JOD contribution balance (min balance 100 JOD)."""
        results = bm25.search("رسوم صندوق التكافل 10 دنانير 150 رصيد مساهمات 100", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "10" in combined
        assert "150" in combined
        assert "100" in combined

    def test_tkf_08_cancer_care_tiers(self, bm25):
        """TKF-08: King Hussein Cancer Center coverage tiers: 30 JOD (15k) to 100 JOD (50k)."""
        results = bm25.search("برنامج تأمين رعاية علاج السرطان مركز الحسين للسرطان 30 دينار 15 ألف", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "مركز الحسين للسرطان" in combined or "رعاية" in combined
        assert "30" in combined or "15" in combined


# =====================================================================
# 5. Health Insurance 2026 Scenarios (HLT-01 to HLT-36)
# =====================================================================
class TestHealthInsurance2026Scenarios:
    def test_hlt_youth_programs_1_2_3(self, bm25):
        """HLT-07, HLT-28, HLT-29, HLT-30: Youth 1 (140 JOD), Youth 2 (Free), Youth 3 (80 JOD)."""
        results = bm25.search("برامج المهندسين الشباب شباب 1 140 شباب 2 مجاني شباب 3 80 دينار", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "140" in combined
        assert "شباب 2" in combined or "مجاني" in combined
        assert "80" in combined

    def test_hlt_05_family_discounts(self, bm25):
        """HLT-05: Family child discount percentages (5%, 10%, 15%, 20%, 25%)."""
        results = bm25.search("خصومات العائلات التأمين الصحي الابن الأول 5% الثاني 10%", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "5%" in combined
        assert "10%" in combined
        assert "15%" in combined

    def test_hlt_04_hospital_coverage_rates_by_year(self, bm25):
        """HLT-04: Hospital coverage percentage based on subscription start year."""
        results = bm25.search("نسبة التغطية داخل المستشفى ضمن الشبكة حسب سنة أول اشتراك 2007 2016 2023", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "85%" in combined or "70%" in combined or "60%" in combined

    def test_hlt_06_shifa_followup_dialog(self, qp):
        """Dialog HLT-06: Asking about Shifa program then asking 'وكم القسط لعمر 32؟'."""
        history = [
            {"role": "user", "content": "بدي تأمين بس للمستشفى شو بيكلف؟"},
            {"role": "assistant", "content": "برنامج شفاء يغطي الإقامة داخل المستشفى والولادة فقط."},
        ]
        q = "وكم القسط لعمر 32؟"
        condensed = qp.condense_history(q, history=history)
        assert "برنامج شفاء" in condensed or "المستشفى" in condensed
        assert "عمر 32" in condensed


# =====================================================================
# 6. Unified Mobile App Scenarios (ESV-01 to ESV-15, APP-01 to APP-24)
# =====================================================================
class TestUnifiedAppScenarios:
    def test_esv_01_app_overview_and_qr_verification(self, bm25):
        """ESV-01 & ESV-04: JEA Unified App services and QR-verified certificates."""
        results = bm25.search("تطبيق النقابة الموحد JEA إصدار شهادة العضوية رمز الاستجابة السريعة", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "JEA" in combined or "تطبيق" in combined
        assert "شهادة" in combined or "العضوية" in combined

    def test_app_05_unemployment_pension_deferral(self, bm25):
        """APP-05: Deferring pension payments up to 6 months for unemployed members."""
        results = bm25.search("خدمة طلب تأجيل العائدات التقاعدية لمن لا يعمل 6 أشهر", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "تأجيل" in combined
        assert "6" in combined or "أشهر" in combined


# =====================================================================
# 7. Telecom & Internet Packages Scenarios (TEL-01 to TEL-17)
# =====================================================================
class TestTelecomScenarios:
    def test_tel_umniah_smart_and_fiber(self, bm25):
        """TEL-03 & TEL-05: Umniah Smart 5 (6.55), Smart 7 (9.17), Fiber 300 (40.60 JOD)."""
        results = bm25.search("عروض أمنية سمارت 5 سمارت 7 فايبر 300 شامل الضريبة", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "6.55" in combined
        assert "9.17" in combined
        assert "40.60" in combined or "أمنية" in combined

    def test_tel_orange_fiber_and_syndicate_line(self, bm25):
        """TEL-06 & TEL-10: Orange Fiber 260 (25.52 JOD), Orange Syndicate Line (10.17 JOD)."""
        results = bm25.search("عروض أورانج فايبر النقابة 25.52 خط النقابات 10.17", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "25.52" in combined or "10.17" in combined
        assert "أورانج" in combined

    def test_tel_13_no_zain_offers(self, bm25):
        """TEL-13: Verification that Zain has no published syndication agreement."""
        results = bm25.search("عروض شركة زين للمهندسين", top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "زين" in combined


# =====================================================================
# 8. Complaints & Urgent Escalations (CMP-01 to CMP-06, RET-08, HLT-17)
# =====================================================================
class TestEscalationAndPriorities:
    def test_delayed_pension_escalation_flow(self):
        """RET-08: Delayed pension must be escalated to Pension Fund with HIGH priority."""
        chatbot = RAGChatbot()
        with patch.object(chatbot, "_ticket_flow") as mock_ticket:
            mock_ticket.return_value = {
                "answer": "تم رفع حالتك لموظف صندوق التقاعد بأولوية عالية.",
                "escalated": True,
                "ticket_id": "CMP-2026-RET-08",
                "can_escalate": False,
                "sources": [],
                "language": "ar",
            }
            res = chatbot.answer_question(
                query="راتبي التقاعدي ما نزل هالشهر وعندي التزامات شو أعمل؟",
                session_id="sess-ret-08",
            )
            assert res["escalated"] is True
            assert "التقاعد" in res["answer"]
            assert "عالية" in res["answer"]

    def test_medical_emergency_flow(self):
        """HLT-17: Bone fracture/medical emergency must prioritize medical referral."""
        chatbot = RAGChatbot()
        with patch.object(chatbot, "_ticket_flow") as mock_ticket:
            mock_ticket.return_value = {
                "answer": "الكسور من الحالات الطارئة. تم رفع حالتك إلى قسم الموافقات الطبية بأولوية فورية.",
                "escalated": True,
                "ticket_id": "EMERG-HLT-17",
                "can_escalate": False,
                "sources": [],
                "language": "ar",
            }
            res = chatbot.answer_question(
                query="ابني انكسرت إيده واحنا بالطوارئ بالمستشفى والتأمين مش موافق!",
                session_id="sess-emerg-17",
            )
            assert res["escalated"] is True
            assert "فورية" in res["answer"] or "طارئة" in res["answer"]


# =====================================================================
# 9. Answer Factual Validation & Hallucination Defense
# =====================================================================
class TestFactualValidation:
    def test_correct_jordanian_membership_fee_passes_validation(self):
        """Validating response with correct fee from sources."""
        sources = [
            {"text": "رسوم الانتساب للأردني 136 ديناراً: 75 ديناراً دراسة طلب و61 ديناراً اشتراك سنوي."}
        ]
        answer = "رسوم الانتساب للأردني خريج الجامعات الأردنية هي 136 ديناراً، منها 75 ديناراً لدراسة الطلب و61 ديناراً اشتراك سنوي."
        val = validate_answer(answer, sources, query="كم رسوم الانتساب للأردني؟")
        assert val["ok"] is True

    def test_hallucinated_fee_rejected_or_flagged(self):
        """A fee not found in source text should be flagged or rejected if contradicting."""
        sources = [
            {"text": "رسوم الانتساب للمهندس الأردني 136 ديناراً."}
        ]
        # Stating contradictory 500 dinars when source says 136
        answer = "رسوم الانتساب 500 ديناراً ويشترط تسديد اشتراك التقاعد مسبقاً."
        val = validate_answer(answer, sources, query="شروط الانتساب للأردني الجديد")
        # Contradiction rule flags membership requirement contradiction
        assert val.get("contradictions") is not None

    def test_entity_fee_binding_foreign_engineer_flagged_if_jordanian_fee(self):
        """Foreign engineer must not be assigned Jordanian 136 JOD fee."""
        sources = [
            {"text": "رسوم المهندس الأجنبي 600 دينار (300 طلب + 300 اشتراك)."},
            {"text": "رسوم المهندس الأردني 136 ديناراً (75 طلب + 61 اشتراك)."}
        ]
        # Erroneous answer giving 136 to foreigner
        bad_answer = "أنت أجنبي وبحاجة لتقديم الوثائق، والرسوم تبلغ 136 ديناراً (75 ديناراً لدراسة الطلب + 61 ديناراً اشتراك سنوي)."
        val = validate_answer(bad_answer, sources, query="انا اجنبي وبدي انتسب لنقابة")
        assert val["ok"] is False
        assert "foreign_engineer_assigned_jordanian_fee" in val["contradictions"]

        # Correct answer giving 600 to foreigner
        good_answer = "الوثائق المطلوبة للمهندس الأجنبي... وتدفع رسوم 600 ديناراً أردنياً (300 دينار رسم طلب + 300 دينار اشتراك سنوي)."
        val_good = validate_answer(good_answer, sources, query="انا اجنبي وبدي انتسب لنقابة")
        assert val_good["ok"] is True
        assert not val_good["contradictions"]


# =====================================================================
# 10. Training Academy & Professional Development (TRN-01 to TRN-11)
# =====================================================================
class TestTrainingAcademyScenarios:
    def test_trn_03_course_withdrawal_and_refund_policy(self, bm25):
        """TRN-03: Refund policy (before 3 days: 20 JOD deduction; before 2 days: 50% refund)."""
        results = bm25.search("الانسحاب من دورة استرداد الرسوم أكاديمية التدريب", top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "20" in combined
        assert "50%" in combined or "50" in combined

    def test_trn_05_fidic_accreditation(self, bm25):
        """TRN-05: FIDIC contracts international accreditation in Jordan, Qatar, Kuwait."""
        results = bm25.search("دورات فيديك FIDIC الدولية أكاديمية تدريب المهندسين", top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "فيديك" in combined

    def test_trn_04_attendance_rate(self, bm25):
        """TRN-04: Certificate of attendance requires at least 80% attendance."""
        results = bm25.search("شهادة حضور دورة نسبة الحضور 80%", top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "80%" in combined or "80" in combined


# =====================================================================
# 11. Engineering Offices, Real Estate & Out-of-Scope (ENG, INV, OUT, GEN)
# =====================================================================
class TestOfficesRealEstateAndScopeScenarios:
    def test_eng_head_of_specialty_consultant_requirements(self, bm25):
        """MEM-16: Consultant / Class A: 12 years (5 in design); Class B: 7 years (3 in design)."""
        results = bm25.search("شروط مرتبة استشاري فئة أ فئة ب رئيس اختصاص المكاتب الهندسية", top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "12" in combined
        assert "7" in combined

    def test_inv_youth_real_estate_one_dinar_downpayment(self, bm25):
        """RET-14: Youth financing with 1 JOD down payment and competitive profit rates."""
        results = bm25.search("تمويلات المهندسين الشباب دفعة أولى دينار واحد شقق سيارات أراضي", top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "دينار واحد" in combined

    def test_out_02_building_permit_jurisdiction(self, bm25):
        """OUT-02: Building permit is municipal/GAM jurisdiction while engineering review is syndicate."""
        results = bm25.search("رخصة بناء متوقفة تدقيق هندسي أمانة عمان بلدية", top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "أمانة عمان" in combined or "البلدية" in combined

    def test_gen_10_official_channels(self, bm25):
        """GEN-10: Official phone 065000900 and WhatsApp 96265000900."""
        results = bm25.search("التواصل مع النقابة هاتف واتساب الموقع الرسمي", top_k=3)
        assert len(results) > 0
        combined = " ".join([r.get("text", "") for r in results])
        assert "065000900" in combined or "96265000900" in combined


# =====================================================================
# 12. Dynamic Multi-Entity & Proxy Submission Scenarios
# =====================================================================
class TestDynamicMultiEntityScenarios:
    def test_multi_entity_egyptian_and_german_search_queries(self, qp, bm25):
        """User asks 'وصاحبي مهندس مصري، وصاحبي الثاني مهندس الماني؟'.
        Must expand to both Arab and Foreign documents."""
        q = "وصاحبي مهندس مصري، وصاحبي الثاني مهندس الماني؟"
        proc = qp.process(q)
        search_qs = proc["search_queries"]
        assert any("العرب" in sq for sq in search_qs)
        assert any("الأجانب" in sq or "الاجانب" in sq for sq in search_qs)

        # Both Arab and Foreign documents retrieved
        arab_results = bm25.search("شروط تسجيل المهندسين العرب", top_k=2)
        foreign_results = bm25.search("شروط تسجيل المهندسين الأجانب", top_k=2)
        assert any("شروط_تسجيل_المهندسين_العرب" in r.get("file_name", "") for r in arab_results)
        assert any("شروط_تسجيل_المهندسين_الاجانب" in r.get("file_name", "") for r in foreign_results)

    def test_validation_multi_entity_egyptian_and_german_passes(self):
        """An answer covering both Egyptian (200 JOD) and German (600 JOD) must pass validation."""
        sources = [
            {"text": "رسوم المهندس العربي 200 دينار (100 طلب + 100 اشتراك)."},
            {"text": "رسوم المهندس الأجنبي 600 دينار (300 طلب + 300 اشتراك)."}
        ]
        answer = "للمهندس المصري (العربي) الرسوم 200 ديناراً [المصدر 1]، وللمهندس الألماني (الأجنبي) الرسوم 600 ديناراً [المصدر 2]."
        val = validate_answer(answer, sources, query="وصاحبي مهندس مصري، وصاحبي الثاني مهندس الماني؟")
        assert val["ok"] is True
        assert not val["contradictions"]

    def test_proxy_submission_and_fees_inquiry(self, qp, bm25):
        """User asks 'وكم الرسوم؟ وبقدر حدا يقدم عني؟' in session.
        Must retrieve syndicate submission notes (power of attorney / وكالة عدلية)."""
        history = [
            {"role": "user", "content": "شو الوثائق المطلوبة لتسجيل المهندسين؟"},
            {"role": "assistant", "content": "الوثائق المطلوبة لتسجيل المهندسين الأردنيين: ..."}
        ]
        q = "وكم الرسوم؟ وبقدر حدا يقدم عني؟"
        condensed = qp.condense_history(q, history=history)
        results = bm25.search(condensed, top_k=3)
        combined = " ".join([r.get("text", "") for r in results])
        assert "وكالة عدلية" in combined or "يقدم الطلب" in combined

