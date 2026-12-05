"""Resilience tests: ticket outbox re-send, upstream circuit breaker, scenario status overrides."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.assistant.flows import HANDOFF, NEEDS_CONFIRMATION, PUBLISHED, FlowLibrary
from src.cache_db.ticket_registry import TicketRegistry
from src.core.circuit_breaker import CircuitBreaker


@pytest.mark.unit
class TestCircuitBreaker:
    def test_opens_after_threshold_and_recovers_after_timeout(self, monkeypatch):
        import src.core.circuit_breaker as cb_mod

        clock = {"t": 1000.0}
        monkeypatch.setattr(cb_mod.time, "monotonic", lambda: clock["t"])
        cb = CircuitBreaker("x", failure_threshold=2, reset_timeout=30)
        assert cb.allow()
        cb.record_failure()
        assert cb.allow()
        cb.record_failure()
        assert not cb.allow() and cb.state()["state"] == "open"
        clock["t"] += 31
        assert cb.allow()            # half-open trial
        assert not cb.allow()        # only one trial at a time
        cb.record_success()
        assert cb.allow() and cb.state()["state"] == "closed"

    def test_personal_lookup_fails_fast_when_circuit_open(self, monkeypatch):
        from src.services import jea_user_query_service as svc

        breaker = CircuitBreaker("t", failure_threshold=1, reset_timeout=60)
        breaker.record_failure()
        monkeypatch.setattr(svc, "UPSTREAM_BREAKER", breaker)
        service = svc.JeaUserQueryService()
        calls = MagicMock()
        monkeypatch.setattr(service, "get_financial_inquiry", calls)
        res = service.handle_personal_inquiry(
            query="كم علي ذمم؟", user_context={"engineer_number": "12345"}, intent="financial")
        assert res["type"] == "error"
        calls.assert_not_called()


@pytest.mark.unit
class TestTicketOutbox:
    def test_pending_ticket_is_resent_when_backend_recovers(self, tmp_path: Path, monkeypatch):
        from src.services import backend_client as bc

        reg = TicketRegistry(db_path=tmp_path / "t.db")
        monkeypatch.setattr(bc, "ticket_registry", reg)
        monkeypatch.setattr(bc, "TICKETING_ENABLED", True)

        class Down:
            def post(self, *a, **k):
                raise ConnectionError("backend down")

        client = bc.BackendTicketingClient(base_url="http://backend.invalid", bypass_token="tok")
        client.session = Down()
        res = client.create_internal_ticket(title="شكوى", content="تفاصيل", user_phone="0791234567",
                                            session_id="s1", service_category_id="الاستعلامات العامة")
        assert res["success"] and res["fallback"]
        assert [t["sync_state"] for t in reg.list_pending_sync()] == ["pending"]

        # still down: stays pending and the attempt is counted
        stats = client.retry_pending_tickets()
        assert stats["failed"] == 1 and reg.count_by_sync_state() == {"pending": 1}

        class Up:
            def post(self, url, **k):
                resp = MagicMock(status_code=201, content=b"x")
                resp.json.return_value = {"data": {"ticketCode": 4455}}
                return resp

        client.session = Up()
        stats = client.retry_pending_tickets()
        assert stats["synced"] == 1
        assert reg.count_by_sync_state() == {"synced": 1}
        assert reg.list_pending_sync() == []

    def test_ticket_gives_up_after_max_attempts(self, tmp_path: Path):
        reg = TicketRegistry(db_path=tmp_path / "t2.db")
        rec = reg.create_ticket(title="a", content="b", reference_id="TCK-1", sync_state="pending")
        for _ in range(reg.MAX_SYNC_ATTEMPTS):
            reg.record_sync_failure(rec["id"])
        assert reg.count_by_sync_state() == {"failed": 1}


@pytest.mark.unit
class TestScenarioStatusOverrides:
    DOC = (
        "## 1. الصحة\n\n"
        "### HLT-99 سؤال تجريبي [يلزم تأكيد النقابة]\n"
        "- **العضو:** كم رسوم الخدمة التجريبية؟\n"
        "- **المساعد:** الرسوم 10 دنانير.\n"
    )

    def test_guild_confirmation_promotes_scenario_without_editing_document(self, tmp_path: Path):
        (tmp_path / "s.md").write_text(self.DOC, encoding="utf-8")
        lib = FlowLibrary(flows_dir=tmp_path, use_dense=False)
        assert lib.get("HLT-99").status == NEEDS_CONFIRMATION

        (tmp_path / "status_overrides.json").write_text(json.dumps({"HLT-99": "published", "X": "bogus"}))
        lib.reload()
        assert lib.get("HLT-99").status == PUBLISHED and lib.get("HLT-99").citable

        (tmp_path / "status_overrides.json").write_text(json.dumps({"HLT-99": HANDOFF}))
        lib.reload()
        assert lib.get("HLT-99").status == HANDOFF
