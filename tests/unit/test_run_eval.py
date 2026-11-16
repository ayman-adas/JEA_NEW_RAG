"""The scenario evaluation runner with a fake engine and judge (no models, no tickets)."""
import pytest

from evaluation import run_eval
from src.assistant import engine as engine_mod
from src.assistant import flows as flows_mod


class _FakeEngine:
    def __init__(self):
        self.calls = []

    def _create_ticket(self, *a, **k):
        raise AssertionError("the real ticket path must be replaced during evaluation")

    def respond(self, message, history=None, session_id=None, user=None, exclude_flows=(), use_cache=True):
        self.calls.append((message, len(history or []), exclude_flows, use_cache))
        if "معلوماتية" in message:
            self._create_ticket({"department": "قسم القبول والتسجيل"}, None, history, session_id, user)
            return {"answer": "سأحول حالتك.", "action": "transfer_now", "sources": [],
                    "transfer": {"department": "قسم القبول والتسجيل"}, "verification": {"ok": True, "rounds": 1},
                    "timings": {"total": 10.0}}
        return {"answer": "الرسوم 136 ديناراً.", "action": "answer", "sources": [{"title": "شروط التسجيل"}],
                "verification": {"ok": True, "rounds": 1}, "timings": {"total": 20.0}}


@pytest.mark.unit
def test_scenarios_replay_and_summary(tmp_path, monkeypatch):
    from tests.unit.test_assistant import FLOWBOOK

    (tmp_path / "flows.md").write_text(FLOWBOOK, encoding="utf-8")
    library = flows_mod.FlowLibrary(flows_dir=tmp_path, use_dense=False)
    fake = _FakeEngine()
    monkeypatch.setattr(flows_mod, "get_flow_library", lambda: library)
    monkeypatch.setattr(engine_mod, "get_engine", lambda: fake)
    monkeypatch.setattr(run_eval, "_judge", lambda flow, turns: {"verdict": "pass", "comment": ""})

    args = run_eval._parse_args(["--holdout"])
    report = run_eval.run_scenarios(args)

    codes = [r["code"] for r in report["results"]]
    assert codes == ["MEM-01", "MEM-02", "MEM-03"]
    assert all(c[2] == (code,) and c[3] is False for c, code in zip(fake.calls, codes))
    handoff = next(r for r in report["results"] if r["code"] == "MEM-02")
    assert handoff["transfer_check"] is True and report["tickets_recorded"] == 1
    s = report["summary"]
    assert s["overall"]["pass"] == 3 and s["handoff_transfer_rate"] == 1.0
    assert s["answers_verified_rate"] == 1.0


@pytest.mark.unit
def test_default_mode_is_scenarios():
    assert run_eval._parse_args([]).mode == "scenarios"
    assert run_eval._parse_args(["--limit", "3"]).limit == 3
    assert run_eval._parse_args(["golden", "--k", "5"]).k == [5]
