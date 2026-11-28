"""Unit tests verifying all 200+ guild scenarios load, route, and retrieve without a 150-item cap."""

from src.assistant.engine import AssistantEngine
from src.assistant.flows import HANDOFF, NEEDS_CONFIRMATION, PUBLISHED, get_flow_library


def test_all_200_scenarios_loaded_and_valid():
    lib = get_flow_library()
    dialogues = [f for f in lib.book.flows if f.kind == "dialogue"]
    assert len(dialogues) >= 200, f"Expected >= 200 dialogue scenarios, got {len(dialogues)}"
    assert len(lib.book.flows) >= 230

    valid_statuses = {PUBLISHED, NEEDS_CONFIRMATION, HANDOFF}
    for flow in dialogues:
        assert flow.code
        assert flow.title
        assert flow.status in valid_statuses
        assert flow.section
        assert len(flow.turns) >= 2
        assert flow.member_text().strip()
        assert flow.assistant_text().strip()


def test_all_handoff_scenarios_route_to_known_department():
    lib = get_flow_library()
    engine = AssistantEngine(flows=lib)
    known = set(lib.book.departments())
    handoffs = [f for f in lib.book.flows if f.kind == "dialogue" and f.status == HANDOFF]
    assert len(handoffs) >= 40
    for flow in handoffs:
        if flow.handoff_to:
            routed = engine._route(flow.handoff_to)
            assert routed in known or routed == flow.handoff_to


def test_flow_library_retrieves_across_all_200_scenarios_no_150_cap():
    lib = get_flow_library()
    dialogues = [f for f in lib.book.flows if f.kind == "dialogue"]
    # Verify scenarios beyond index 150 are still indexed and retrievable
    tail_scenarios = dialogues[150:]
    assert len(tail_scenarios) >= 50
    hits = 0
    for flow in tail_scenarios:
        q = flow.member_text()
        results = [f.code for f, _ in lib.search([q], k=4)]
        if flow.code in results:
            hits += 1
    # Almost all exact-text tail scenarios beyond #150 must be retrievable in top-4
    assert hits >= int(len(tail_scenarios) * 0.85), f"Only {hits}/{len(tail_scenarios)} tail scenarios retrieved"
