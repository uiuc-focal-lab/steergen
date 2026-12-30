"""F6: the guard's feedback as a game, behind `strategies` (off by default).

With the flag, over a game artifact, a refused agent call is told with the answer that spoils
it, the plan that gets it accepted whatever the tools return, and the calls the strict guard
accepts now — never a tool result as a step. Without it, feedback is what it always was.
"""

from __future__ import annotations

import json

import pytest
from src import api
from src.artifact.bundle import from_document, to_document
from src.core.events import RawEvent
from src.explain.render_llm import fixes, to_dict, to_prose
from tests.test_game_artifact import BOOKING
from tests.test_game_strategy import TRIP


def _event(action):
    return RawEvent("s", action, {}, {})


@pytest.fixture(scope="module")
def booking():
    # through the document, as a guard loads it
    return from_document(to_document(api.compile_policy(BOOKING, semantics="game", k_max=3)))


@pytest.fixture(scope="module")
def trip():
    return api.compile_policy(TRIP, semantics="game", k_max=3)


def _refused(artifact, action, **options):
    monitor = api.open_monitor(artifact, **options)
    result = monitor.check_event(_event(action))
    assert not result.accepted
    return result.feedback


def test_off_by_default(booking):
    feedback = _refused(booking, "book")
    assert feedback.strategy is None
    assert "game" not in to_dict(feedback)


def test_the_spoiling_answer_and_the_plan(booking):
    feedback = _refused(booking, "book", strategies=True)
    st = feedback.strategy
    assert st.spoiler is not None and st.spoiler.action == "failed"
    assert st.k == 2
    assert [c.move.action for c in st.plan.root.choices] == ["done"]
    assert feedback.outcome is None              # no cooperative "do first" paths
    assert {a.action for a in feedback.alternatives} == {"done"}
    prose = to_prose(feedback)
    assert "may be answered with failed()" in prose
    assert "booked" not in prose                 # a result is never offered as a step
    assert fixes(feedback) == ("follow the plan: first done(); then continue with the plan",)
    game = to_dict(feedback)["game"]
    assert game["spoiling_answer"]["event"]["action"] == "failed"
    assert game["guaranteed_within_calls"] == 2
    assert game["strategy"]["plan"]["choices"][0]["action"] == "done"
    json.dumps(to_dict(feedback))                # JSON-ready


def test_the_plan_branches_on_the_answer(trip):
    feedback = _refused(trip, "book", strategies=True)
    st = feedback.strategy
    assert st.spoiler is None and feedback.stage == "S4"
    assert st.k == 3
    (first,) = st.plan.root.choices
    assert first.move.action == "check" and len(first.answers) == 2
    prose = to_prose(feedback)
    assert "returns measured with dist <= 500" in prose
    assert "returns measured with dist > 500" in prose
    assert "no sequence of actions can reach a legal ending" in prose
    safe = {a.action for a in feedback.alternatives}
    assert safe == {"check", "escalate", "waive", "End"}     # no result, all strict
    assert fixes(feedback)[0].startswith("follow the plan: first check(); then continue by "
                                         "what the tool returns")


def test_first_move_only(trip):
    feedback = _refused(trip, "book", strategies=True, strategy_depth=1)
    assert not feedback.strategy.plan.complete
    assert "still guaranteed within" in to_prose(feedback)


def test_strategies_need_a_game_artifact():
    coop = api.compile_policy(BOOKING, k_max=1)
    with pytest.raises(ValueError, match="game artifact"):
        api.open_monitor(coop, strategies=True)


def test_the_guard_refuses_strategies_without_game_semantics(tmp_path):
    from src.guard import load_monitors
    policy = tmp_path / "b.policy"
    policy.write_text(BOOKING)
    with pytest.raises(ValueError, match="semantics='game'"):
        load_monitors({"b": policy}, {"b": tmp_path / "b.json"}, k_max={"b": 1},
                      strategies=True)


def test_bindings_behind_their_own_flag():
    from tests.test_game_strategy import SEEN, SEEN_HISTORY
    artifact = api.compile_policy(SEEN, semantics="game", k_max=2)
    for bindings in (False, True):
        monitor = api.open_monitor(artifact, strategies=True, strategy_bindings=bindings)
        for event in SEEN_HISTORY:
            assert monitor.check_event(event).accepted
        result = monitor.check_event(_event("go"))
        assert not result.accepted
        prose = to_prose(result.feedback)
        answers = to_dict(result.feedback)["game"]["strategy"]["plan"]["choices"][0]["answers"]
        if bindings:
            assert "returns saw [value already in seen]:" in prose
            assert {a["binds"] for a in answers} == {"adds a new value to seen",
                                                     "value already in seen"}
        else:
            assert "[" not in prose.split("## Plan")[1].split("##")[0]
            assert all("binds" not in a for a in answers)
