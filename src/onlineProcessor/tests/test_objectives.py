"""M9b in the monitor: asking a slice about a goal, and requiring one of a candidate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.automata.compile import compile_policy
from src.offlineProcessor.objective import Eventually, WithinK
from src.onlineProcessor.monitor import E_OBJECTIVE_UNREACHABLE, Monitor, build
from src.onlineProcessor.result import Decision
from src.onlineProcessor.slice_state import SliceTable
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

ROOT = Path(__file__).resolve().parents[3]
K_MAX = 5


@pytest.fixture(scope="module")
def compiled():
    policy = check(parse_policy((ROOT / "examples" / "countdown.policy").read_text()))
    return policy, compile_policy(policy)


@pytest.fixture(scope="module")
def built(compiled):
    policy, automaton = compiled
    objectives = (Eventually("Fire"), *(WithinK("Fire", k) for k in range(K_MAX + 1)))
    return build(policy, automaton, objectives=objectives)


@pytest.fixture
def monitor(built):
    """A fresh monitor per test over the tables built once for the module."""
    return Monitor(built.ctx, built.extendability, SliceTable(built.ctx.dfa.initial),
                   structural=built.structural, objectives=dict(built.objectives))


def ev(action: str, slice_id: str = "s", **payload) -> str:
    return json.dumps({"id": slice_id, "action": action, "payload": payload})


def test_the_deadline_counts_down_as_steps_arrive(monitor):
    assert monitor.deadline("s", "Fire", K_MAX).k == 5       # Start, Step x3, Fire
    assert monitor.check_candidate(ev("Start", c="G")).accepted
    for expected in (4, 3, 2, 1):
        assert monitor.deadline("s", "Fire", K_MAX).k == expected
        assert monitor.check_candidate(ev("Step")).accepted
    assert monitor.deadline("s", "Fire", K_MAX).k == 1
    assert monitor.check_candidate(ev("Fire", c="G")).accepted


def test_a_short_horizon_reports_no_deadline_rather_than_a_wrong_one(monitor):
    answer = monitor.deadline("s", "Fire", 4)
    assert answer.k is None and not answer.unknown


def test_the_stored_value_rules_the_goal_out_without_breaking_the_policy(monitor):
    assert monitor.check_candidate(ev("Start", c="R")).accepted     # plain S5: fine
    assert monitor.possible("s", Eventually("Fire")) is False
    assert monitor.deadline("s", "Fire", K_MAX).k is None


def test_slices_answer_independently(monitor):
    monitor.check_candidate(ev("Start", "red", c="R"))
    monitor.check_candidate(ev("Start", "green", c="G"))
    assert monitor.possible("red", "Eventually(Fire)") is False
    assert monitor.possible("green", "Eventually(Fire)") is True
    assert monitor.possible("fresh", "Eventually(Fire)") is True


def test_requiring_a_goal_rejects_a_candidate_that_forecloses_it(monitor):
    before = monitor.table
    result = monitor.check_candidate(ev("Start", c="R"), require=Eventually("Fire"))
    assert result.decision == Decision.REJECT_TEMPORAL and result.stage == "S5"
    assert result.codes == (E_OBJECTIVE_UNREACHABLE,)
    assert "Eventually(Fire)" in result.render()
    assert monitor.table is before and monitor.history == []
    assert monitor.check_candidate(ev("Start", c="G"), require=Eventually("Fire")).accepted


def test_requiring_a_deadline(monitor):
    """Within 4 of *after* Start: Step x3 then Fire. Within 3 is one too few."""
    assert not monitor.check_candidate(ev("Start", c="G"), require="WithinK(Fire,3)").accepted
    assert monitor.check_candidate(ev("Start", c="G"), require="WithinK(Fire,4)").accepted


def test_a_policy_violation_is_still_reported_as_one(monitor):
    """The goal is checked after plain S5, so a candidate that breaks the policy is not
    blamed on the goal."""
    result = monitor.check_candidate(ev("Fire", c="G"), require=Eventually("Fire"))
    assert result.decision == Decision.REJECT_BINDING


def test_an_unregistered_objective_is_a_programming_error(monitor):
    with pytest.raises(KeyError, match="not registered"):
        monitor.possible("s", WithinK("Fire", 9))
    with pytest.raises(KeyError, match="not registered"):
        monitor.check_candidate(ev("Step"), require="Eventually(Step)")


def test_objective_answers_go_through_the_memo(monitor):
    monitor.deadline("s", "Fire", K_MAX)
    stats = monitor.memo_stats()["WithinK(Fire,5)"]
    hits, calls = stats.hits, stats.solver_calls
    monitor.deadline("s", "Fire", K_MAX)
    assert stats.hits == hits + 1 and stats.solver_calls == calls
