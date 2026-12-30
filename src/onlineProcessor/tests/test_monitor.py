"""The staged pipeline of §6.1: one decision per stage, and nothing commits early."""

from __future__ import annotations

import pytest

from src.automata.analysis import can_reach_terminal, dead_states
from src.automata.compile import compile_policy
from src.onlineProcessor.monitor import StructuralExtendability, build
from src.onlineProcessor.result import (
    LOCAL_DECISIONS,
    Decision,
    spec_decision,
)
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

from .test_concrete_step import POLICY_SRC


@pytest.fixture
def monitor():
    policy = check(parse_policy(POLICY_SRC))
    return build(policy, compile_policy(policy))


GOOD = ('{"id": "t", "action": "Transfer", "payload": {"amount": 5000, "path": "/a"},'
        ' "locals": {"limit": 1000, "ch": "Wire"}}')
CONFIRM = '{"id": "t", "action": "Confirm", "payload": {"amount": 5000}}'


# --- one stage per failure kind ---------------------------------------------------


@pytest.mark.parametrize("reply,expected,stage", [
    ("not json at all", Decision.REJECT_SYNTAX, "S1"),
    ('{"id": "t", "action": "Transfer", "payload": {"amount": "lots", "path": "/a"},'
     ' "locals": {"limit": 1, "ch": "Wire"}}', Decision.REJECT_SHAPE, "S2"),
    ('{"id": "t", "action": "Confirm", "payload": {"amount": 1}}',
     Decision.REJECT_BINDING, "S3a"),
    ('{"id": "t", "action": "Transfer", "payload": {"amount": 0, "path": "/a"},'
     ' "locals": {"limit": 1, "ch": "Wire"}}', Decision.REJECT_LOCAL, "S3b"),
])
def test_each_failure_stops_at_its_own_stage(monitor, reply, expected, stage):
    result = monitor.check_candidate(reply)
    assert result.decision is expected
    assert result.stage == stage


def test_a_good_event_is_accepted_and_committed(monitor):
    result = monitor.check_candidate(GOOD)
    assert result.accepted
    assert monitor.state_of("t").bound == {"amount", "path"}
    assert len(monitor.history) == 1


@pytest.mark.parametrize("reply", [
    "not json",
    '{"id": "t", "action": "Nope", "payload": {}}',
    '{"id": "t", "action": "Confirm", "payload": {"amount": 1}}',
    '{"id": "t", "action": "Transfer", "payload": {"amount": 0, "path": "/a"},'
    ' "locals": {"limit": 1, "ch": "Wire"}}',
])
def test_a_rejection_never_mutates_the_monitor(monitor, reply):
    """The property the whole staging exists to preserve."""
    before = monitor.table
    result = monitor.check_candidate(reply)
    assert not result.accepted
    assert monitor.table is before
    assert monitor.history == []


def test_the_earliest_failing_stage_wins(monitor):
    """An event that is wrong at S2 and would also be wrong at S3b reports S2, because S2
    can say something S3b no longer can."""
    result = monitor.check_candidate(
        '{"id": "t", "action": "Transfer", "payload": {"amount": "zero", "path": "/a"},'
        ' "locals": {"limit": 1, "ch": "Wire"}}')
    assert result.decision is Decision.REJECT_SHAPE


# --- the refinement is only a refinement ------------------------------------------


def test_folding_the_stages_recovers_the_specs_two_outcomes(monitor):
    """§6.1 [DEVIATION]: four codes where the spec has one, and they must fold back."""
    replies = [
        "not json",
        '{"id": "t", "action": "Transfer", "payload": {"amount": "lots", "path": "/a"},'
        ' "locals": {"limit": 1, "ch": "Wire"}}',
        '{"id": "t", "action": "Confirm", "payload": {"amount": 1}}',
        '{"id": "t", "action": "Transfer", "payload": {"amount": 0, "path": "/a"},'
        ' "locals": {"limit": 1, "ch": "Wire"}}',
    ]
    decisions = [monitor.check_candidate(r).decision for r in replies]
    assert set(decisions) == LOCAL_DECISIONS
    assert {spec_decision(d) for d in decisions} == {"REJECT_LOCAL"}


def test_spec_decision_leaves_the_temporal_outcome_alone():
    assert spec_decision(Decision.REJECT_TEMPORAL) == "REJECT_TEMPORAL"
    assert spec_decision(Decision.ACCEPT) == "ACCEPT"


# --- S4: the structural check -----------------------------------------------------


def test_the_default_monitor_is_exact(monitor):
    assert monitor.exact is True


def test_the_structural_check_is_declared_inexact():
    """It may only accept: a graph with no path is a real rejection, a path is not yet a
    guarantee, so the monitor says so rather than pretending."""
    policy = check(parse_policy(POLICY_SRC))
    structural = build(policy, compile_policy(policy), exact=False)
    assert structural.exact is False
    assert structural.extendability.exact is False


def test_a_dead_end_is_rejected_without_a_solver():
    """`A U B` sinks once A stops holding without B; no data can create that path."""
    from src.automata.compile import compile_formula
    from src.parser.parse import parse_formula
    compiled = compile_formula(parse_formula("A[] U B[]"), frozenset({"A", "B"}))
    viable = can_reach_terminal(compiled.dfa)
    assert dead_states(compiled.dfa)
    assert not viable >= frozenset(compiled.dfa.states)


def test_structural_extendability_reads_the_state(monitor):
    ext = StructuralExtendability(frozenset({0}))
    assert ext.viable(monitor.state_of("t")) == (monitor.state_of("t").q == 0)


# --- global End -------------------------------------------------------------------


def test_end_is_rejected_while_an_obligation_is_open(monitor):
    assert monitor.check_candidate(GOOD).accepted
    result = monitor.check_end()
    assert result.decision is Decision.REJECT_END
    assert "cannot end here" in result.render()


def test_end_is_accepted_once_every_slice_can_terminate(monitor):
    assert monitor.check_candidate(GOOD).accepted
    assert monitor.check_candidate(CONFIRM).accepted
    assert monitor.check_end().accepted


def test_end_on_an_untouched_monitor_is_accepted(monitor):
    assert monitor.check_end().accepted


# --- multiple slices --------------------------------------------------------------


def test_slices_advance_independently(monitor):
    assert monitor.check_candidate(GOOD).accepted
    other = GOOD.replace('"id": "t"', '"id": "u"').replace("5000", "42")
    assert monitor.check_candidate(other).accepted
    assert monitor.state_of("t").store["amount"] != monitor.state_of("u").store["amount"]
    assert monitor.table.active == ("t", "u")


def test_a_rebind_in_one_slice_does_not_touch_another(monitor):
    assert monitor.check_candidate(GOOD).accepted
    conflict = GOOD.replace("5000", "1")
    assert not monitor.check_candidate(conflict).accepted
    assert monitor.state_of("u").bound == frozenset()


def test_a_structural_dead_end_is_rejected_at_S4_without_the_table():
    """`G(A implies O B)`: an A before any B lands in a sink no data can leave."""
    from src.onlineProcessor.monitor import build as build_monitor
    source = """
policy PastSink {
  id : String
  event A[]() well_formed true
  eventLabel A[] matches A when true
  event B[]() well_formed true
  eventLabel B[] matches B when true
  formula G(A[] implies O B[])
}"""
    policy = check(parse_policy(source))
    monitor = build_monitor(policy, compile_policy(policy))
    result = monitor.check_candidate('{"id": "t", "action": "A"}')
    assert result.decision is Decision.REJECT_TEMPORAL
    assert result.stage == "S4"
