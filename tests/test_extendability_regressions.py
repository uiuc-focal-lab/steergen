"""Extendability cases that need *data*, not just the automaton graph.

The structural check (S4) asks whether the graph has a path to a legal ending and ignores
the stored values. These are the cases it gets wrong, so they are the first check that M8's
`CoReach` does its job.

History: the rejecting case was written before M8 as `xfail(strict=True)`. When M8 landed it
started passing, strict mode failed the suite, and the marker was removed — which is how it
became this ordinary regression test. `test_the_structural_check_alone_gets_it_wrong` keeps
the reason it exists on record.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.automata.compile import compile_policy
from src.onlineProcessor.monitor import build
from src.onlineProcessor.result import Decision
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

# A Big transfer obliges a Confirm of the same amount, but Confirm is only well-formed below
# 1000. Registers are write-once, so once amount is bound at or above 1000 the obligation can
# never be discharged: the graph has the path, the data forbids every way of taking it.
SMALL_CONFIRM = """
policy SmallConfirm {
  id : String
  register amount : Real

  event Transfer[↓amount](local limit : Real)
    well_formed amount > 0
  eventLabel Transfer[↓amount] matches Transfer when true
  eventLabel Big[↓amount] matches Transfer when amount > limit

  event Confirm[↑amount]()
    well_formed amount < 1000
  eventLabel Confirm[↑amount] matches Confirm when true

  formula G(Big[↓amount] implies F Confirm[↑amount])
}
"""


@pytest.fixture
def monitor():
    policy = check(parse_policy(SMALL_CONFIRM))
    return build(policy, compile_policy(policy))


def transfer(amount, limit=100) -> str:
    return ('{"id": "t", "action": "Transfer", '
            f'"payload": {{"amount": {amount}}}, "locals": {{"limit": {limit}}}}}')


def test_an_obligation_the_stored_value_can_never_discharge_is_rejected(monitor):
    before = monitor.table
    result = monitor.check_candidate(transfer(5000))
    assert monitor.exact
    assert result.decision is Decision.REJECT_TEMPORAL
    assert result.stage == "S5"          # the structural check (S4) let it through
    assert "stored values: amount=5000" in result.render()
    assert monitor.table is before


def test_the_structural_check_alone_gets_it_wrong():
    """Why this file exists: without CoReach the same candidate is accepted."""
    policy = check(parse_policy(SMALL_CONFIRM))
    structural = build(policy, compile_policy(policy), exact=False)
    assert not structural.exact
    assert structural.check_candidate(transfer(5000)).accepted


def test_the_bounded_oracle_agrees(monitor):
    """M7 must reach the same verdicts independently of M8's layering."""
    from decimal import Decimal

    from src.offlineProcessor.baseline import SymbolicOracle
    from src.offlineProcessor.step_relation import StepRelation
    from src.onlineProcessor.slice_state import RegisterStore, SliceState

    dfa = monitor.ctx.dfa
    oracle = SymbolicOracle(StepRelation(monitor.ctx.policy, dfa))
    owing = dfa.step(dfa.initial, {"Transfer", "Big"})         # after a big transfer
    for amount, expected in ((500, "SAT"), (5000, "UNSAT")):
        state = SliceState(owing, RegisterStore({"amount": Decimal(amount)}))
        assert oracle.check(state).status == expected


def test_the_same_obligation_with_a_dischargeable_value_is_accepted(monitor):
    """Same automaton state and same register mask as the rejecting case, only the stored
    value differs. So a correct M8 cannot just return a boolean per (q, B): the entry has
    to stay a formula in the stored value."""
    assert monitor.check_candidate(transfer(500)).accepted
    assert monitor.check_candidate('{"id": "t", "action": "Confirm", '
                                   '"payload": {"amount": 500}}').accepted
    assert monitor.check_end().accepted


def test_no_obligation_no_constraint(monitor):
    """Not Big, so nothing is owed, so any amount is fine and the run can end right away."""
    assert monitor.check_candidate(transfer(5000, limit=10_000)).accepted
    assert monitor.check_end().accepted


def test_both_cases_land_in_the_same_symbolic_state(monitor):
    """The reason this pair is a good M8 test, checked rather than asserted in a comment:
    the candidate successors differ only in the stored value, never in (q, B)."""
    from src.ingest import decode_event
    from src.onlineProcessor.concrete_step import concrete_step

    start = monitor.state_of("t")
    ok = concrete_step(start, decode_event(transfer(500), monitor.ctx.policy), monitor.ctx)
    bad = concrete_step(start, decode_event(transfer(5000), monitor.ctx.policy), monitor.ctx)
    assert ok.state.q == bad.state.q
    assert ok.state.bound == bad.state.bound
    assert ok.state.store["amount"] != bad.state.store["amount"]


# --- open / close: a regex in well-formedness decides extendability -------------------

OPEN_CLOSE = (Path(__file__).resolve().parents[1] / "examples" / "open_close.policy").read_text()


def _file_event(slice_id: str, action: str, path: str) -> str:
    return json.dumps({"id": slice_id, "action": action, "payload": {"file": path}})


@pytest.fixture
def open_close():
    policy = check(parse_policy(OPEN_CLOSE))
    return build(policy, compile_policy(policy))


def test_open_close_t1_every_prefix_is_extendable(open_close):
    """Two slices, each holding one open file outside usr/: both can still be closed."""
    for event in (_file_event("1", "open", "abc/xyz.py"),
                  _file_event("2", "open", "axbbs/sss.py")):
        assert open_close.check_candidate(event).accepted
    # Extendable is not the same as finished: both obligations are still open.
    assert open_close.check_end().decision is Decision.REJECT_END


def test_open_close_t2_the_usr_open_is_not_extendable(open_close):
    """The first two actions are fine; opening a usr/ file can never be followed by a
    well-formed close, so the prefix stops being extendable and the candidate is rejected."""
    assert open_close.check_candidate(_file_event("1", "open", "docs/xyz.py")).accepted
    assert open_close.check_candidate(_file_event("1", "close", "docs/xyz.py")).accepted
    before = open_close.table
    result = open_close.check_candidate(_file_event("2", "open", "usr/sbbd.txt"))
    assert result.decision is Decision.REJECT_TEMPORAL
    assert result.stage == "S5"                 # the graph has the path; the data forbids it
    assert open_close.table is before           # slice 2 was never opened
    assert open_close.check_end().accepted      # slice 1 closed cleanly


def test_open_close_agrees_with_the_bounded_oracle(open_close):
    from src.offlineProcessor.baseline import SymbolicOracle, replays_to_end
    from src.offlineProcessor.step_relation import StepRelation
    from src.onlineProcessor.slice_state import RegisterStore, SliceState

    oracle = SymbolicOracle(StepRelation(open_close.ctx.policy, open_close.ctx.dfa))
    opened = open_close.ctx.dfa.step(open_close.ctx.dfa.initial, {"open"})
    for path, expected in (("abc/xyz.py", "SAT"), ("axbbs/sss.py", "SAT"),
                           ("docs/xyz.py", "SAT"), ("usr/sbbd.txt", "UNSAT"),
                           ("usr/", "UNSAT"), ("xusr/a", "SAT")):
        state = SliceState(opened, RegisterStore({"file": path}))
        result = oracle.check(state)
        assert result.status == expected, path
        assert open_close.extendability.table.query(opened, {"file": path}) == expected, path
        if result.is_sat:
            assert [e.action for e in result.witness] == ["close"]
            assert replays_to_end(state, result.witness, oracle.ctx)
