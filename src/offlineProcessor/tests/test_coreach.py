"""M8: the layered CoReach construction, its table, and its artifact."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import z3
from src.automata.compile import compile_policy
from src.core.diagnostics import DiagnosticError
from src.offlineProcessor.baseline import SymbolicOracle
from src.offlineProcessor.cache import E_ARTIFACT_MISMATCH, ArtifactKey, load, save
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.step_relation import StepRelation
from src.onlineProcessor.slice_state import RegisterStore, SliceState
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

ROOT = Path(__file__).resolve().parents[3]


def build(source: str):
    policy = check(parse_policy(source))
    dfa = compile_policy(policy).dfa
    relation = StepRelation(policy, dfa)
    return policy, dfa, relation, compute_coreach(relation)


def reached(dfa, policy, events):
    """The configuration a sequence of events drives the policy to."""
    from src.ingest import decode_event
    from src.onlineProcessor.concrete_step import StepContext, concrete_step
    ctx = StepContext(policy, dfa)
    state = SliceState(dfa.initial)
    for text in events:
        result = concrete_step(state, decode_event(text, policy), ctx)
        assert result.accepted, result
        state = result.state
    return state


def ev(action: str, **payload) -> str:
    body = ", ".join(f'"{k}": {json.dumps(v)}' for k, v in payload.items())
    return f'{{"id": "t", "action": "{action}", "payload": {{{body}}}}}'


# --- the two rules the generated differential barely reaches ---------------------------

# Two routes to a legal ending from the same state: a one-step route that needs a == R, and
# a two-step route that needs a == G. A reverse BFS that marks a state "visited" once its
# entry is non-false keeps only the first route found — the short one — and answers "no"
# for a == G, where a completion exists.
TWO_ROUTES = """
policy TwoRoutes {
  id : String
  sort Color = { R, G, B }
  register a : Color
  event Bind[↓a]() well_formed true
  eventLabel Bind[↓a] matches Bind when true
  event P[↑a]() well_formed a == R
  eventLabel P[↑a] matches P when true
  event Q[↑a]() well_formed a == G
  eventLabel Q[↑a] matches Q when true
  event Z[]() well_formed true
  eventLabel Z[] matches Z when true
  formula F Bind[↓a] and (F P[↑a] or F(Q[↑a] and X F Z[]))
}
"""


@pytest.mark.parametrize("color,expected", [("R", "SAT"), ("G", "SAT"), ("B", "UNSAT")])
def test_alternative_routes_combine_by_disjunction_never_visited(color, expected):
    policy, dfa, _, table = build(TWO_ROUTES)
    state = reached(dfa, policy, [ev("Bind", a=color)])
    assert table.query(state.q, state.store.values) == expected


# A binding event constrains the value it writes (a == R); the continuation constrains the
# same register (a == G). Reading the upper layer's entry without renaming x@a to the fresh
# y@a decouples the two, and a contradiction becomes satisfiable.
LIFTED = """
policy Lifted {
  id : String
  sort Color = { R, G, B }
  register a : Color
  event Bind[↓a]() well_formed a == R
  eventLabel Bind[↓a] matches Bind when true
  event Need[↑a]() well_formed a == G
  eventLabel Need[↑a] matches Need when true
  formula F Bind[↓a] and G(Bind[↓a] implies F Need[↑a])
}
"""


def test_an_upward_step_links_the_bound_value_to_the_layer_above():
    policy, dfa, relation, table = build(LIFTED)
    assert table.query(dfa.initial, {}) == "UNSAT"
    assert SymbolicOracle(relation).check(SliceState(dfa.initial)).status == "UNSAT"


def test_rounds_reach_the_full_bound():
    """A same-layer path of exactly |Q| - 1 steps: one round fewer loses it."""
    from src.offlineProcessor.tests.test_baseline import CHAIN
    _, dfa, _, table = build(CHAIN)
    assert len(dfa.states) == 4
    assert table.query(dfa.initial, {}) == "SAT"


# --- the table ---------------------------------------------------------------------------

EXAMPLE = (ROOT / "examples" / "confirm_high_transfer.policy").read_text()


def test_the_table_has_one_entry_per_state_and_table_mask():
    policy, dfa, relation, table = build(EXAMPLE)
    assert len(table.entries) == len(dfa.states) * len(relation.reachable)
    full = compute_coreach(StepRelation(policy, dfa, reachable_only=False))
    assert len(full.entries) == len(dfa.states) * 2 ** len(relation.registers)


def test_entries_stay_parameterised():
    """At least one entry is neither valid nor unsatisfiable: it depends on stored values.
    A construction that collapsed entries to booleans would fail this."""
    from tests.test_extendability_regressions import SMALL_CONFIRM
    _, dfa, _, table = build(SMALL_CONFIRM)
    owing = dfa.step(dfa.initial, {"Transfer", "Big"})         # after a big transfer
    entry = table.template(owing, frozenset({"amount"}))
    assert z3.Solver().check(entry) == z3.sat
    assert z3.Solver().check(z3.Not(entry)) == z3.sat
    assert table.query(owing, {"amount": Decimal(500)}) == "SAT"
    assert table.query(owing, {"amount": Decimal(5000)}) == "UNSAT"


def test_optimised_and_unoptimised_tables_are_equivalent():
    """Early stopping may save rounds; it may never change an entry's meaning."""
    for source in (EXAMPLE, TWO_ROUTES, LIFTED):
        policy = check(parse_policy(source))
        relation = StepRelation(policy, compile_policy(policy).dfa)
        fast = compute_coreach(relation, optimize=True)
        slow = compute_coreach(StepRelation(policy, relation.dfa), optimize=False)
        for key in fast.entries:
            assert z3.Solver().check(fast.entries[key] != slow.entries[key]) == z3.unsat


def test_the_example_policy_agrees_with_the_symbolic_oracle():
    policy, dfa, relation, table = build(EXAMPLE)
    oracle = SymbolicOracle(relation)
    for store in ({}, {"amount": Decimal(5000), "path": "/accounts/1/transfers"}):
        for q in dfa.states:
            state = SliceState(q, RegisterStore(store))
            assert table.query(q, store) == oracle.check(state, with_witness=False).status


def test_the_past_example_compiles_and_answers():
    source = (ROOT / "examples" / "approve_before_pay.policy").read_text()
    policy, dfa, relation, table = build(source)
    oracle = SymbolicOracle(relation)
    for q in dfa.states:
        for store in ({}, {"account": "acct-7"}):
            state = SliceState(q, RegisterStore(store))
            assert table.query(q, store) == oracle.check(state, with_witness=False).status


# --- the artifact --------------------------------------------------------------------------


def test_the_artifact_round_trips_to_equivalent_formulas(tmp_path):
    _, _, _, table = build(EXAMPLE)
    key = ArtifactKey.of(EXAMPLE)
    save(table, key, tmp_path / "t.json")
    back = load(tmp_path / "t.json", key)
    assert back.entries.keys() == table.entries.keys()
    for k in table.entries:
        assert z3.Solver().check(table.entries[k] != back.entries[k]) == z3.unsat


def test_a_stale_artifact_is_refused(tmp_path):
    _, _, _, table = build(EXAMPLE)
    save(table, ArtifactKey.of(EXAMPLE), tmp_path / "t.json")
    with pytest.raises(DiagnosticError) as exc:
        load(tmp_path / "t.json", ArtifactKey.of(EXAMPLE + "\n// edited"))
    assert exc.value.codes == (E_ARTIFACT_MISMATCH,)
    assert "policy_hash" in str(exc.value)


def test_the_artifact_serves_another_process_without_the_compiler(tmp_path):
    """Spec §10.7 / plan §6.4: built in one process, queried in another, no Spot, no parser."""
    from tests.test_extendability_regressions import SMALL_CONFIRM
    _, dfa, _, table = build(SMALL_CONFIRM)
    owing = dfa.step(dfa.initial, {"Transfer", "Big"})         # after a big transfer
    key = ArtifactKey.of(SMALL_CONFIRM)
    save(table, key, tmp_path / "t.json")
    probe = f"""
import sys
from decimal import Decimal
from src.offlineProcessor.cache import ArtifactKey, load
table = load({str(tmp_path / 't.json')!r}, ArtifactKey({key.policy_hash!r}))
print(table.query({owing}, {{"amount": Decimal(500)}}),
      table.query({owing}, {{"amount": Decimal(5000)}}))
heavy = [m for m in sys.modules if m.startswith(("spot", "src.parser", "src.automata"))]
print(heavy)
"""
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         cwd=ROOT, check=True).stdout.split("\n")
    assert out[0] == "SAT UNSAT"
    assert out[1] == "[]"
