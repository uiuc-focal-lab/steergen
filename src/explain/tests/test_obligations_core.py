"""M9c.6: structural obligations (sound, data-blind) and blocking values (UNSAT cores).

Each structural claim is checked in the direction it is made, against the explicit oracle:
a *required* action is on every completion, a *forbidden* one on none, and `min_dist` never
exceeds the shortest completion. Each core is checked for soundness — its values alone
already rule out every completion — and for where each value came from.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import pytest
import z3
from tests.explain_policies import FINITE, OWNER_RELEASE, SMALL_CONFIRM
from tests.list_policy_generator import generate as generate_list
from tests.list_policy_generator import seeds as list_seeds
from tests.policy_generator import SLICE_IDS, generate

from src.core import theory_ast as T
from src.core.events import RawEvent
from src.explain.core_extract import (
    CORE,
    NO_VALUES,
    NOT_BLOCKED,
    STORED_EARLIER,
    THIS_EVENT,
    blocking_values,
)
from src.explain.tests.support import (
    action_oracle,
    after,
    configurations_for,
    oracle_for,
    setup,
)
from src.offlineProcessor.naming import slice_var, x_var
from src.offlineProcessor.objective import Reference
from src.onlineProcessor.concrete_step import concrete_step
from src.onlineProcessor.slice_state import RegisterStore, SliceState

_CLAIMS: Counter = Counter()


# --- obligations --------------------------------------------------------------------------


def test_a_big_transfer_obliges_a_confirm():
    policy, compiled, explainer = setup(SMALL_CONFIRM)
    start = SliceState(compiled.dfa.initial, RegisterStore(), "t")
    big = concrete_step(start, RawEvent("t", "Transfer", {"amount": 5000}, {"limit": 1}),
                        explainer.stepper.full).state
    owed = explainer.graph.at(big.q)
    assert owed.can_end and owed.min_dist == 1
    assert owed.required_actions == ("Confirm",) and "Confirm" in owed.required_labels
    here = explainer.graph.at(start.q)
    assert here.min_dist == 0 and here.required_actions == ()


@dataclass(frozen=True)
class _Avoid(Reference):
    """Never `item` (an action, or a label) — the exact question `required` approximates."""

    item: str
    kind: str

    def start(self):
        return True

    def advance(self, progress, labels):
        raise AssertionError("the oracle passes the action")

    def advance_event(self, progress, action, labels):
        hit = action == self.item if self.kind == "action" else self.item in labels
        return progress and not hit

    def done(self, progress):
        return progress


@dataclass(frozen=True)
class _Objective:
    reference: Reference


def check_obligations(source: str) -> None:
    policy, compiled, explainer = setup(source)
    dfa = compiled.dfa
    plain = oracle_for(explainer.policy, dfa)
    states = configurations_for(plain, SLICE_IDS[:1])
    for state in states:
        owed = explainer.graph.at(state.q)
        answer = plain.check(state)
        if not owed.can_end:
            assert not answer.is_sat, str(state)
            _CLAIMS["cannot end"] += 1
            continue
        if answer.is_sat:
            assert owed.min_dist <= len(answer.witness), str(state)
        for action in owed.required_actions:
            avoid = oracle_for(explainer.policy, dfa,
                                   objective=_Objective(_Avoid(action, "action")))
            assert not avoid.check(state).is_sat, (str(state), action)
            _CLAIMS["required action"] += 1
        for label in owed.required_labels:
            avoid = oracle_for(explainer.policy, dfa,
                                   objective=_Objective(_Avoid(label, "label")))
            assert not avoid.check(state).is_sat, (str(state), label)
            _CLAIMS["required label"] += 1
        for action in owed.forbidden_actions:
            assert not action_oracle(explainer, action).check(state).is_sat, \
                (str(state), action)
            _CLAIMS["forbidden action"] += 1


@pytest.mark.parametrize("seed", range(30))
def test_structural_obligations_are_sound_on_generated_policies(seed):
    check_obligations(generate(seed))


@pytest.mark.parametrize("seed", list_seeds())
def test_structural_obligations_are_sound_on_list_policies(seed):
    """M14: the graph is built over the list letter view, which may hold extra letters;
    extra edges keep every claim sound in the direction it is made."""
    check_obligations(generate_list(seed))


@pytest.mark.parametrize("name", sorted(FINITE))
def test_structural_obligations_are_sound_on_named_policies(name):
    check_obligations(FINITE[name])


def test_the_obligation_differential_is_not_vacuous():
    if not _CLAIMS:
        pytest.skip("run together with the obligation differentials")
    for claim in ("cannot end", "required action", "required label", "forbidden action"):
        assert _CLAIMS[claim] > 0, _CLAIMS


# --- blocking values ----------------------------------------------------------------------


def test_the_value_this_event_binds_is_blamed():
    policy, compiled, explainer = setup(SMALL_CONFIRM)
    before = SliceState(compiled.dfa.initial, RegisterStore(), "t")
    stepped = concrete_step(before, RawEvent("t", "Transfer", {"amount": 5000},
                                             {"limit": 1}), explainer.stepper.full).state
    core = blocking_values(explainer.table, before, stepped)
    assert core.status == CORE and core.minimal
    assert [(b.register, b.value, b.origin) for b in core.values] == \
        [("amount", 5000, THIS_EVENT)]


def test_a_value_stored_earlier_is_blamed_as_such():
    policy, compiled, explainer = setup(SMALL_CONFIRM)
    before = after(policy, compiled.dfa, [("Transfer", {"amount": 5000}, {"limit": 10000})],
                   "t")
    stepped = concrete_step(before, RawEvent("t", "Transfer", {"amount": 5000},
                                             {"limit": 1}), explainer.stepper.full).state
    core = blocking_values(explainer.table, before, stepped)
    assert [(b.register, b.origin) for b in core.values] == [("amount", STORED_EARLIER)]


def test_the_slice_id_can_be_part_of_the_reason():
    """Claiming for bob from slice alice: the owner *and* who is asking rule it out."""
    policy, compiled, explainer = setup(OWNER_RELEASE)
    before = SliceState(compiled.dfa.initial, RegisterStore(), "alice")
    stepped = concrete_step(before, RawEvent("alice", "claim", {"owner": "bob"}, {}),
                            explainer.stepper.full).state
    core = blocking_values(explainer.table, before, stepped)
    assert core.status == CORE
    assert {b.register for b in core.values} == {"owner", "id"}


def core_holds_alone(table, state, core) -> bool:
    """Substitute only the core's values; the rest stay free. Still unsatisfiable?"""
    expr = table.template(state.q, state.bound)
    pairs = []
    for b in core.values:
        if b.register == "id":
            pairs.append((table.ctx.var(slice_var()), z3.StringVal(b.value)))
        else:
            sort = table.sorts[b.register]
            pairs.append((table.ctx.var(x_var(b.register, sort)),
                          table.ctx.const(T.Const(b.value, sort))))
    solver = z3.Solver()
    solver.add(z3.substitute(expr, *pairs) if pairs else expr)
    return solver.check() == z3.unsat


def check_cores(source: str) -> None:
    policy, compiled, explainer = setup(source)
    oracle = oracle_for(explainer.policy, compiled.dfa)
    for state in configurations_for(oracle, SLICE_IDS):
        before = SliceState(state.q, RegisterStore(), state.slice_id)
        core = blocking_values(explainer.table, before, state)
        sat = explainer.table.query(state.q, state.store.values, state.slice_id) == "SAT"
        assert (core.status == NOT_BLOCKED) == sat, str(state)
        if core.status in (CORE, NO_VALUES):
            assert core_holds_alone(explainer.table, state, core), (str(state), core)
            assert all(b.origin == THIS_EVENT for b in core.values if b.register != "id")
            _CLAIMS[core.status] += 1


@pytest.mark.parametrize("seed", range(30))
def test_cores_are_sound_on_generated_policies(seed):
    check_cores(generate(seed))


@pytest.mark.parametrize("seed", list_seeds())
def test_cores_are_sound_on_list_policies(seed):
    check_cores(generate_list(seed))


@pytest.mark.parametrize("name", sorted(FINITE))
def test_cores_are_sound_on_named_policies(name):
    check_cores(FINITE[name])


def test_the_core_differential_is_not_vacuous():
    if not _CLAIMS:
        pytest.skip("run together with the core differentials")
    assert _CLAIMS[CORE] > 0 and _CLAIMS[NO_VALUES] > 0, _CLAIMS
