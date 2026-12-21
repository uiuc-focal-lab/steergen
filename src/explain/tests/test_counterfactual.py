"""M9c.3: one-step alternatives — each one accepted, and none missing."""

from __future__ import annotations

import pytest
from tests.explain_policies import COUNTDOWN, FINITE, SMALL_CONFIRM
from tests.list_policy_generator import generate as generate_list
from tests.list_policy_generator import seeds as list_seeds
from tests.policy_generator import SLICE_IDS, generate

from src.core.events import RawEvent
from src.explain.counterfactual import (
    END_HERE,
    OTHER_ACTION,
    OTHER_LETTER,
    SAME_LETTER,
    alternatives,
    has_freedom,
)
from src.explain.search import Budget
from src.explain.tests.support import after, monitor_at, oracle_for, setup
from src.onlineProcessor.concrete_step import concrete_step
from src.onlineProcessor.result import Decision


def test_a_letter_the_values_cannot_keep_leads_to_another_letter():
    """`amount = 5000` is stored. `Transfer(5000, limit=1)` is `Big`, which owes a `Confirm`
    that `amount < 1000` can never give: no values keep the letter `{Big}`. Keeping the
    action but not the letter works — `limit >= 5000` makes it not `Big`."""
    policy, compiled, explainer = setup(SMALL_CONFIRM)
    state = after(policy, compiled.dfa, [("Transfer", {"amount": 5000}, {"limit": 10000})],
                  "t")
    candidate = RawEvent("t", "Transfer", {"amount": 5000}, {"limit": 1})
    monitor = monitor_at(policy, compiled, state)
    assert monitor.would_accept(candidate).decision == Decision.REJECT_TEMPORAL
    stepped = concrete_step(state, candidate, explainer.stepper.full)
    alts = alternatives(explainer.stepper, explainer.table, state, candidate,
                        stepped.labels, Budget())
    transfers = [a for a in alts if a.action == "Transfer"]
    assert transfers and all(a.rank == OTHER_LETTER for a in transfers)
    assert all(a.event.locals["limit"] >= 5000 for a in transfers)
    assert "Big" not in transfers[0].labels


def test_the_candidates_own_letter_comes_first():
    """`Transfer(5000, limit=1)` from the start fails only on its values: another `Big`
    transfer works, and it is offered before any transfer that changes the letter."""
    policy, compiled, explainer = setup(SMALL_CONFIRM)
    state = after(policy, compiled.dfa, [], "t")
    candidate = RawEvent("t", "Transfer", {"amount": 5000}, {"limit": 1})
    stepped = concrete_step(state, candidate, explainer.stepper.full)
    alts = alternatives(explainer.stepper, explainer.table, state, candidate,
                        stepped.labels, Budget())
    assert alts[0].rank == SAME_LETTER and alts[0].labels == {"Transfer", "Big"}
    assert [a.rank for a in alts] == sorted(a.rank for a in alts)
    assert {a.rank for a in alts} >= {SAME_LETTER, OTHER_LETTER, END_HERE}


def test_an_action_with_nothing_to_vary_is_not_asked_again():
    policy, compiled, explainer = setup(COUNTDOWN)
    state = after(policy, compiled.dfa, [("Start", {"c": "G"}, {})])
    assert not has_freedom(explainer.stepper, "Fire", state)
    assert has_freedom(explainer.stepper, "Start", after(policy, compiled.dfa, []))


def check_alternatives(source: str, depth: int = 2) -> int:
    """At every configuration reachable within `depth`: each alternative is accepted by a
    fresh monitor, and an action has an alternative iff the oracle finds an accepted event
    of that action after which a completion exists."""
    policy, compiled, explainer = setup(source)
    oracle = oracle_for(explainer.policy, compiled.dfa)
    checked = 0
    for slice_id in SLICE_IDS:
        for state in oracle.reachable(depth, slice_id):
            alts = alternatives(explainer.stepper, explainer.table, state, None, None,
                                Budget())
            monitor = monitor_at(policy, compiled, state)
            for alt in alts:
                if alt.event is None:
                    assert state.q in compiled.dfa.terminal_states()
                    continue
                assert monitor.would_accept(alt.event).accepted, (str(state), alt)
                assert alt.rank == OTHER_ACTION
            found = {a.action for a in alts if a.event is not None}
            expected = set()
            for event in oracle.events(state):
                result = concrete_step(state, event, oracle.ctx)
                if result.accepted and explainer.table.query(
                        result.state.q, result.state.store.values, slice_id) == "SAT":
                    expected.add(event.action)
            assert found == expected, (str(state), slice_id, found, expected)
            checked += 1
    return checked


@pytest.mark.parametrize("seed", range(30))
def test_alternatives_are_accepted_and_complete_on_generated_policies(seed):
    assert check_alternatives(generate(seed)) > 0


@pytest.mark.parametrize("seed", list_seeds())
def test_alternatives_are_accepted_and_complete_on_list_policies(seed):
    """M14: the same differential over generated list policies, whose `+L` events have a
    present and a fresh move each."""
    assert check_alternatives(generate_list(seed)) > 0


@pytest.mark.parametrize("name", sorted(FINITE))
def test_alternatives_are_accepted_and_complete_on_named_policies(name):
    assert check_alternatives(FINITE[name], depth=4) > 0
