"""M9c.4–M9c.5: where a rejected action can still go, and the paths that take it there.

Every outcome is checked against the explicit oracle reading action names: `NOW` iff `A`
fits in one event, `IMPOSSIBLE` iff it never happens again, `WITHIN d` with `d` the oracle's
minimum, `LATER_THAN` iff it needs more than `k_max`. Every path is replayed concretely, and
the number of distinct action sequences is the oracle's, up to the limit.
"""

from __future__ import annotations

from collections import Counter

import pytest
from tests.explain_policies import COUNTDOWN, FINITE, SMALL_CONFIRM
from tests.list_policy_generator import generate as generate_list
from tests.list_policy_generator import seeds as list_seeds
from tests.policy_generator import SLICE_IDS, generate

from src.core.events import RawEvent
from src.explain.cascade import IMPOSSIBLE, LATER_THAN, NOW, WITHIN, cascade
from src.explain.counterfactual import alternatives
from src.explain.search import Budget
from src.explain.tests.support import action_oracle, after, oracle_for, setup
from src.onlineProcessor.concrete_step import concrete_step

_KINDS: Counter = Counter()


def outcome_at(explainer, state, action):
    alts = alternatives(explainer.stepper, explainer.table, state, None, None, Budget())
    budget = Budget()
    outcome = cascade(explainer, state, action, alts, budget)
    assert budget.dead_ends == 0, (str(state), action)      # the search never backtracks
    return outcome


# --- named cases --------------------------------------------------------------------------


def test_now():
    policy, compiled, explainer = setup(SMALL_CONFIRM)
    state = after(policy, compiled.dfa, [], "t")
    outcome = outcome_at(explainer, state, "Transfer")
    assert outcome.kind == NOW and outcome.now.event.action == "Transfer"


def test_impossible_once_the_colour_is_red():
    policy, compiled, explainer = setup(COUNTDOWN, 5)
    state = after(policy, compiled.dfa, [("Start", {"c": "R"}, {})])
    assert outcome_at(explainer, state, "Fire").kind == IMPOSSIBLE


def test_within_four_after_a_green_start():
    policy, compiled, explainer = setup(COUNTDOWN, 5)
    state = after(policy, compiled.dfa, [("Start", {"c": "G"}, {})])
    outcome = outcome_at(explainer, state, "Fire")
    assert outcome.kind == WITHIN and outcome.deadline == 4
    assert [p.actions for p in outcome.paths] == [("Step", "Step", "Step", "Fire")]
    assert [sorted(s.labels) for s in outcome.paths[0].steps] == \
        [["Step"], ["Step"], ["Step"], ["Fire"]]


def test_later_than_k_max_from_the_start():
    """From the start `Fire` needs five events; with `k_max = 3` that is `LATER_THAN`, and
    every first step offered keeps `Fire` possible."""
    policy, compiled, explainer = setup(COUNTDOWN, 3)
    state = after(policy, compiled.dfa, [])
    outcome = outcome_at(explainer, state, "Fire")
    assert outcome.kind == LATER_THAN and outcome.first_steps
    oracle = action_oracle(explainer, "Fire")
    for step in outcome.first_steps:
        result = concrete_step(state, step.event, oracle.ctx)
        assert oracle.check(result.state).is_sat


# --- against the oracle -------------------------------------------------------------------


def minimum_k(explainer, state, action, k_max):
    for k in range(1, k_max + 1):
        if action_oracle(explainer, action, k).check(state).is_sat:
            return k
    return None


def oracle_sequences(explainer, state, action, depth) -> set[tuple[str, ...]]:
    """Distinct action sequences of exactly `depth` events ending in `action` (and only
    there), each step accepted, after which a completion exists."""
    oracle = oracle_for(explainer.policy, explainer.dfa)
    out: set[tuple[str, ...]] = set()

    def walk(current, actions):
        if len(actions) == depth:
            return
        for event in oracle.events(current):
            if (event.action == action) != (len(actions) == depth - 1):
                continue
            result = concrete_step(current, event, oracle.ctx)
            if not result.accepted:
                continue
            path = (*actions, event.action)
            if len(path) == depth:
                if explainer.table.query(result.state.q, result.state.store.values,
                                         result.state.slice_id) == "SAT":
                    out.add(path)
            else:
                walk(result.state, path)

    walk(state, ())
    return out


def check_cascade(source: str, depth: int = 2, k_max: int = 3) -> None:
    policy, compiled, explainer = setup(source, k_max)
    oracle = oracle_for(explainer.policy, compiled.dfa)
    for slice_id in SLICE_IDS[:1]:
        for state in oracle.reachable(depth, slice_id):
            for action in sorted(policy.event_table):
                outcome = outcome_at(explainer, state, action)
                _KINDS[outcome.kind] += 1
                possible = action_oracle(explainer, action).check(state).is_sat
                assert (outcome.kind == IMPOSSIBLE) == (not possible), (str(state), action)
                k = minimum_k(explainer, state, action, k_max)
                assert (outcome.kind == NOW) == (k == 1), (str(state), action, k)
                if outcome.kind == WITHIN:
                    assert outcome.deadline == k, (str(state), action)
                    check_paths(explainer, state, action, outcome)
                if outcome.kind == LATER_THAN:
                    assert possible and k is None


def check_paths(explainer, state, action, outcome) -> None:
    for path in outcome.paths:
        assert len(path.steps) == outcome.deadline and path.actions[-1] == action
        assert action not in path.actions[:-1]
        current = state
        for step in path.steps:
            result = concrete_step(current, step.event, explainer.stepper.full)
            assert result.accepted and (current.q, result.state.q) == step.edge
            current = result.state
        assert explainer.table.query(current.q, current.store.values,
                                     current.slice_id) == "SAT"
    expected = oracle_sequences(explainer, state, action, outcome.deadline)
    assert {p.actions for p in outcome.paths} <= expected
    assert len(outcome.paths) == min(explainer.max_paths, len(expected)), \
        (str(state), action, [p.actions for p in outcome.paths], expected)
    _KINDS["several paths"] += len(outcome.paths) > 1


@pytest.mark.parametrize("seed", range(30))
def test_the_cascade_agrees_with_the_oracle_on_generated_policies(seed):
    check_cascade(generate(seed))


@pytest.mark.parametrize("seed", list_seeds())
def test_the_cascade_agrees_with_the_oracle_on_list_policies(seed):
    check_cascade(generate_list(seed))


@pytest.mark.parametrize("name,k_max", [(n, 3) for n in sorted(FINITE)] + [("Countdown", 5)])
def test_the_cascade_agrees_with_the_oracle_on_named_policies(name, k_max):
    """Countdown twice: at `k_max = 3` its longer chains are `LATER_THAN`, at 5 `WITHIN`."""
    check_cascade(FINITE[name], depth=3, k_max=k_max)


def test_the_cascade_differential_is_not_vacuous():
    if not _KINDS:
        pytest.skip("run together with the cascade differentials")
    for kind in (NOW, IMPOSSIBLE, WITHIN, LATER_THAN, "several paths"):
        assert _KINDS[kind] > 0, _KINDS


def test_a_candidate_event_is_not_needed_to_ask():
    """The cascade is about an action, not an event: it never reads the candidate's values."""
    policy, compiled, explainer = setup(SMALL_CONFIRM)
    state = after(policy, compiled.dfa, [], "t")
    alts = alternatives(explainer.stepper, explainer.table, state,
                        RawEvent("t", "Transfer", {"amount": 5000}, {"limit": 1}),
                        frozenset({"Transfer", "Big"}), Budget())
    assert cascade(explainer, state, "Transfer", alts, Budget()).kind == NOW
