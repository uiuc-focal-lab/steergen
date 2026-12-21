"""M9c.2: objectives about an *action*, checked against an oracle that reads the action name.

The table reads labels — the action's own, or its hidden `@A` label when an `A` event can
carry none of them. The explicit oracle's reference reads `event.action` directly, so this
differential checks the label choice itself, not just the product built from it.
"""

from __future__ import annotations

import pytest
from src.offlineProcessor.baseline import ExplicitOracle, configurations
from src.offlineProcessor.letters import action_objective, with_hidden_labels
from src.offlineProcessor.objective import Eventually, compute_objective
from tests.explain_policies import FINITE, QUIET, load
from tests.policy_generator import SLICE_IDS, generate, seeds

K_MAX = 3


def agree(policy, dfa, objective) -> tuple[int, int]:
    table = compute_objective(policy, dfa, objective)
    oracle = ExplicitOracle(policy, dfa, objective=objective)
    sat = unsat = 0
    for state in configurations(oracle, SLICE_IDS):
        expected = oracle.check(state).status
        got = table.query(state.q, state.store.values, state.slice_id)
        assert got == expected, (objective.id, str(state), state.slice_id, got, expected)
        sat += got == "SAT"
        unsat += got == "UNSAT"
    return sat, unsat


def agree_for_every_action(source: str, k_max: int = K_MAX) -> None:
    policy, compiled = load(source)
    extended = with_hidden_labels(policy)
    for action in sorted(policy.event_table):
        agree(extended, compiled.dfa, action_objective(extended, action))
        for k in range(1, k_max + 1):
            agree(extended, compiled.dfa, action_objective(extended, action, k))


@pytest.mark.parametrize("seed", seeds())
def test_action_objectives_agree_with_the_action_oracle(seed):
    agree_for_every_action(generate(seed))


@pytest.mark.parametrize("name", sorted(FINITE))
def test_action_objectives_agree_on_named_policies(name):
    agree_for_every_action(FINITE[name], k_max=5 if name == "Countdown" else K_MAX)


def test_without_the_hidden_label_the_answer_is_wrong():
    """What the hidden label is for: read only `Loud`, "`Ping` can still happen" misses every
    quiet `Ping` — once `c = G` is stored, no `Ping` can be `Loud`, yet `Ping` is possible."""
    policy, compiled = load(QUIET)
    extended = with_hidden_labels(policy)
    labels_only = Eventually("Loud", action="Ping")
    table = compute_objective(extended, compiled.dfa, labels_only)
    oracle = ExplicitOracle(extended, compiled.dfa, objective=labels_only)
    wrong = [s for s in configurations(oracle, SLICE_IDS)
             if table.query(s.q, s.store.values, s.slice_id) != oracle.check(s).status]
    assert wrong
    sat, _ = agree(extended, compiled.dfa, action_objective(extended, "Ping"))
    assert sat                     # with it, the table matches the action oracle everywhere
