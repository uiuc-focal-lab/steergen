"""M9b's exit criterion: every objective table against the oracles, everywhere.

For each generated policy, one of its labels `A`, and the objectives

    Trivial, Eventually(A), WithinK(A, k) for k = 0..5

three answers must agree at every configuration `(q, B, nu)` and slice id:

    M8 on the product    compute_objective — Spot's objective DFA, the product, CoReach
    M7 explicit          BFS over concrete_step on the *policy* DFA, deciding the objective
                         from its plain-Python `reference`; never sees the product
    M7 symbolic          plain unrolling of the product's step relation to its own K(B)

and the answers must be ordered the way the objectives are:

    WithinK(A, 0) = false  =>  WithinK(A, k) => WithinK(A, k+1) => Eventually(A) => Trivial
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from src.automata.compile import compile_policy
from src.offlineProcessor.baseline import (
    ExplicitOracle,
    SymbolicOracle,
    configurations,
    replays_to_end,
)
from src.offlineProcessor.objective import (
    Eventually,
    Trivial,
    WithinK,
    compute_objective,
    objective_relation,
)
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check
from tests.policy_generator import SLICE_IDS, generate, seeds

K_MAX = 5
_TALLY: Counter = Counter()
COUNTDOWN = (Path(__file__).resolve().parents[1] / "examples" / "countdown.policy").read_text()


def objectives_for(label: str):
    return [Trivial(), Eventually(label), *(WithinK(label, k) for k in range(K_MAX + 1))]


def meets(reference, labels_seen) -> bool:
    progress = reference.start()
    for labels in labels_seen:
        progress = reference.advance(progress, labels)
    return reference.done(progress)


@pytest.mark.parametrize("seed", seeds())
def test_objective_tables_agree_with_both_oracles_everywhere(seed):
    policy = check(parse_policy(generate(seed)))
    labels = sorted(policy.propositions)
    agree_everywhere(policy, labels[seed % len(labels)], seed)


def test_countdown_agrees_with_both_oracles_everywhere():
    """Generated policies only ever need one or two events before `A`; Countdown needs
    exactly 1, 2, 3, 4 and 5 from its various states, so it is what makes every k count."""
    agree_everywhere(check(parse_policy(COUNTDOWN)), "Fire", "Countdown")


def agree_everywhere(policy, label: str, seed) -> None:
    dfa = compile_policy(policy).dfa
    states = configurations(ExplicitOracle(policy, dfa), SLICE_IDS)

    answers: dict[str, list[str]] = {}
    plain = compute_objective(policy, dfa, Trivial())
    for objective in objectives_for(label):
        # The explainer's path: settled product states pinned to `plain` (M13.6).
        table = compute_objective(policy, dfa, objective, plain=plain)
        unpinned = compute_objective(policy, dfa, objective)
        relation, entry = objective_relation(policy, dfa, objective)
        explicit = ExplicitOracle(policy, dfa, objective=objective)
        symbolic = SymbolicOracle(relation)
        column = []
        for state in states:
            m8 = table.query(state.q, state.store.values, state.slice_id)
            assert m8 == unpinned.query(state.q, state.store.values, state.slice_id), \
                (seed, objective.id, str(state))
            e = explicit.check(state)
            product_state = state if entry is None else replace(state, q=entry[state.q])
            s = symbolic.check(product_state, with_witness=False)
            assert m8 == e.status == s.status, \
                (seed, objective.id, str(state), state.slice_id, m8, e.status, s.status)
            if e.is_sat:
                assert replays_to_end(state, e.witness, explicit.ctx)
                assert meets(objective.reference, _labels_along(state, e.witness, explicit))
            column.append(m8)
            _TALLY[(objective.id.split("(")[0], _k(objective), m8)] += 1
        answers[objective.id] = column

    sat = {oid: [a == "SAT" for a in col] for oid, col in answers.items()}
    chain = [f"WithinK({label},{k})" for k in range(K_MAX + 1)]
    assert not any(sat[chain[0]]), "WithinK(A, 0) must be false everywhere"
    for i, _ in enumerate(states):
        for lower, upper in zip(chain, chain[1:], strict=False):
            assert sat[upper][i] or not sat[lower][i], (seed, lower, upper, str(states[i]))
            if sat[upper][i] and not sat[lower][i]:
                _TALLY[("step", int(upper.split(",")[1][:-1]))] += 1
        assert sat[f"Eventually({label})"][i] or not sat[chain[-1]][i]
        assert sat["Trivial"][i] or not sat[f"Eventually({label})"][i]


def _k(objective) -> int | None:
    return getattr(objective, "k", None)


def _labels_along(state, witness, oracle):
    from src.onlineProcessor.concrete_step import concrete_step
    out = []
    for event in witness:
        result = concrete_step(state, event, oracle.ctx)
        out.append(result.labels)
        state = result.state
    return out


def test_the_objective_differential_is_not_vacuous():
    """Every k from 1 to 5 must see both answers, and for every k from 1 to 5 some
    configuration must need exactly k events — otherwise k is not really being tested."""
    if not _TALLY:
        pytest.skip("run together with the two differentials above")
    for k in range(1, K_MAX + 1):
        assert _TALLY[("WithinK", k, "SAT")] > 20, k
        assert _TALLY[("WithinK", k, "UNSAT")] > 20, k
        assert _TALLY[("step", k)] > 0, f"no configuration needs exactly {k} events"
    assert _TALLY[("Eventually", None, "SAT")] > 50
    assert _TALLY[("Eventually", None, "UNSAT")] > 50
