"""M8 against both M7 oracles, at every configuration of generated policies.

This is the exit criterion of M8 (plan §8.1), and the reason M7 exists. Every generated
policy has only finite sorts, so the explicit oracle enumerates every value and is exact;
the three answers must therefore agree everywhere, not merely where the policy can reach.

    M8  CoReach            layered, precomputed, the thing under test
    M7  SymbolicOracle     plain unrolling of the same M6 step relation   -> checks the layering
    M7  ExplicitOracle     BFS over concrete_step, shares no code with M6 -> checks M6 as well

Mutation-checked when written: one round too few, masks in the wrong order, an Exit without
upward steps, a missing x := y lift, reading Exit instead of X_i, and a "visited" set each
make this file fail. The last two are also pinned by targeted policies in
`src/offlineProcessor/tests/test_coreach.py`, because here they surface in only one of
roughly 1400 configurations.
"""

from __future__ import annotations

from collections import Counter

import pytest
from src.automata.compile import compile_policy
from src.offlineProcessor.baseline import (
    ExplicitOracle,
    SymbolicOracle,
    configurations,
    replays_to_end,
)
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.step_relation import StepRelation
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check
from tests.policy_generator import SLICE_IDS, generate

SEEDS = range(30)
_TALLY: Counter = Counter()


@pytest.mark.parametrize("seed", SEEDS)
def test_coreach_agrees_with_both_oracles_everywhere(seed):
    policy = check(parse_policy(generate(seed)))
    dfa = compile_policy(policy).dfa
    relation = StepRelation(policy, dfa)
    table = compute_coreach(relation)
    explicit = ExplicitOracle(policy, dfa)
    symbolic = SymbolicOracle(relation)
    assert explicit.exact

    for state in configurations(explicit, SLICE_IDS):
        m8 = table.query(state.q, state.store.values, state.slice_id)
        e = explicit.check(state)
        s = symbolic.check(state, with_witness=False)
        assert m8 == e.status == s.status, (seed, str(state), m8, e.status, s.status)
        _TALLY[m8] += 1
        if e.is_sat:
            assert replays_to_end(state, e.witness, explicit.ctx), (seed, str(state))


@pytest.mark.parametrize("seed", range(0, 30, 5))
def test_symbolic_witnesses_replay(seed):
    """The symbolic oracle's witnesses are decoded from Z3 models; each must survive
    concrete replay, or the oracle is only saying yes."""
    policy = check(parse_policy(generate(seed)))
    dfa = compile_policy(policy).dfa
    symbolic = SymbolicOracle(StepRelation(policy, dfa))
    explicit = ExplicitOracle(policy, dfa)
    for state in configurations(explicit, SLICE_IDS):
        result = symbolic.check(state)
        if result.is_sat:
            assert result.witness is not None, (seed, str(state))
            assert replays_to_end(state, result.witness, symbolic.ctx), (seed, str(state))


def test_the_differential_is_not_vacuous():
    """Both answers must actually occur; a differential where everything is SAT (or UNSAT)
    agrees trivially. Runs after the parametrised cases above have filled the tally."""
    if not _TALLY:
        pytest.skip("run together with test_coreach_agrees_with_both_oracles_everywhere")
    assert _TALLY["SAT"] > 100
    assert _TALLY["UNSAT"] > 100
