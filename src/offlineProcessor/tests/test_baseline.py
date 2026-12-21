"""M7: the bounded oracles. Test instruments for M8, never run by the monitor."""

from __future__ import annotations

from decimal import Decimal

import pytest
from src.automata.compile import compile_policy
from src.offlineProcessor.baseline import (
    ExplicitOracle,
    SymbolicOracle,
    bound,
    configurations,
    replays_to_end,
)
from src.offlineProcessor.step_relation import StepRelation
from src.onlineProcessor.slice_state import RegisterStore, SliceState
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

# The only witness from the initial state is A, B, C — three events — and with no registers
# and four states K = 4 * 2^0 - 1 = 3. The bound is exactly tight here.
CHAIN = """
policy Chain {
  id : String
  event A[]() well_formed true
  eventLabel A[] matches A when true
  event B[]() well_formed true
  eventLabel B[] matches B when true
  event C[]() well_formed true
  eventLabel C[] matches C when true
  formula F(A[] and X F(B[] and X F C[]))
}
"""


def owing(dfa) -> int:
    """SMALL_CONFIRM's state after a big transfer, still owing a confirmation. Found by
    stepping, not by number: state numbers are the translator's choice."""
    return dfa.step(dfa.initial, {"Transfer", "Big"})


def setup(source: str):
    policy = check(parse_policy(source))
    dfa = compile_policy(policy).dfa
    return policy, dfa, StepRelation(policy, dfa)


def test_the_bound_formula():
    assert bound(states=3, registers=2, bound_now=0) == 11
    assert bound(states=3, registers=2, bound_now=2) == 2
    assert bound(states=4, registers=0, bound_now=0) == 3


def test_the_bound_is_tight():
    """Shortening K by one would wrongly answer "no" exactly where the witness is longest —
    the cases where M8 bugs hide. Here the witness needs every step K allows."""
    policy, dfa, relation = setup(CHAIN)
    oracle = SymbolicOracle(relation)
    start = SliceState(dfa.initial)
    k = oracle.bound(start.bound)
    assert k == 3
    assert oracle.check(start, depth=k).status == "SAT"
    assert oracle.check(start, depth=k - 1).status == "UNSAT"
    explicit = ExplicitOracle(policy, dfa)
    assert explicit.check(start, depth=k).status == "SAT"
    assert explicit.check(start, depth=k - 1).status == "UNSAT"


def test_a_witness_replays_through_the_concrete_semantics():
    policy, dfa, relation = setup(CHAIN)
    oracle = SymbolicOracle(relation)
    start = SliceState(dfa.initial)
    result = oracle.check(start)
    assert [e.action for e in result.witness] == ["A", "B", "C"]
    assert replays_to_end(start, result.witness, oracle.ctx)


def test_symbolic_witnesses_carry_decoded_data():
    """Over an infinite sort, the witness value comes from the solver's model — and is still
    only believed after it replays concretely."""
    from tests.test_extendability_regressions import SMALL_CONFIRM
    policy, dfa, relation = setup(SMALL_CONFIRM)
    oracle = SymbolicOracle(relation)
    start = SliceState(dfa.initial)
    result = oracle.check(start, depth=3)
    assert result.is_sat
    assert replays_to_end(start, result.witness, oracle.ctx)
    state = SliceState(owing(dfa), RegisterStore({"amount": Decimal(500)}))
    result = oracle.check(state)
    assert [e.action for e in result.witness] == ["Confirm"]
    assert replays_to_end(state, result.witness, oracle.ctx)


def test_an_unsat_oracle_has_no_witness():
    from tests.test_extendability_regressions import SMALL_CONFIRM
    _, dfa, relation = setup(SMALL_CONFIRM)
    result = SymbolicOracle(relation).check(
        SliceState(owing(dfa), RegisterStore({"amount": Decimal(5000)})))
    assert result.status == "UNSAT"
    assert result.witness is None


def test_the_explicit_oracle_is_honest_about_sampled_domains():
    """Over Real, a finite sample cannot prove "no": the answer is UNKNOWN, not UNSAT."""
    from tests.test_extendability_regressions import SMALL_CONFIRM
    policy, dfa, _ = setup(SMALL_CONFIRM)
    oracle = ExplicitOracle(policy, dfa, {"Real": [Decimal(1), Decimal(5000)]})
    assert not oracle.exact
    assert oracle.check(SliceState(owing(dfa),
                                   RegisterStore({"amount": Decimal(5000)}))).status \
        == "UNKNOWN"


def test_the_explicit_oracle_refuses_an_infinite_sort_without_a_domain():
    from tests.test_extendability_regressions import SMALL_CONFIRM
    policy, dfa, _ = setup(SMALL_CONFIRM)
    not_yet_terminal = SliceState(owing(dfa), RegisterStore({"amount": Decimal(5)}))
    with pytest.raises(ValueError, match="finite domain"):
        ExplicitOracle(policy, dfa).check(not_yet_terminal)


def test_configurations_cover_every_mask_and_value():
    from tests.policy_generator import generate
    policy = check(parse_policy(generate(0)))
    dfa = compile_policy(policy).dfa
    oracle = ExplicitOracle(policy, dfa)
    states = configurations(oracle)
    assert {s.bound for s in states} == StepRelation(policy, dfa).reachable
    assert len({s.q for s in states}) == len(dfa.states)
    every = configurations(oracle, reachable_only=False)
    assert len({s.bound for s in every}) == 2 ** len(policy.registers)
