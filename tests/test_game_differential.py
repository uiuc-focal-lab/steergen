"""F6: the game tables against the explicit game oracle, at every configuration.

Generated finite-domain policies (`policy_generator`) get a `response` line that makes `E0`
a call answered by the other events, so results bind registers, carry locals, and may move
the automaton anywhere. The oracle builds the concrete game graph and its attractor with
`concrete_step`; it shares no code with `game_coreach`, and is exact over these sorts.

Also checked: `Win ⊆ Ext` everywhere, and without any `response` line the agent table is the
cooperative one (the game has no environment moves).
"""

from __future__ import annotations

import pytest
from src.automata.compile import compile_policy
from src.offlineProcessor.baseline import configurations
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.game_baseline import GameOracle
from src.offlineProcessor.game_coreach import compute_game_coreach
from src.offlineProcessor.step_relation import StepRelation
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check
from tests.policy_generator import SLICE_IDS, generate


def with_response(source: str) -> str:
    names = sorted({line.split()[1].split("[")[0] for line in source.splitlines()
                    if line.strip().startswith("event ")})
    call, *results = names
    head, tail = source.rsplit("  formula", 1)
    return f"{head}  response {call} -> {' | '.join(results)}\n  formula{tail}"


def _build(source):
    policy = check(parse_policy(source))
    dfa = compile_policy(policy).dfa
    return policy, dfa, StepRelation(policy, dfa)


@pytest.mark.parametrize("seed", range(40))
def test_game_tables_agree_with_the_oracle(seed):
    policy, dfa, relation = _build(with_response(generate(seed)))
    game = compute_game_coreach(relation)
    coop = compute_coreach(relation)
    oracle = GameOracle(policy, dfa)
    assert oracle.exact
    (call,) = oracle.responses
    for state in configurations(oracle, SLICE_IDS):
        expected = oracle.agent_wins(state)
        got = game.agent.query(state.q, state.store.values, state.slice_id)
        assert got == ("SAT" if expected else "UNSAT"), (seed, "A", str(state))
        if expected:   # Win ⊆ Ext
            assert coop.query(state.q, state.store.values, state.slice_id) == "SAT"
        expected = oracle.environment_loses(call, state)
        got = game.environment[call].query(state.q, state.store.values, state.slice_id)
        assert got == ("SAT" if expected else "UNSAT"), (seed, "E", str(state))


@pytest.mark.parametrize("seed", range(0, 40, 4))
def test_without_responses_the_game_is_cooperative(seed):
    policy, dfa, relation = _build(generate(seed))
    game = compute_game_coreach(relation)
    coop = compute_coreach(relation)
    assert not game.environment
    for state in configurations(GameOracle(policy, dfa), SLICE_IDS):
        assert game.agent.query(state.q, state.store.values, state.slice_id) == \
            coop.query(state.q, state.store.values, state.slice_id), (seed, str(state))


CHAIN = """policy Chain { id : String
  event ask[]()  well_formed true
  event ok[]()   well_formed true
  eventLabel Ask[] matches ask when true
  eventLabel Ok[]  matches ok when true
  response ask -> ok
  formula F(Ok[] and X F(Ok[] and X F Ok[]))
}"""

REFUSE = """policy Refuse { id : String
  event ask[]()  well_formed true
  event ok[]()   well_formed true
  event no[]()   well_formed true
  eventLabel Ok[] matches ok when true
  eventLabel No[] matches no when true
  response ask -> ok | no
  formula F Ok[]
}"""


def _initial(source):
    policy, dfa, relation = _build(source)
    game = compute_game_coreach(relation)
    coop = compute_coreach(relation)
    oracle = GameOracle(policy, dfa)
    q = dfa.initial
    return (game.agent.query(q, {}, "s"), coop.query(q, {}, "s"),
            oracle.agent_wins(next(s for s in configurations(oracle, ("s",)) if s.q == q)),
            game.agent.stats.rounds)


def test_a_long_same_layer_chain_needs_every_round():
    """Three call/answer pairs in one layer: the attractor needs six rounds, more than any
    generated policy, so a cap on the rounds below |positions| fails here."""
    game, coop, oracle, _ = _initial(CHAIN)
    assert game == coop == "SAT" and oracle


def test_an_environment_that_can_always_refuse_wins():
    """`ask` may always be answered `no`, so retrying never forces `Ok`: cooperative
    extendability says yes, the game says no."""
    game, coop, oracle, _ = _initial(REFUSE)
    assert coop == "SAT"
    assert game == "UNSAT" and not oracle
