"""M9c.1: the action -> letters map, and the hidden labels of M9c.2."""

from __future__ import annotations

import pytest
from src.offlineProcessor.baseline import ExplicitOracle, configurations
from src.offlineProcessor.letters import (
    action_letters,
    action_target,
    hidden_label,
    unlabelled_actions,
    with_hidden_labels,
)
from src.onlineProcessor.concrete_step import concrete_step
from tests.explain_policies import FINITE, QUIET, SMALL_CONFIRM, load
from tests.policy_generator import SLICE_IDS, generate


def test_small_confirm_letters():
    policy, _ = load(SMALL_CONFIRM)
    over_formula = action_letters(policy)
    assert over_formula.relevant == {"Big", "Confirm"}
    assert set(over_formula.of("Transfer")) == {frozenset(), frozenset({"Big"})}
    assert over_formula.of("Confirm") == (frozenset({"Confirm"}),)
    everything = action_letters(policy, policy.propositions)
    assert set(everything.of("Transfer")) == {frozenset({"Transfer"}),
                                              frozenset({"Transfer", "Big"})}


def test_an_unread_label_does_not_split_a_letter():
    """`VeryBig` is unread: `{Big, VeryBig}` and `{Big}` are one entry, taking one edge."""
    policy, compiled = load(FINITE["Hygiene"])
    letters = action_letters(policy)
    assert set(letters.of("Order")) == {frozenset(), frozenset({"Big"})}
    dfa = compiled.dfa
    for q in dfa.states:
        assert letters.edge(dfa, q, {"Order", "Big", "VeryBig"}) == \
            letters.edge(dfa, q, {"Big"})


def agree_with_concrete_steps(policy, dfa) -> int:
    """For every configuration and every concrete event: the projected letter is in the map,
    and the edge the map gives is the edge the concrete step takes."""
    letters = action_letters(policy)
    oracle = ExplicitOracle(policy, dfa)            # evaluates every declared label
    checked = 0
    # No table is read here, so every mask: the map must hold wherever an event can fire.
    for state in configurations(oracle, SLICE_IDS[:1], reachable_only=False):
        for event in oracle.events(state):
            result = concrete_step(state, event, oracle.ctx)
            if not result.accepted:
                continue
            letter = letters.project(result.labels)
            assert letter in letters.of(event.action), (str(state), event, letter)
            assert letters.edge(dfa, state.q, result.labels) == result.state.q
            checked += 1
    return checked


@pytest.mark.parametrize("seed", range(30))
def test_the_map_agrees_with_concrete_steps_on_generated_policies(seed):
    policy, compiled = load(generate(seed))
    assert agree_with_concrete_steps(policy, compiled.dfa) > 0


@pytest.mark.parametrize("name", sorted(FINITE))
def test_the_map_agrees_with_concrete_steps_on_named_policies(name):
    policy, compiled = load(FINITE[name])
    assert agree_with_concrete_steps(policy, compiled.dfa) > 0


# --- exactness and hidden labels ----------------------------------------------------------


def test_actions_that_can_carry_no_label_are_found():
    policy, _ = load(QUIET)
    assert unlabelled_actions(policy) == ("Ping",)
    small, _ = load(SMALL_CONFIRM)
    assert unlabelled_actions(small) == ()


def test_a_hidden_label_changes_nothing_the_formula_reads():
    policy, compiled = load(QUIET)
    extended = with_hidden_labels(policy)
    assert hidden_label("Ping") in extended.propositions
    assert extended.formula_propositions == policy.formula_propositions
    assert with_hidden_labels(extended) is extended          # idempotent
    from src.automata.compile import compile_policy
    assert compile_policy(extended).dfa == compiled.dfa


def test_the_target_of_an_action():
    policy, _ = load(QUIET)
    extended = with_hidden_labels(policy)
    assert action_target(extended, "Ping") == ("@Ping",)
    assert action_target(extended, "Pong") == ("Pong",)
    small, _ = load(SMALL_CONFIRM)
    assert action_target(with_hidden_labels(small), "Transfer") == ("Big", "Transfer")


def test_exactness_over_the_formula_labels():
    """Over `AP_Phi`, Quiet's `Ping` can produce `∅` and so can nothing else: exact. Two
    actions that can both produce `∅` are not."""
    policy, _ = load(QUIET)
    letters = action_letters(policy)
    assert letters.exact("Ping") and letters.exact("Pong")
    small, _ = load(FINITE["Hygiene"])
    letters = action_letters(small)
    assert frozenset() in letters.of("Order")
    both_silent = action_letters(small, {"Big"})             # Approve now carries nothing
    assert not both_silent.exact("Order") and not both_silent.exact("Approve")


# --- M13.1: all-solutions enumeration -----------------------------------------------------

from pathlib import Path  # noqa: E402

import z3  # noqa: E402
from src.offlineProcessor import letters as letters_module  # noqa: E402
from src.parser.parse import parse  # noqa: E402
from src.parser.typecheck import check  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
AGENTC = sorted((ROOT / "examples" / "agentC").glob("*.policy"))

# Labels that overlap as thresholds: the exact condition of `{Above100}` alone is UNSAT
# (above 100 is also above 50), yet `{Above100, Above50, Above10}` is SAT. A pruning on exact
# letters would lose it.
THRESHOLDS = """
policy Thresholds {
  id : String
  register who : String
  event Pay[↓who](local x : Int, local kind : Kind)
    well_formed x != 0
  eventLabel Above100[↓who] matches Pay when x > 100
  eventLabel Above50[↓who] matches Pay when x > 50
  eventLabel Above10[↓who] matches Pay when x > 10
  eventLabel Negative[↓who] matches Pay when x < 0
  eventLabel Card[↓who] matches Pay when kind == Card
  eventLabel Cash[↓who] matches Pay when kind == Cash
  sort Kind = { Card, Cash, Other }
  formula G(Above100[↓who] implies not X F Negative[↓who])
}
"""


def checked(source: str, name: str = "<test>"):
    return check(parse(source, name))


def every_action(policy):
    return sorted(schema.name for schema in policy.events)


def assert_same_as_brute_force(policy, over):
    for action in every_action(policy):
        fast = letters_module.letters_of(policy, action, over)
        slow = letters_module.letters_of_brute_force(policy, action, over)
        assert set(fast) == set(slow), (action, fast, slow)
        assert len(fast) == len(set(fast))
        assert list(fast) == sorted(fast, key=letters_module._letter_order(
            sorted(label.name for label in policy.labels_of(action)
                   if label.name in set(over))))


def test_thresholds_agree_with_brute_force():
    policy = checked(THRESHOLDS)
    letters = letters_module.letters_of(policy, "Pay", policy.propositions)
    assert frozenset({"Above100"}) not in letters
    assert frozenset({"Above100", "Above50", "Above10", "Card"}) in letters
    assert_same_as_brute_force(policy, policy.propositions)


@pytest.mark.parametrize("path", AGENTC, ids=lambda p: p.name)
def test_agentc_policies_agree_with_brute_force(path):
    policy = checked(path.read_text(), str(path))
    assert_same_as_brute_force(policy, policy.formula_propositions)
    confirm = letters_module.letters_of(policy, "action_confirmed",
                                        policy.formula_propositions)
    assert all(len(letter) == 1 for letter in confirm)       # exactly one Confirm* label


@pytest.mark.parametrize("seed", range(30))
def test_generated_policies_agree_with_brute_force(seed):
    policy = checked(generate(seed))
    assert_same_as_brute_force(policy, policy.propositions)
    assert_same_as_brute_force(policy, policy.formula_propositions)


class _Counting(z3.Solver):
    checks = 0

    def check(self, *args):
        type(self).checks += 1
        return super().check(*args)


def test_one_check_per_letter_plus_one(monkeypatch):
    monkeypatch.setattr(letters_module.z3, "Solver", _Counting)
    policy = checked((ROOT / "examples" / "agentC" / "retail.policy").read_text())
    _Counting.checks = 0
    letters = letters_module.letters_of(policy, "action_confirmed",
                                        policy.formula_propositions)
    assert len(letters) == 6
    assert _Counting.checks == 7                             # not 2^6 = 64


class _Unknown(z3.Solver):
    def check(self, *args):
        return z3.unknown


def test_unknown_admits_every_subset(monkeypatch):
    monkeypatch.setattr(letters_module.z3, "Solver", _Unknown)
    policy = checked(THRESHOLDS)
    letters = letters_module.letters_of(policy, "Pay", policy.propositions)
    assert len(letters) == 2 ** 6
    assert set(letters) >= set(letters_module.letters_of_brute_force(
        policy, "Pay", policy.propositions))
