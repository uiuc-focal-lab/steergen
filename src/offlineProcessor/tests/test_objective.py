"""M9b: objectives, their automata, the product, and the tables built on it."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.automata.compile import compile_policy
from src.core.diagnostics import DiagnosticError
from src.offlineProcessor.baseline import ExplicitOracle, configurations, replays_to_end
from src.offlineProcessor.cache import E_ARTIFACT_MISMATCH, ArtifactKey, load, save
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.objective import (
    Eventually,
    ObjectiveError,
    Trivial,
    WithinK,
    compute_objective,
    objective_automaton,
    objective_relation,
)
from src.offlineProcessor.step_relation import StepRelation
from src.onlineProcessor.slice_state import RegisterStore, SliceState
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

ROOT = Path(__file__).resolve().parents[3]
COUNTDOWN = (ROOT / "examples" / "countdown.policy").read_text()
K_MAX = 5


@pytest.fixture(scope="module")
def countdown():
    policy = check(parse_policy(COUNTDOWN))
    return policy, compile_policy(policy).dfa


def after(policy, dfa, *events):
    """The configuration reached by `(action, payload)` pairs, via the concrete semantics."""
    from src.core.events import RawEvent
    from src.onlineProcessor.concrete_step import StepContext, concrete_step
    ctx = StepContext(policy, dfa)
    state = SliceState(dfa.initial, slice_id="s")
    for action, payload in events:
        result = concrete_step(state, RawEvent("s", action, payload, {}), ctx)
        assert result.accepted, result
        state = result.state
    return state


# --- the objectives themselves ----------------------------------------------------------


def test_ids_are_stable_cache_keys():
    assert Trivial().id == "Trivial"
    assert Eventually("Fire").id == "Eventually(Fire)"
    assert WithinK("Fire", 3).id == "WithinK(Fire,3)"


def test_negative_k_is_refused():
    with pytest.raises(ObjectiveError):
        WithinK("Fire", -1)


def test_an_objective_must_name_a_declared_label(countdown):
    policy, _ = countdown
    with pytest.raises(ObjectiveError, match="eventLabel"):
        objective_automaton(Eventually("Nope"), policy.propositions)


@pytest.mark.parametrize("labels,k,expected", [
    ([], 3, False),
    ([{"A"}], 1, True),
    ([set(), {"A"}], 1, False),                 # A is second, the window is one event
    ([set(), {"A"}], 2, True),
    ([set(), set(), set(), set(), {"A"}], 5, True),
    ([set(), set(), set(), set(), set(), {"A"}], 5, False),
    ([{"A"}], 0, False),                        # WithinK(A, 0) is false
])
def test_the_reference_semantics_counts_events(labels, k, expected):
    ref = WithinK("A", k).reference
    progress = ref.start()
    for letter in labels:
        progress = ref.advance(progress, frozenset(letter))
    assert ref.done(progress) is expected


def test_eventually_reference():
    ref = Eventually("A").reference
    p = ref.start()
    assert not ref.done(p)
    p = ref.advance(ref.advance(p, frozenset({"B"})), frozenset({"A"}))
    assert ref.done(ref.advance(p, frozenset()))


@pytest.mark.parametrize("k", range(1, K_MAX + 1))
def test_within_k_needs_k_plus_two_states(countdown, k):
    """Plan §7.3's size: k counting states, one accepting, one dead."""
    policy, _ = countdown
    dfa = objective_automaton(WithinK("Fire", k), policy.propositions)
    assert len(dfa.states) <= k + 2


def test_eventually_needs_two_states(countdown):
    policy, _ = countdown
    assert len(objective_automaton(Eventually("Fire"), policy.propositions).states) <= 2


# --- the product ------------------------------------------------------------------------


def test_every_policy_state_has_an_entry(countdown):
    policy, dfa = countdown
    relation, entry = objective_relation(policy, dfa, Eventually("Fire"))
    assert set(entry) == set(dfa.states)
    assert relation.dfa.initial == entry[dfa.initial]
    assert len(set(entry.values())) == len(dfa.states)


def test_trivial_is_the_plain_table(countdown):
    policy, dfa = countdown
    plain = compute_coreach(StepRelation(policy, dfa))
    trivial = compute_objective(policy, dfa, Trivial())
    assert trivial.entry is None
    for state in configurations(ExplicitOracle(policy, dfa)):
        assert trivial.query(state.q, state.store.values, "s") == \
            plain.query(state.q, state.store.values, "s")


# --- Countdown: the answers are known exactly -------------------------------------------


@pytest.mark.parametrize("k", range(K_MAX + 1))
def test_countdown_from_the_start_needs_five_events(countdown, k):
    """Start, Step, Step, Step, Fire: Fire is possible within k iff k >= 5."""
    policy, dfa = countdown
    table = compute_objective(policy, dfa, WithinK("Fire", k))
    assert table.query(dfa.initial, {}, "s") == ("SAT" if k >= 5 else "UNSAT")


@pytest.mark.parametrize("steps", range(4))
def test_each_step_brings_the_deadline_one_closer(countdown, steps):
    policy, dfa = countdown
    state = after(policy, dfa, ("Start", {"c": "G"}), *[("Step", {})] * steps)
    needed = 4 - steps                       # three Steps, then Fire
    for k in range(K_MAX + 1):
        table = compute_objective(policy, dfa, WithinK("Fire", k))
        got = table.query(state.q, state.store.values, "s")
        assert got == ("SAT" if k >= needed else "UNSAT"), (steps, k)


def test_the_stored_colour_decides_whether_fire_is_possible_at_all(countdown):
    """Same automaton state, two stored values, opposite answers — while plain
    extendability says yes to both, because nothing obliges Fire."""
    policy, dfa = countdown
    red = after(policy, dfa, ("Start", {"c": "R"}))
    green = after(policy, dfa, ("Start", {"c": "G"}))
    assert red.q == green.q
    eventually = compute_objective(policy, dfa, Eventually("Fire"))
    trivial = compute_objective(policy, dfa, Trivial())
    assert eventually.query(red.q, red.store.values, "s") == "UNSAT"
    assert eventually.query(green.q, green.store.values, "s") == "SAT"
    assert trivial.query(red.q, red.store.values, "s") == "SAT"
    for k in range(K_MAX + 1):
        table = compute_objective(policy, dfa, WithinK("Fire", k))
        assert table.query(red.q, red.store.values, "s") == "UNSAT"


def test_a_witness_for_the_objective_replays_and_meets_it(countdown):
    policy, dfa = countdown
    objective = WithinK("Fire", 5)
    oracle = ExplicitOracle(policy, dfa, objective=objective)
    start = SliceState(dfa.initial, RegisterStore(), "s")
    result = oracle.check(start)
    assert result.is_sat and len(result.witness) == 5
    assert [e.action for e in result.witness] == ["Start", "Step", "Step", "Step", "Fire"]
    assert replays_to_end(start, result.witness, oracle.ctx)


# --- the artifact carries the entry map -------------------------------------------------


def test_an_objective_table_round_trips(tmp_path, countdown):
    policy, dfa = countdown
    objective = WithinK("Fire", 4)
    table = compute_objective(policy, dfa, objective)
    key = ArtifactKey.of(COUNTDOWN, objective.id)
    save(table, key, tmp_path / "t.json")
    loaded = load(tmp_path / "t.json", key)
    assert loaded.entry == table.entry and loaded.objective == objective.id
    for state in configurations(ExplicitOracle(policy, dfa)):
        assert loaded.query(state.q, state.store.values, "s") == \
            table.query(state.q, state.store.values, "s")


def test_a_table_for_another_objective_is_refused(tmp_path, countdown):
    policy, dfa = countdown
    save(compute_objective(policy, dfa, WithinK("Fire", 4)),
         ArtifactKey.of(COUNTDOWN, "WithinK(Fire,4)"), tmp_path / "t.json")
    with pytest.raises(DiagnosticError) as err:
        load(tmp_path / "t.json", ArtifactKey.of(COUNTDOWN, "WithinK(Fire,5)"))
    assert err.value.codes == (E_ARTIFACT_MISMATCH,)
