"""M11: offline quantifier elimination (O3/O4) — exact, and what makes a query evaluation.

The differential suites already run on reduced tables, since `reduce=True` is the default.
These tests check the reduction itself: every reduced entry is *equivalent* to the M8 entry
it replaces (not just agreeing on sampled values), the fallback keeps what it cannot
eliminate, and on the policies we ship no entry is left with an existential variable.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import z3
from src.automata.compile import compile_policy
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.letters import action_letters, action_objective, with_hidden_labels
from src.offlineProcessor.objective import objective_relation
from src.offlineProcessor.reduce import eliminate
from src.offlineProcessor.step_relation import StepRelation
from src.offlineProcessor.table import SLICE_NAME, X_PREFIX, free_constants
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check
from tests.policy_generator import generate

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = sorted((ROOT / "examples").glob("*.policy"))
BUDGET = ROOT / "bench" / "budget.policy"


def existentials(expr) -> list[str]:
    return sorted(n for n in free_constants(expr)
                  if not n.startswith(X_PREFIX) and n != SLICE_NAME)


def equivalent(original, reduced, timeout_ms: int = 10_000) -> bool:
    """`∃z. original` and `∃w. reduced` hold for exactly the same parameters, where `z` and
    `w` are the existentials each keeps. Proved both ways; a solver that gives up fails.

    Checked as two refutations, `original ∧ ¬∃w. reduced` and `reduced ∧ ¬∃z. original`,
    which Z3 settles far faster than one query on `∃z. original != ∃w. reduced`."""
    if original.eq(reduced):
        return True

    def closed(expr):
        z = [c for n, c in free_constants(expr).items() if n in existentials(expr)]
        return z3.Exists(z, expr) if z else expr

    for holds, fails in ((original, reduced), (reduced, original)):
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        solver.add(holds, z3.Not(closed(fails)))
        if solver.check() != z3.unsat:
            return False
    return True


def relations(source: str, k: int | None = 3):
    """The plain relation and every per-action `Eventually` / `WithinK(…, k)` relation."""
    policy = check(parse_policy(source))
    dfa = compile_policy(policy).dfa
    yield "Trivial", StepRelation(policy, dfa)
    prepared = with_hidden_labels(policy)
    for action in sorted(prepared.event_table):
        for bound in (None, k) if k else (None,):
            goal = action_objective(prepared, action, bound)
            yield goal.id, objective_relation(prepared, dfa, goal)[0]


SOURCES = {p.stem: p.read_text() for p in EXAMPLES} | {
    "budget": BUDGET.read_text(),
    **{f"generated-{seed}": generate(seed) for seed in (3, 11, 17, 23)}}


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n == "budget"
                                  else n for n in sorted(SOURCES)])
def test_every_reduced_entry_is_equivalent_to_the_m8_entry(name):
    # Budget's unreduced WithinK tables carry hundreds of integer existentials per entry;
    # its plain and `Eventually` tables take a minute to prove, so they run with --slow.
    compared = 0
    for goal, relation in relations(SOURCES[name], k=None if name == "budget" else 3):
        reduced = compute_coreach(relation, reduce=True)
        original = compute_coreach(StepRelation(relation.policy, relation.dfa), reduce=False)
        assert reduced.entries.keys() == original.entries.keys()
        for key, entry in reduced.entries.items():
            assert equivalent(original.entries[key], entry), (goal, key)
            compared += 1
    assert compared > 0


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_no_entry_keeps_an_existential(name):
    """On everything we ship, online S5 and every explanation table are pure evaluation."""
    for goal, relation in relations(SOURCES[name]):
        table = compute_coreach(relation)
        left = {key: existentials(e) for key, e in table.entries.items() if existentials(e)}
        assert not left, (goal, left)
        assert table.stats.reduction.edges_kept == table.stats.reduction.upward_kept == 0


def test_a_query_on_a_reduced_table_never_calls_the_solver():
    source = SOURCES["confirm_high_transfer"]
    policy = check(parse_policy(source))
    dfa = compile_policy(policy).dfa
    relation = StepRelation(policy, dfa)
    table = compute_coreach(relation)
    from decimal import Decimal
    stores = [store for store in ({}, {"amount": Decimal(5)}, {"amount": Decimal(5000)},
                                  {"amount": Decimal(5), "path": "/accounts/1/transfers"},
                                  {"amount": Decimal(-1), "path": "nope"})
              if frozenset(store) in relation.reachable]
    assert len(stores) >= 3
    for q in sorted(dfa.states):
        for store in stores:
            status, solved = table.decide(q, store, "s")
            assert status in ("SAT", "UNSAT") and not solved, (q, store)


# --- eliminate, on its own ------------------------------------------------------------------

x, c = z3.Int("x@c"), z3.Int("x@lo")
a, f = z3.Int("l@a"), z3.Int("l@f")
s, y = z3.String("s@id"), z3.String("y@r")


def test_linear_arithmetic_is_eliminated():
    reduced, kept = eliminate(z3.And(a > 0, f >= 0, f <= 3, a + f <= x, a + f > 100), [a, f])
    assert kept == ()
    assert equivalent(z3.And(a > 0, f >= 0, f <= 3, a + f <= x, a + f > 100), reduced)
    assert set(free_constants(reduced)) == {"x@c"}


def test_a_closed_string_question_is_decided_offline():
    usr = z3.Concat(z3.Re("usr/"), z3.Star(z3.AllChar(z3.ReSort(z3.StringSort()))))
    reduced, kept = eliminate(z3.Not(z3.InRe(y, usr)), [y])
    assert kept == () and z3.is_true(reduced)
    reduced, kept = eliminate(z3.And(z3.InRe(y, usr), z3.Not(z3.InRe(y, usr))), [y])
    assert kept == () and z3.is_false(reduced)


def test_an_equality_under_a_disjunction_is_eliminated():
    # OwnerRelease's upward step: ∃y. y != "" ∧ (y == id ∨ (y != "" ∧ y == id)).
    body = z3.And(y != z3.StringVal(""), z3.Or(y == s, z3.And(y != z3.StringVal(""), y == s)))
    reduced, kept = eliminate(body, [y])
    assert kept == () and equivalent(body, reduced)


def test_independent_conjuncts_are_left_alone():
    body = z3.And(x > 5, a > x, c < 3)
    reduced, kept = eliminate(body, [a])
    assert kept == ()
    assert equivalent(body, reduced) and set(free_constants(reduced)) == {"x@c", "x@lo"}


@pytest.fixture
def z3_route(monkeypatch):
    """Turn M11c's automata off, so the Z3 route and its fallback are what runs."""
    import src.offlineProcessor.reduce as reduce_module
    monkeypatch.setattr(reduce_module, "STRING_AUTOMATA", False)


def test_what_cannot_be_eliminated_stays_existential(z3_route):
    """On the Z3 route, a string with no defining equality next to a parameter: kept,
    never dropped."""
    r = z3.String("x@r")
    body = z3.And(z3.InRe(y, z3.Plus(z3.Re("a"))), y != r)
    reduced, kept = eliminate(body, [y])
    assert [v.decl().name() for v in kept] == ["y@r"]
    assert reduced.eq(z3.simplify(body))          # unchanged, up to simplification


FALLBACK = """
policy Fallback {
  id : String
  register r : String

  event Set[↓r]()
    well_formed true
  eventLabel Set[↓r] matches Set when true

  event Use[↑r](local w : String)
    well_formed w in re"a+" and w != r
  eventLabel Use[↑r] matches Use when true

  formula G(Set[↓r] implies F Use[↑r])
}
"""


def test_the_automata_eliminate_what_z3_keeps():
    r = z3.String("x@r")
    body = z3.And(z3.InRe(y, z3.Plus(z3.Re("a"))), y != r)
    reduced, kept = eliminate(body, [y])
    assert kept == () and z3.is_true(reduced)             # a+ is infinite; one value excluded


@pytest.mark.parametrize("automata", [True, False])
def test_a_policy_that_keeps_an_existential_still_answers_exactly(automata, monkeypatch):
    import src.offlineProcessor.reduce as reduce_module
    monkeypatch.setattr(reduce_module, "STRING_AUTOMATA", automata)
    policy = check(parse_policy(FALLBACK))
    dfa = compile_policy(policy).dfa
    relation = StepRelation(policy, dfa)
    reduced = compute_coreach(relation)
    original = compute_coreach(StepRelation(policy, dfa), reduce=False)
    for key, entry in reduced.entries.items():
        assert equivalent(original.entries[key], entry), key
    set_ = dfa.step(dfa.initial, {"Set"})
    # w = "a" works unless r is "a"; then "aa" does. Always SAT — the solver must still run
    # for any entry that kept `w`.
    for value in ("", "a", "aa", "b"):
        assert reduced.query(set_, {"r": value}, "s") == "SAT"


def test_the_semantic_fixpoint_stops_early_and_keeps_the_smaller_entry():
    policy = check(parse_policy(SOURCES["budget"]))
    dfa = compile_policy(policy).dfa
    reduced = compute_coreach(StepRelation(policy, dfa))
    plain = compute_coreach(StepRelation(policy, dfa), optimize=False)
    assert reduced.stats.reduction.fixpoints > 0
    assert reduced.stats.rounds < plain.stats.rounds
    for key, entry in reduced.entries.items():
        assert equivalent(plain.entries[key], entry), key


def test_action_letters_still_cover_every_action():
    """Reduction does not touch the letters map the explanations read (sanity)."""
    policy = with_hidden_labels(check(parse_policy(SOURCES["budget"])))
    assert set(action_letters(policy).letters) == set(policy.event_table)


# The value bound by `Set` must be > 10 at bind time and < 5 when `Use` reads it. `∃y` must
# stay over both: eliminating it from the `Set` edge alone would answer "yes" from the start.
BIND_THEN_USE = """
policy BindThenUse {
  id : String
  register r : Int

  event Set[↓r](local w : Int)
    well_formed r > 10 + w and w >= 0
  eventLabel Set[↓r] matches Set when true

  event Use[↑r]()
    well_formed r < 5
  eventLabel Use[↑r] matches Use when true

  formula F Use[↑r]
}
"""


def test_a_fresh_value_stays_shared_between_its_bind_and_its_later_use():
    policy = check(parse_policy(BIND_THEN_USE))
    dfa = compile_policy(policy).dfa
    table = compute_coreach(StepRelation(policy, dfa))
    assert table.query(dfa.initial, {}, "s") == "UNSAT"
    original = compute_coreach(StepRelation(policy, dfa), reduce=False)
    for key, entry in table.entries.items():
        assert equivalent(original.entries[key], entry), key


# Two `Use` events on one path, one short and one long. `w` is kept existential (a string
# next to a register), so each round must freshen it: one shared `w` cannot be both.
TWO_USES = """
policy TwoUses {
  id : String
  register r : String

  event Set[↓r]()
    well_formed true
  eventLabel Set[↓r] matches Set when true

  event Use[↑r](local w : String)
    well_formed w in re"a+" and w != r
  eventLabel Use[↑r] matches Use when true
  eventLabel Long[↑r] matches Use when w in re"aaa+"

  formula F(Use[↑r] and not Long[↑r] and X Long[↑r])
}
"""


def test_a_kept_local_is_fresh_in_every_round(z3_route):
    policy = check(parse_policy(TWO_USES))
    dfa = compile_policy(policy).dfa
    table = compute_coreach(StepRelation(policy, dfa))
    assert table.stats.reduction.edges_kept > 0          # the fallback is really exercised
    set_ = dfa.step(dfa.initial, {"Set"})
    assert table.query(set_, {"r": "b"}, "s") == "SAT"


@pytest.mark.parametrize("source", [FALLBACK, TWO_USES])
def test_with_the_automata_no_string_existential_is_kept(source):
    policy = check(parse_policy(source))
    dfa = compile_policy(policy).dfa
    table = compute_coreach(StepRelation(policy, dfa))
    assert table.stats.reduction.strings > 0 and table.stats.reduction.strings_fallback == 0
    assert not any(existentials(e) for e in table.entries.values())
    set_ = dfa.step(dfa.initial, {"Set"})
    for value in ("", "a", "aa", "aaa", "b"):
        _, solved = table.decide(set_, {"r": value}, "s")
        assert not solved
