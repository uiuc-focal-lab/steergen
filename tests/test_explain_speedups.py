"""The explanation tables' speed-ups compute what the construction they replace computes.

Each piece is checked against the code it stands in for, on generated policies with and
without lists, over the objective products the explanation tables are built on:

1. `letter_parts`: an edge's parts, disjoined, are the edge (`relation(...)`), and
   `edge_targets` names every target whose edge is not `false`.
2. `letter_product` hands over the very successor table its guards give.
3. Tables built with a shared `LetterQE` (and the round worklist) are equivalent, entry by
   entry, to tables built without it and without `optimize` — the construction
   `test_objective_differential.py` checks against both oracles.
4. The term helpers in `z3walk` are the bindings' functions, and `letters_of`'s memo
   returns what a fresh call returns.
"""

from __future__ import annotations

import random

import pytest
import z3
from src.automata.compile import compile_policy
from src.core import theory_ast as T
from src.offlineProcessor import letters as L
from src.offlineProcessor import z3walk as W
from src.offlineProcessor.channel import coreach_for, with_hidden_labels_for
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.letters import action_objective
from src.offlineProcessor.objective import compute_objective, objective_relation
from src.offlineProcessor.symbolic import LetterQE, Z3Steps
from src.offlineProcessor.table import X_PREFIX, free_constants
from src.offlineProcessor.theory_z3 import Z3Context
from src.parser.parse import parse
from src.parser.typecheck import check
from tests import list_policy_generator, policy_generator

K = 3


def _prepared(source: str):
    policy = check(parse(source))
    dfa = compile_policy(policy).dfa
    return with_hidden_labels_for(policy), policy, dfa


def _plain(seed):
    return _prepared(policy_generator.generate(seed))


def _lists(seed):
    return _prepared(list_policy_generator.generate(seed))


CASES = [*(pytest.param(_plain, s, id=f"plain-{s}") for s in range(0, 30, 3)),
         *(pytest.param(_lists, *p.values, marks=p.marks, id=f"list-{p.values[0]}")
           for p in list_policy_generator.seeds(12))]


def _objectives(prepared):
    for action in sorted(prepared.event_table):
        for k in (None, *range(1, K + 1)):
            yield action_objective(prepared, action, k)


def _closed(expr):
    """An entry with its kept existentials (anything but `x@r` and the slice id) closed."""
    kept = [c for name, c in free_constants(expr).items()
            if not name.startswith(X_PREFIX) and not name.startswith("s@")]
    return z3.Exists(kept, expr) if kept else expr


def _equivalent(a, b) -> bool:
    solver = z3.Solver()
    solver.set("timeout", 60_000)
    solver.add(_closed(a) != _closed(b))
    return solver.check() == z3.unsat


@pytest.mark.parametrize(("make", "seed"), CASES)
def test_letter_parts_are_the_edge_and_edge_targets_cover_it(make, seed):
    prepared, _, dfa = make(seed)
    ctx = Z3Context()
    checked = 0
    for objective in list(_objectives(prepared))[::2]:
        relation, _ = objective_relation(prepared, dfa, objective)
        if relation.dfa.alphabet is None:
            continue
        for before in relation.masks:
            for after in (before, *relation.upward(before)):
                for q in sorted(relation.dfa.states):
                    live = set(relation.edge_targets(before, after, q))
                    for target in relation.targets(q):
                        whole = relation.relation(before, after, q, target)
                        parts = relation.letter_parts(before, after, q, target)
                        if target not in live:
                            assert parts == [] and whole == T.FALSE, (seed, q, target)
                            continue
                        disjoined = T.disjoin(*(f for _, f in parts))
                        solver = z3.Solver()
                        solver.add(ctx.formula(disjoined) != ctx.formula(whole))
                        assert solver.check() == z3.unsat, (seed, q, target)
                        checked += 1
    assert checked > 0


@pytest.mark.parametrize(("make", "seed"), CASES)
def test_the_product_successor_table_is_the_guards_table(make, seed):
    prepared, _, dfa = make(seed)
    for objective in list(_objectives(prepared))[::3]:
        relation, _ = objective_relation(prepared, dfa, objective)
        product = relation.dfa
        if product.alphabet is None:
            continue
        seeded = product.successor_table()
        by_guards = {(q, letter): t for q in product.states for letter in product.alphabet
                     if (t := product._by_guards(q, letter)) is not None}
        assert seeded == by_guards


@pytest.mark.parametrize(("make", "seed"), CASES)
def test_shared_tables_equal_the_reference_construction(make, seed):
    prepared, policy, dfa = make(seed)
    plain = coreach_for(policy, dfa)
    shared = LetterQE(prepared)
    compared = 0
    for objective in _objectives(prepared):
        fast = compute_objective(prepared, dfa, objective, plain=plain, letter_qe=shared)
        reference = compute_objective(prepared, dfa, objective, plain=plain, optimize=False)
        assert set(fast.entries) == set(reference.entries)
        for key, entry in reference.entries.items():
            assert _equivalent(fast.entries[key], entry), (seed, objective.id, key)
            compared += 1
    assert compared > 0


def test_the_plain_worklist_equals_full_rounds():
    for seed in range(0, 30, 3):
        prepared, policy, dfa = _plain(seed)
        from src.offlineProcessor.channel import relation_for
        fast = compute_coreach(relation_for(policy, dfa))
        full = compute_coreach(relation_for(policy, dfa), optimize=False)
        for key, entry in full.entries.items():
            assert _equivalent(fast.entries[key], entry), (seed, key)


def test_a_letter_qe_serves_one_policy_only():
    prepared, _, dfa = _plain(0)
    other, _, other_dfa = _plain(3)
    relation, _ = objective_relation(other, other_dfa,
                                     action_objective(other, sorted(other.event_table)[0]))
    with pytest.raises(ValueError, match="one policy"):
        Z3Steps(relation, letter_qe=LetterQE(prepared))


def test_term_helpers_are_the_bindings():
    rng = random.Random(7)
    xs = [z3.Int(f"x{i}") for i in range(3)]
    bs = [z3.Bool(f"b{i}") for i in range(3)]

    def term(depth):
        choice = rng.randrange(6 if depth else 3)
        if choice == 0:
            return rng.choice(xs) > rng.randint(-2, 2)
        if choice == 1:
            return rng.choice(bs)
        if choice == 2:
            return z3.BoolVal(rng.random() < 0.5)
        if choice == 3:
            return z3.And(*[term(depth - 1) for _ in range(rng.randint(1, 3))])
        if choice == 4:
            return z3.Or(*[term(depth - 1) for _ in range(rng.randint(1, 3))])
        return z3.simplify(z3.Not(term(depth - 1)))

    for _ in range(3000):
        args = [term(3) for _ in range(rng.randint(1, 4))]
        assert W.mk_and(*args).eq(z3.And(*args))
        assert W.mk_or(*args).eq(z3.Or(*args))
        e = z3.simplify(args[0])
        assert W.is_false(e) == z3.is_false(e) and W.is_true(e) == z3.is_true(e)
        assert W.same(args[0], args[-1]) == args[0].eq(args[-1])
    other = z3.Context()
    assert W.is_false(z3.BoolVal(False, other)) and not W.is_false(z3.BoolVal(True, other))


def test_free_constants_keeps_the_walk_order():
    rng = random.Random(11)
    names = [z3.Int(f"v{i}") for i in range(6)]

    def old(expr):
        found, seen, stack = {}, set(), [expr]
        while stack:
            node = stack.pop()
            if node.get_id() in seen:
                continue
            seen.add(node.get_id())
            if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                found[node.decl().name()] = node
            stack.extend(node.children())
        return found

    for _ in range(2000):
        expr = z3.And(*[rng.choice(names) + rng.choice(names) > rng.randint(0, 3)
                        for _ in range(rng.randint(1, 5))])
        expr = z3.Exists(rng.sample(names, 2), expr) if rng.random() < 0.3 else expr
        new, ref = free_constants(expr), old(expr)
        assert list(new) == list(ref) and all(new[n].eq(ref[n]) for n in ref)


def test_letters_of_memo_returns_a_fresh_answer():
    prepared, _, _ = _plain(6)
    over = prepared.propositions
    for action in sorted(prepared.event_table):
        L._LETTERS.clear()
        fresh = L.letters_of(prepared, action, over)
        assert L.letters_of(prepared, action, over) is fresh          # memoised
        L._LETTERS.clear()
        assert L.letters_of(prepared, action, over) == fresh          # same answer again
