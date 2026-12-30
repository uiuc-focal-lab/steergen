"""F1: the table holds only the masks reachable from the empty store, and nothing changes.

`StepRelation.reachable` is the closure of the empty mask under `successors`. Three facts
make tabulating only those masks exact, and each is a test here:

1. **Sound.** Every store a slice can be in has a reachable mask: no concrete configuration
   reached from the initial one by accepted events lies outside it.
2. **Closed.** Every upward step from a reachable mask lands on a reachable mask, so the
   layered construction never looks up an entry it did not build.
3. **Same entries.** On the masks both hold, the reachable-only table and the full one are
   equivalent, entry by entry.

Plus: it actually prunes when registers are bound together, and a query for a mask
outside the table fails loudly instead of answering.
"""

from __future__ import annotations

import pytest
import z3
from src.automata.compile import compile_policy
from src.core.policy import uses_lists
from src.offlineProcessor.baseline import ExplicitOracle
from src.offlineProcessor.channel import relation_for
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.list_baseline import ListExplicitOracle
from src.parser.parse import parse
from src.parser.typecheck import check
from tests import list_policy_generator, policy_generator

# `a` and `b` are only ever bound together; `c` only once both are. Of the 8 subsets, only
# {}, {a, b} and {a, b, c} are reachable.
TOGETHER = """
policy Together {
  id : String
  register a : Int
  register b : Int
  register c : Int
  event load[↓a, ↓b]()
    well_formed a >= 0 and b >= 0
  eventLabel Load[↓a, ↓b] matches load when true
  event pick[↑a, ↑b, ↓c]()
    well_formed c >= 0
  eventLabel Pick[↑a, ↑b, ↓c] matches pick when true
  event use[↑c](local n : Int)
    well_formed n <= c
  eventLabel Use[↑c] matches use when n > 0
  formula G(Use[↑c] implies O Pick[↑a, ↑b, ↓c])
}
"""


def _compiled(source: str):
    policy = check(parse(source))
    return policy, compile_policy(policy).dfa


def _equivalent(a, b) -> bool:
    solver = z3.Solver()
    solver.add(z3.Not(a == b))
    return solver.check() == z3.unsat


def _plain(seed):
    return _compiled(policy_generator.generate(seed))


def _lists(seed):
    return _compiled(list_policy_generator.generate(seed))


CASES = [*(pytest.param(_plain, s, id=f"plain-{s}") for s in range(0, 30, 3)),
         *(pytest.param(_lists, *p.values, marks=p.marks, id=f"list-{p.values[0]}")
           for p in list_policy_generator.seeds(12))]


def test_masks_bound_together_are_pruned():
    policy, dfa = _compiled(TOGETHER)
    relation = relation_for(policy, dfa)
    assert len(relation.all_masks) == 8
    assert set(relation.masks) == {frozenset(), frozenset("ab"), frozenset("abc")}
    assert [len(m) for m in relation.masks] == sorted((len(m) for m in relation.masks),
                                                      reverse=True)
    full = relation_for(policy, dfa, reachable_only=False)
    assert full.masks == full.all_masks


@pytest.mark.parametrize(("make", "seed"), CASES)
def test_every_reached_store_has_a_reachable_mask(make, seed):
    policy, dfa = make(seed)
    relation = relation_for(policy, dfa)
    oracle = (ListExplicitOracle if uses_lists(policy) else ExplicitOracle)(policy, dfa)
    reached = oracle.reachable(depth=4)
    assert reached
    for state in reached:
        assert state.bound in relation.reachable, (seed, str(state))


@pytest.mark.parametrize(("make", "seed"), CASES)
def test_reachable_masks_are_closed_under_upward_steps(make, seed):
    relation = relation_for(*make(seed))
    assert frozenset() in relation.reachable
    for mask in relation.masks:
        for after in relation.upward(mask):
            assert after in relation.reachable, (seed, sorted(mask), sorted(after))


@pytest.mark.parametrize(("make", "seed"), [*CASES, pytest.param(
    lambda _: _compiled(TOGETHER), 0, id="together")])
def test_entries_equal_the_full_tables(make, seed):
    policy, dfa = make(seed)
    reach = compute_coreach(relation_for(policy, dfa))
    full = compute_coreach(relation_for(policy, dfa, reachable_only=False))
    assert set(reach.entries) <= set(full.entries)
    for key, entry in reach.entries.items():
        assert _equivalent(entry, full.entries[key]), (seed, key)


def test_a_mask_outside_the_table_is_an_error_not_an_answer():
    policy, dfa = _compiled(TOGETHER)
    table = compute_coreach(relation_for(policy, dfa))
    with pytest.raises(KeyError, match="no accepted event sequence"):
        table.query(dfa.initial, {"a": 1})
    assert table.query(dfa.initial, {"a": 1, "b": 2}) in ("SAT", "UNSAT")

