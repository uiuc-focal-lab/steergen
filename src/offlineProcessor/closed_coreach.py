"""`CoReach` with its quantifiers kept: the `closed` arm, for measuring what elimination saves.

Same layers and rounds as `coreach.py`, and no elimination at all. Each edge's locals are
bound once by an explicit `∃`, and each upward step's fresh values by another, so an entry
is a closed formula over `x_B` and the slice id. An edge is one term, shared by every round,
which `compute_coreach(reduce=False)` cannot do: it renames the locals per round, so no two
rounds ever look alike and every layer runs the full `|Q| - 1` rounds. That cost is the
renaming's, not the quantifiers'.

`z3.simplify` is not neutral here: it drops a variable an equality defines, or that only its
own conjunct mentions, which is elimination. So while a layer is built each `∃` term stands
behind a fresh Boolean atom, and `simplify` sees only the atoms. The terms are substituted
back when the layer is done, never simplified, and whatever Z3 can remove from them it
removes online, where the arm pays for it.

The atoms also decide the fixpoint. `X_{i+1} -> X_i` proved with the terms as free atoms
holds for whatever they mean, so a round that restates its predecessor is detected with no
reasoning under a quantifier. A failed proof only costs a round: `|Q| - 1` stays the bound.
"""

from __future__ import annotations

import time

import z3

from .coreach import _existentials, _mask_tag
from .reduce import has_quantifier, implies
from .step_relation import Mask, StepRelation
from .symbolic import Z3Steps
from .table import CoReachStats, CoReachTable

__all__ = ["compute_closed_coreach"]

ATOM_PREFIX = "e!"


class _Atoms:
    """One layer's `∃` terms, each behind a Boolean. A quantifier-free term stands for
    itself, so the theory still reads it."""

    def __init__(self, layer: str) -> None:
        self.layer = layer
        self.pairs: dict[int, tuple[z3.BoolRef, z3.BoolRef]] = {}

    def of(self, term: z3.BoolRef) -> z3.BoolRef:
        if not has_quantifier(term):
            return term
        key = term.get_id()
        if key not in self.pairs:
            name = f"{ATOM_PREFIX}{self.layer}.{len(self.pairs)}"
            self.pairs[key] = (z3.Bool(name), term)    # holding `term` keeps its id unique
        return self.pairs[key][0]

    def expand(self, expr: z3.BoolRef) -> z3.BoolRef:
        return z3.substitute(expr, *self.pairs.values()) if self.pairs else expr


def compute_closed_coreach(relation: StepRelation) -> CoReachTable:
    steps = Z3Steps(relation)
    states = sorted(relation.dfa.states)
    terminal = relation.dfa.terminal_states()
    entries: dict[tuple[int, Mask], z3.BoolRef] = {}
    stats = CoReachStats()
    started = time.perf_counter()

    stats.masks_total = len(relation.all_masks)
    for mask in relation.masks:                     # largest first; only reachable ones
        stats.masks += 1
        atoms = _Atoms(_mask_tag(mask, relation.registers))

        exits: dict[int, z3.BoolRef] = {}
        for q in states:
            disjuncts = [z3.BoolVal(q in terminal)]
            for after in relation.upward(mask):
                for target in relation.targets(q):
                    u = steps.closed(mask, after, q, target)
                    onward = steps.lift(entries[(target, after)], mask, after)
                    if z3.is_false(u) or z3.is_false(onward):
                        stats.pruned_upward += 1
                        continue
                    disjuncts.append(atoms.of(_bound(z3.And(u, onward))))
            exits[q] = z3.simplify(z3.Or(*disjuncts))

        current = exits
        for _ in range(1, len(states)):
            stats.rounds += 1
            following: dict[int, z3.BoolRef] = {}
            for q in states:
                disjuncts = [current[q]]
                for target in relation.targets(q):
                    h = steps.closed(mask, mask, q, target)
                    if z3.is_false(h) or z3.is_false(current[target]):
                        continue
                    disjuncts.append(z3.And(atoms.of(h), current[target]))
                following[q] = z3.simplify(z3.Or(*disjuncts))
            if all(following[q].eq(current[q]) for q in states):
                stats.early_stops += 1
                break
            if all(following[q].eq(current[q]) or implies(following[q], current[q])
                   for q in states):
                stats.early_stops += 1             # `current` is the smaller formula
                break
            current = following

        for q in states:
            entries[(q, mask)] = atoms.expand(current[q])

    stats.seconds = time.perf_counter() - started
    return CoReachTable(dict(relation.sorts), tuple(states), entries, terminal, stats,
                        steps.ctx, slice_sorts=dict(relation.slice_sorts))


def _bound(expr: z3.BoolRef) -> z3.BoolRef:
    """`∃y. expr` for the fresh values of one upward step, unsimplified."""
    fresh = _existentials(expr)
    return z3.Exists(fresh, expr) if fresh else expr
