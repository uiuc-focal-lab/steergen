"""M8 — the layered `CoReach` construction (spec §6.3), and the exact S5 for the monitor.

Only masks reachable from the empty store are built (`StepRelation.reachable`, F1): no
store has another mask, and every upward step from a reachable mask stays reachable.
Masks are processed in **decreasing** cardinality, so when layer `B` is built every strict
superset is already solved and one upward step can be answered by lookup:

    Exit[q,B](x_B)   := Terminal(q)
                        or OR_{B' > B, q'}  U_{B,B'}[q,q'] and CoReach[q',B'](x_B, y)

    X_0[q]           := Exit[q,B]
    X_{i+1}[q]       := X_i[q]  or  OR_{q'}  H_B[q,q'] and X_i[q']
    CoReach[q,B]     := X_{|Q|-1}[q]

Three rules that are easy to break and are each a test:

1. **Never mark a state visited.** One `(q, B)` stands for every valuation of `x_B`, and a
   state can be co-reachable under one valuation and not another. Alternatives combine by
   disjunction; an ordinary BFS "seen" set would silently drop the second route.
2. **Entries stay formulas.** `CoReach[q,B]` is a predicate over the stored values, never a
   boolean — that is the whole point of precomputing it offline.
3. **`|Q| - 1` rounds are exact, early stopping is only an optimisation.** A same-layer path
   that repeats `q` repeats the whole configuration `(q, B, x_B)`, so longer paths add
   nothing. Stopping when a round changes no entry is sound; the bound guarantees
   correctness with or without it, and the unoptimised path stays runnable to prove it.

`reduce=True` (M11, `reduce.py`) projects each edge's locals away once and eliminates each
upward step's fresh values, so an entry is quantifier-free over `x_B` and the slice id and
the online query is evaluation. Once the entries of a layer are quantifier-free, a round
that only restates them is detected *semantically* (`X_{i+1} → X_i` is valid) and the
smaller `X_i` is kept. `reduce=False` is the M8 construction, kept runnable as the
reference the reduced tables are tested against.
"""

from __future__ import annotations

import time

import z3

from .naming import is_slice_name
from .reduce import Reduction, eliminate, implies
from .step_relation import Mask, StepRelation
from .symbolic import Z3Steps
from .table import (
    X_PREFIX,
    CoReachExtendability,
    CoReachStats,
    CoReachTable,
    free_constants,
)
from .z3walk import is_false, mk_and, mk_or, same

__all__ = ["compute_coreach", "CoReachTable", "CoReachStats", "CoReachExtendability"]


def compute_coreach(relation: StepRelation, *, optimize: bool = True,
                    reduce: bool = True,
                    pinned: dict[int, dict[Mask, z3.BoolRef]] | None = None,
                    letter_qe=None) -> CoReachTable:
    """`pinned` gives the entries of some states for every mask, already known to be their
    `CoReach` (M13.6: in an objective product, a state whose objective is already met has
    the plain table's entry, one whose objective can no longer be met has `false`). Those
    entries are used as they are and never recomputed; the others are computed as always,
    and read the pinned ones where an edge leads into them.

    `letter_qe` (`symbolic.LetterQE`, with `reduce`) shares eliminated edge parts with
    every other table built with the same one: the explanation tables of a policy."""
    pinned = pinned or {}
    steps = Z3Steps(relation, letter_qe=letter_qe if reduce else None)
    states = sorted(relation.dfa.states)
    free = [q for q in states if q not in pinned]
    terminal = relation.dfa.terminal_states()
    entries: dict[tuple[int, Mask], z3.BoolRef] = {}
    stats = CoReachStats()
    reduction = Reduction() if reduce else None
    started = time.perf_counter()

    def edge(before: Mask, after: Mask, q: int, target: int, tag: str):
        if reduce:
            return steps.projected(before, after, q, target, tag, reduction)
        return steps.step(before, after, q, target, tag)

    stats.masks_total = len(relation.all_masks)
    for mask in relation.masks:                     # largest first; only reachable ones
        stats.masks += 1
        layer = _mask_tag(mask, relation.registers)

        # Exit: terminate now, or one strict upward step into an already-solved layer.
        exits: dict[int, z3.BoolRef] = {q: pinned[q][mask] for q in pinned}
        for q in free:
            disjuncts = [z3.BoolVal(q in terminal)]
            for after in relation.upward(mask):
                for target in relation.edge_targets(mask, after, q):
                    u = edge(mask, after, q, target, f"{layer}u")
                    if is_false(u):
                        stats.pruned_upward += 1
                        continue
                    onward = steps.lift(entries[(target, after)], mask, after)
                    if is_false(onward):
                        stats.pruned_upward += 1
                        continue
                    step = mk_and(u, onward)
                    if reduce and steps.letter_qe is not None:
                        step = steps.letter_qe.closed(step, lambda e: _close(e, reduction))
                    elif reduce:
                        step = _close(step, reduction)
                    disjuncts.append(step)
            exits[q] = z3.simplify(mk_or(*disjuncts))

        # Synchronous symbolic reverse BFS inside the layer. Disjunction, never "visited".
        # Only targets whose edge can be other than `false` are visited (`edge_targets`), and
        # whether an edge is `false` does not depend on the round (a round's tag only renames
        # locals), so the first round records each state's other targets and later rounds
        # visit only those, in the same order.
        #
        # With `optimize`, a round recomputes only the states with a target whose entry the
        # round before changed (`dirty`); every other state keeps its entry. That is exact:
        # if no target t of q changed in round i, then X_i[t] is the very term X_{i-1}[t], and
        # X_i[q] already holds every H[q,t] and X_{i-1}[t] (it was built from them, or kept from
        # a round where that held), so X_{i+1}[q] = X_i[q] or ... is equivalent to X_i[q].
        # Each round's entries are therefore equivalent to the full round's, and the |Q| - 1
        # bound stands. "Changed" is a different term, which over-approximates a different
        # predicate, so no state that needs recomputing is skipped.
        current = exits
        live: dict[int, list[int]] | None = None
        dirty: set[int] | None = None
        for round_ in range(1, len(states)):
            stats.rounds += 1
            tag = f"{layer}r{round_}"
            record = live is None
            if record:
                live = {}
            following: dict[int, z3.BoolRef] = dict(current)
            todo = free if (record or not optimize) else \
                [q for q in free if any(t in dirty for t in live[q])]
            for q in todo:
                disjuncts = [current[q]]
                kept = []
                for target in (relation.edge_targets(mask, mask, q) if record else live[q]):
                    h = edge(mask, mask, q, target, tag)
                    if is_false(h):
                        continue
                    kept.append(target)
                    if is_false(current[target]):
                        continue
                    disjuncts.append(mk_and(h, current[target]))
                if record:
                    live[q] = kept
                following[q] = z3.simplify(mk_or(*disjuncts))
            changed = {q for q in todo if not same(following[q], current[q])}
            if optimize and not changed:
                stats.early_stops += 1
                current = following
                break
            if optimize and reduce and _same(following, current, states):
                # X_i -> X_{i+1} holds by construction; the converse makes this round
                # a fixpoint, and X_i is the smaller formula for the same predicate.
                stats.early_stops += 1
                reduction.fixpoints += 1
                break
            current = following
            dirty = changed

        for q in states:
            entries[(q, mask)] = current[q]

    stats.seconds = time.perf_counter() - started
    stats.reduction = reduction
    return CoReachTable(dict(relation.sorts), tuple(states), entries, terminal, stats,
                        steps.ctx, slice_sorts=dict(relation.slice_sorts))


def _existentials(expr) -> list:
    return [c for name, c in free_constants(expr).items()
            if not name.startswith(X_PREFIX) and not is_slice_name(name)]


def _close(expr, reduction: Reduction):
    """`∃y, locals. expr` for one upward disjunct, or `expr` if they cannot be eliminated."""
    variables = _existentials(expr)
    if not variables:
        return expr
    reduced, kept = eliminate(expr, variables, reduction)
    reduction.upward += 1
    reduction.upward_kept += bool(kept)
    return reduced


def _same(following, current, states) -> bool:
    """Every `X_{i+1}[q] -> X_i[q]` proved valid. Only asked of quantifier-free entries: a
    free existential on the right would make the check mean something else."""
    for q in states:
        if same(following[q], current[q]):
            continue
        if _existentials(following[q]) or _existentials(current[q]):
            return False
        if not implies(following[q], current[q]):
            return False
    return True


def _mask_tag(mask: Mask, registers: tuple[str, ...]) -> str:
    """A short, stable name for a mask, used to keep freshened locals distinct per layer."""
    return "m" + "".join("1" if r in mask else "0" for r in registers)
