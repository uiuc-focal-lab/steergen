"""F10: sequences that end in exactly the refused event, with an exact onward condition.

The paper's fixed-depth occurrence `W^{a,k}` asks for k calls whose last one is *some* call
of `a`: the last call's arguments are free. The feedback also offers sequences that end in
the very event the model proposed, `a(v)` (`cascade.exact_paths`). Searching for those with
`W` as the onward condition is sound but not exact: `W` can hold after a prefix that has no
completion ending in `a(v)`, so the search backtracks through dead ends and may give up.

`ExactOnward` gives the exact condition instead. For a search of `depth` moves from a
configuration with mask `base`, `node(level, q, mask)` is a formula that holds exactly when
the moves chosen so far (at levels `< level`, leading to `(q, mask)`) can be completed by at
most `depth - level` more moves, the last of which is `a(v)`, landing where `Ext` holds:

    node(j, q, B) = OR over moves m of a from (q, B):
                        move(m, j) and pins(m, v) and Ext[m.target, m.after]
                 or OR over moves m of b != a from (q, B), when j + 1 < depth:
                        move(m, j) and pins(m) and node(j + 1, m.target, m.after)

* `move(m, j)` is the stepper's move formula with locals freshened by level (`e{j}`), and
  registers read through `x@r` (bound in `base`, instantiated with the store) or `y@r`.
  Masks only grow, so along any one path each register is bound at most once and one `y@r`
  per register is enough; different paths are different disjuncts. That is what lets the
  nodes be shared as a DAG: a node depends only on `(j, q, B)`, not on the prefix.
* `pins(m, v)` are `Stepper.pins` with the refused event as target: the last move carries
  exactly `v`'s locals and offered values, and every register `a(v)` binds or reads that is
  not stored yet is bound to `v`'s value by whichever move binds it (`prefer`). Registers
  already stored are read as stored, so `a(v)` with a stored register's wrong value has no
  model.
* Intermediate moves are not calls of `a`, as in `W^{a,k}` (the first call of `a` ends the
  sequence).

The node count is at most `depth × |reachable (q, B)|`, each with one disjunct per move,
built once per explained event and depth. `node(0, q, B)` decides the exact minimal depth
in one solver call per depth, and as the strict search's onward condition it never leads
into a dead end.
"""

from __future__ import annotations

import z3

from ..core.events import RawEvent
from ..onlineProcessor.slice_state import SliceState
from .search import Move, Stepper


class ExactOnward:
    """The exact onward conditions for paths of at most `depth` moves from `state` that end
    in exactly `target`, read against the plain extendability table `table`."""

    def __init__(self, stepper: Stepper, table, state: SliceState, target: RawEvent,
                 depth: int) -> None:
        self.stepper = stepper
        self.table = table
        self.state = state
        self.target = target
        self.depth = depth
        self.base = state.bound
        self._nodes: dict[tuple[int, int, frozenset], z3.ExprRef] = {}

    def goal(self, move: Move) -> bool:
        return move.action == self.target.action

    def node(self, level: int, q: int, mask) -> z3.ExprRef:
        """The exact condition at `(q, mask)` with `depth - level` moves left (at least one)."""
        key = (level, q, frozenset(mask))
        if key not in self._nodes:
            self._nodes[key] = self._build(level, q, frozenset(mask))
        return self._nodes[key]

    def _build(self, level: int, q: int, mask) -> z3.ExprRef:
        stepper, tag = self.stepper, f"e{level}"
        prefer = self.target.payload
        options = []
        for move in stepper.moves(q, mask):
            formula = stepper.move_formula(move, tag, self.base)
            if self.goal(move):
                pins = stepper.pins(move, tag, self.state, prefer, self.target)
                onward = stepper.onward(self.table, move.target, move.after, self.base)
            elif level + 1 < self.depth:
                pins = stepper.pins(move, tag, self.state, prefer, None)
                onward = self.node(level + 1, move.target, move.after)
            else:
                continue
            if z3.is_false(onward):
                continue
            options.append(z3.And(formula, *pins, onward))
        return z3.Or(*options) if options else z3.BoolVal(False)

    def onward(self, move: Move, remaining: int):
        """For `Stepper.search`: what must hold after `move` with `remaining` moves left. The
        refused event's move ends the path (`Ext`); any other move needs the exact node."""
        if self.goal(move):
            return self.table
        if remaining < 1:
            return None
        return Condition(self.node(self.depth - remaining, move.target, move.after))


class Condition:
    """A ready onward formula for `Stepper.search`, in place of a table to look up."""

    __slots__ = ("expr",)

    def __init__(self, expr: z3.ExprRef) -> None:
        self.expr = expr
