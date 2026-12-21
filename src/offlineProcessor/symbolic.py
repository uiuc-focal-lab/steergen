"""Step relations in Z3, freshened per use: the shared substrate of M7 and M8.

Composition happens in Z3, not in the project AST, for one reason: sharing. The layered
construction refers to every `X_i[q']` from |Q| places in round i+1, so as a tree the table
is exponential in the number of rounds. Z3 hash-conses its terms, so the same table is a DAG
of linear size, and `z3.simplify` works on it in place.

Freshening is by *tag*. Every use of a step relation gets its locals renamed with a tag that
is unique along any conjunctive path of the construction — the mask and the round in M8,
the depth in M7 — so two different events never share a local value by accident. `y@r` is
never renamed: a write-once register is bound at most once along a path, so its fresh value
is unique there by construction.
"""

from __future__ import annotations

from collections.abc import Mapping

import z3

from ..core import theory_ast as T
from ..core.events import Value
from .naming import slice_values
from .step_relation import Mask, StepRelation
from .table import check, free_constants  # noqa: F401  (`check` re-exported for M7)
from .theory_z3 import Z3Context
from .z3walk import is_false, mk_or, same


class LetterQE:
    """`∃locals. step ∧ exactly σ`, eliminated once per policy and shared by every table.

    Over an automaton with an alphabet an edge is a disjunction of parts, one per schema step
    and letter (`StepRelation.letter_parts`), and `∃` distributes over `∨`. A part's locals
    are its own event's, so

        ∃l. OR_i part_i(x, y, l)   =   OR_i ∃l_i. part_i(x, y, l_i)

    and each part depends only on its key — not on the automaton states the edge joins. The
    explanation tables are products of the policy automaton with objective automata (one per
    action and bound), so one part recurs in many edges of many tables; here it is eliminated
    once. A part whose locals elimination cannot all remove is kept as it is, its locals left
    free — implicitly existential, as every consumer reads them, and renamed per use like any
    edge's kept locals. With A the eliminated parts, `∃l. (A ∨ B(l)) = A ∨ ∃l. B(l)`.

    Bound to one policy object: a key names a schema of *that* policy.
    """

    def __init__(self, policy) -> None:
        self.policy = policy
        self._parts: dict[tuple, tuple[z3.BoolRef, tuple[T.Var, ...]]] = {}
        self._edges: dict[tuple, tuple[z3.BoolRef, tuple[T.Var, ...]]] = {}
        self._closed: dict[int, tuple[z3.BoolRef, z3.BoolRef]] = {}
        self._lifted: dict[tuple, tuple[z3.BoolRef, z3.BoolRef]] = {}
        self.computed = 0
        self.reused = 0

    def warm(self, relation, ctx: Z3Context | None = None) -> None:
        """Eliminate every part `relation` can ask for now (`all_letter_parts`), e.g. before
        forking workers that then share them."""
        if relation.policy is not self.policy:
            raise ValueError("a LetterQE is bound to one policy; this relation has another")
        ctx = ctx or Z3Context()
        for key, formula in relation.all_letter_parts():
            self.part(key, formula, ctx)

    def edge(self, keys: tuple, build):
        """The disjunction of the parts `keys` and the locals it keeps, built once: many
        automaton edges, in many tables, take exactly the same parts."""
        if keys not in self._edges:
            self._edges[keys] = build()
        return self._edges[keys]

    def lifted(self, expr, before, after, lift):
        """`lift(expr)` (`Z3Steps.lift`, a substitution), once per term and mask pair."""
        key = (expr.get_id(), before, after)
        hit = self._lifted.get(key)
        if hit is None or not same(hit[0], expr):
            hit = self._lifted[key] = (expr, lift(expr))
        return hit[1]

    def closed(self, expr, close):
        """`close(expr)` (`coreach._close`: `∃y, locals. expr` for one upward disjunct),
        computed once per term. Keyed by the term's id, with the term kept so the id stays
        its own."""
        key = expr.get_id()
        hit = self._closed.get(key)
        if hit is None or not same(hit[0], expr):
            hit = self._closed[key] = (expr, close(expr))
        return hit[1]

    def part(self, key: tuple, formula: T.Formula, ctx: Z3Context, reduction=None
             ) -> tuple[z3.BoolRef, tuple[T.Var, ...]]:
        """`(∃locals. part, ())` when every local could be eliminated; otherwise the part
        unchanged and all its locals, left free (as `Z3Steps.projected` keeps an edge)."""
        if key in self._parts:
            self.reused += 1
            return self._parts[key]
        self.computed += 1
        expr = ctx.formula(formula)
        locals_ = tuple(sorted({v for v in T.free_vars(formula) if v.kind == T.LOCAL},
                               key=lambda v: v.name))
        result = (expr, ())
        if locals_:
            from .reduce import eliminate
            reduced, kept = eliminate(expr, [ctx.var(v) for v in locals_], reduction)
            if reduction is not None:
                reduction.edges += 1
                reduction.edges_kept += bool(kept)
            result = (expr, locals_) if kept else (reduced, ())
        self._parts[key] = result
        return result


class Z3Steps:
    """`H` and `U` as Z3 expressions, instantiated with fresh locals on demand.

    With `letter_qe` (a `LetterQE` for the relation's policy), `projected` builds an edge
    from shared, already-eliminated parts whenever every part could be eliminated."""

    def __init__(self, relation: StepRelation, context: Z3Context | None = None,
                 letter_qe: LetterQE | None = None) -> None:
        if letter_qe is not None and letter_qe.policy is not relation.policy:
            raise ValueError("a LetterQE is bound to one policy; this relation has another")
        self.relation = relation
        self.ctx = context or Z3Context()
        self.letter_qe = letter_qe
        self._templates: dict[tuple, tuple[z3.BoolRef, tuple[T.Var, ...]]] = {}
        self._x: dict[str, z3.ExprRef] = {}
        self._false = z3.BoolVal(False)
        self._y: dict[str, z3.ExprRef] = {}

    # -- variables ---------------------------------------------------------------------

    def x(self, register: str):
        if register not in self._x:
            self._x[register] = self.ctx.var(self.relation.x(register))
        return self._x[register]

    def y(self, register: str):
        if register not in self._y:
            self._y[register] = self.ctx.var(self.relation.y(register))
        return self._y[register]

    def value(self, register: str, value: Value):
        sort = self.relation.sorts[register]
        return self.ctx.const(T.Const(value, sort))

    # -- relations ---------------------------------------------------------------------

    def _template(self, before: Mask, after: Mask, q: int, target: int):
        key = (before, after, q, target)
        if key not in self._templates:
            formula = self.relation.relation(before, after, q, target)
            locals_ = tuple(sorted({v for v in T.free_vars(formula) if v.kind == T.LOCAL},
                                   key=lambda v: v.name))
            self._templates[key] = (self.ctx.formula(formula), locals_)
        return self._templates[key]

    def step(self, before: Mask, after: Mask, q: int, target: int, tag: str):
        """`H` (after == before) or `U`, with every local renamed by `tag`."""
        expr, locals_ = self._template(before, after, q, target)
        return self.freshen(expr, locals_, tag)

    def projected(self, before: Mask, after: Mask, q: int, target: int, tag: str,
                  reduction=None):
        """`∃locals. step` (O4): the edge as a formula over `x_B` and `y` only, built once
        per edge and shared by every round. A local that cannot be eliminated stays
        existential and is freshened by `tag`, as `step` does."""
        key = ("projected", before, after, q, target)
        if key not in self._templates and self.letter_qe is not None:
            lettered = self._lettered(before, after, q, target, reduction)
            if lettered is not None:
                self._templates[key] = lettered
        if key not in self._templates:
            expr, locals_ = self._template(before, after, q, target)
            if locals_:
                from .reduce import eliminate
                reduced, kept = eliminate(expr, [self.ctx.var(v) for v in locals_],
                                          reduction)
                if reduction is not None:
                    reduction.edges += 1
                    reduction.edges_kept += bool(kept)
                if not kept:
                    expr, locals_ = reduced, ()
            self._templates[key] = (expr, locals_)
        expr, locals_ = self._templates[key]
        return self.freshen(expr, locals_, tag)

    def closed(self, before: Mask, after: Mask, q: int, target: int):
        """`∃locals. step`, the quantifier kept (`closed_coreach`): one term per edge, over
        `x_B` and `y`. Only the body is simplified, since `simplify` on the `∃` eliminates."""
        key = ("closed", before, after, q, target)
        if key not in self._templates:
            expr, locals_ = self._template(before, after, q, target)
            expr = z3.simplify(expr)
            names = free_constants(expr)
            bound = [self.ctx.var(v) for v in locals_ if v.name in names]
            self._templates[key] = (z3.Exists(bound, expr) if bound else expr, ())
        return self._templates[key][0]

    def _lettered(self, before: Mask, after: Mask, q: int, target: int, reduction):
        """The projected edge as the disjunction of its parts (`LetterQE`), with the locals
        of any part that kept them; None when there is no alphabet."""
        parts = self.relation.letter_parts(before, after, q, target)
        if parts is None:
            return None
        out, kept = [], {}
        for key, formula in parts:
            reduced, locals_ = self.letter_qe.part(key, formula, self.ctx, reduction)
            for v in locals_:
                kept[v.name] = v
            if not is_false(reduced):
                out.append(reduced)
        if not out:
            return self._false, ()
        return self.letter_qe.edge(
            tuple(key for key, _ in parts),
            lambda: (z3.simplify(mk_or(*out)), tuple(kept[n] for n in sorted(kept))))

    def freshen(self, expr, locals_: tuple[T.Var, ...], tag: str):
        if not locals_:
            return expr
        pairs = [(self.ctx.var(v), self.ctx.var(T.Var(f"{v.name}#{tag}", v.sort, v.kind)))
                 for v in locals_]
        return z3.substitute(expr, *pairs)

    def lift(self, expr, before: Mask, after: Mask):
        """Read a template over `x_after` from mask `before`: x@r := y@r for r newly bound."""
        if before == after:
            return expr
        if self.letter_qe is not None:
            return self.letter_qe.lifted(expr, before, after,
                                         lambda e: self._lift(e, before, after))
        return self._lift(expr, before, after)

    def _lift(self, expr, before: Mask, after: Mask):
        pairs = [(self.x(r), self.y(r)) for r in sorted(after - before)]
        return z3.substitute(expr, *pairs) if pairs else expr

    def instantiate(self, expr, store: Mapping[str, Value], slice_id: object = ""):
        """Substitute the stored values and the slice id: the online half of §7.2."""
        pairs = [(self.x(r), self.value(r, v)) for r, v in sorted(store.items())]
        pairs += [(self.ctx.var(T.Var(name, sort, T.SLICE)), self.ctx.const(T.Const(v, sort)))
                  for name, sort, v in slice_values(self.relation.slice_sorts, slice_id)]
        return z3.substitute(expr, *pairs)

