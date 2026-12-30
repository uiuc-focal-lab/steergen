"""M11 — offline quantifier elimination for the `CoReach` construction (plan §6.5, O3/O4).

Every table entry is a predicate over the stored values `x_B` and the slice id. Before M11 it
also carried *existential* variables: each event's locals, freshened once per round, and the
fresh values `y@r` of upward steps. An online query had to solve for all of them, and the
same edge appeared once per round under a new name, so Z3 could not share it.

Both kinds can be eliminated offline, one small formula at a time:

* **Edges (O4).** A local belongs to one event: `∃l. H(x, l) ∧ X(x)` is `(∃l. H(x, l)) ∧ X(x)`
  because `X` never mentions that event's locals. So each edge is projected once, to a
  formula over `x_B` (and `y` for an upward edge), and every round reuses the same term —
  no freshening, and Z3's hash-consing shares it across the whole table.
* **Upward steps (O3).** `∃y. U(x, y) ∧ CoReach[q', B'](x, y)` is eliminated per disjunct,
  after its edge and the upper layer are already quantifier-free. `∃` distributes over the
  disjunction, so the entry stays exact.

With both, an entry is quantifier-free over `x_B` and `s@id` alone, and an online query is
substitution plus simplification — evaluation, not SMT.

Elimination is complete for the finite sorts, `Bool` and linear arithmetic, and it removes a
string variable only when an equality fixes it. Anything else — a string variable with no
defining equality, a result that still has a quantifier, a tactic that gives up within its
budget — is *not an error*: the formula is returned unchanged and its variables stay
existential, exactly as before M11. `Reduction` counts both outcomes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import z3

from . import z3walk

#: Per elimination. A failed or slow one keeps the variables existential; it never loses one.
TACTIC_TIMEOUT_MS = 2000


@dataclass
class Reduction:
    """What elimination did during one construction."""

    edges: int = 0
    edges_kept: int = 0          # an edge that kept some local existential
    upward: int = 0
    upward_kept: int = 0         # an upward disjunct that kept some `y` or local
    fixpoints: int = 0           # layers stopped by the semantic fixpoint check
    strings: int = 0             # string groups eliminated by automata (M11c)
    strings_fallback: int = 0    # string groups the automata could not take: Z3's route


def _arithmetic(sort) -> bool:
    return sort.kind() in (z3.Z3_INT_SORT, z3.Z3_REAL_SORT, z3.Z3_BOOL_SORT,
                           z3.Z3_DATATYPE_SORT)


def has_quantifier(expr) -> bool:
    seen: set[int] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if node.get_id() in seen:
            continue
        seen.add(node.get_id())
        if z3.is_quantifier(node):
            return True
        stack.extend(node.children())
    return False


def _goal_formula(result) -> z3.BoolRef:
    """A tactic's result, as one formula. Every tactic used here yields one subgoal."""
    goals = list(result)
    parts = [z3.And(*g) if len(g) != 1 else g[0] for g in goals]
    if not goals:
        return z3.BoolVal(False)
    formula = parts[0] if len(parts) == 1 else z3.Or(*parts)
    return z3.simplify(formula)


def _apply(tactic: str, formula) -> z3.BoolRef | None:
    try:
        return _goal_formula(z3.TryFor(z3.Tactic(tactic), TACTIC_TIMEOUT_MS)(formula))
    except z3.Z3Exception:
        return None


def eliminate(expr: z3.BoolRef, variables: Sequence[z3.ExprRef],
              reduction: Reduction | None = None
              ) -> tuple[z3.BoolRef, tuple[z3.ExprRef, ...]]:
    """`∃variables. expr` without the quantifier, or with as little of it left as possible.

    Returns the formula and the variables still existential in it (their names unchanged,
    so the caller can freshen them as before). The result is always equivalent to
    `∃variables. expr` as a predicate over the other constants — a part that cannot be
    eliminated is kept as it was, never dropped.

    The quantifier is first pushed inwards (miniscoping): through a disjunction, and onto
    the conjuncts that mention the variable. A conjunct group that mentions *only*
    eliminated variables is a closed question and is settled by one solver call.

    A group whose eliminated variables are all strings goes to the automata first
    (`string_qe`, M11c): exact for the whole string fragment, closed or not, with no string
    solver. Only a group they cannot read takes the Z3 route.
    """
    global _REDUCTION
    names = frozenset(v.decl().name() for v in variables)
    _REDUCTION = reduction
    try:
        with z3walk.shared():
            result = z3.simplify(_scope(z3.simplify(expr), names, depth=0))
            left = _constants(result)
    finally:
        _REDUCTION = None
    kept = tuple(v for v in variables if v.decl().name() in left)
    return result, kept


#: M11c's automata pre-pass. Off only in tests that must exercise the Z3 fallback route.
STRING_AUTOMATA = True

#: The counters of the elimination in progress (single-threaded, set by `eliminate`).
_REDUCTION: Reduction | None = None


#: How far a conjunction is split into disjuncts to push `∃` through them.
_MAX_SPLIT = 8
_MAX_DEPTH = 6


def _scope(expr, names: frozenset[str], depth: int):
    """`∃names. expr`, miniscoped. Variables it cannot remove are left free (existential)."""
    here = _constants(expr) & names
    if not here:
        return expr
    if z3.is_or(expr):
        return z3.Or(*(_scope(d, names, depth) for d in expr.children()))
    conjuncts = list(expr.children()) if z3.is_and(expr) else [expr]
    parts = []
    for group in _components(conjuncts, names):
        parts.append(_group(group, names, depth))
    return z3.And(*parts) if len(parts) != 1 else parts[0]


def _components(conjuncts, names: frozenset[str]):
    """Conjuncts grouped by shared eliminated variables; a conjunct with none is alone."""
    groups: list[tuple[set[str], list]] = []
    for c in conjuncts:
        mine = _constants(c) & names
        joined = [g for g in groups if g[0] & mine]
        merged: tuple[set[str], list] = (set(mine), [c])
        for g in joined:
            merged[0].update(g[0])
            merged[1][:0] = g[1]
            groups.remove(g)
        groups.append(merged)
    return [g[1] for g in groups]


def _group(conjuncts, names: frozenset[str], depth: int):
    formula = z3.And(*conjuncts) if len(conjuncts) != 1 else conjuncts[0]
    mentioned = _constants(formula)
    local = mentioned & names
    if not local:
        return formula
    variables = [v for v in _constant_nodes(formula) if v.decl().name() in local]
    string = z3.StringSort()
    if STRING_AUTOMATA and all(v.sort() == string for v in variables):
        from .string_qe import eliminate as eliminate_strings
        reduced = eliminate_strings(formula, variables)
        if _REDUCTION is not None:
            _REDUCTION.strings += reduced is not None
            _REDUCTION.strings_fallback += reduced is None
        if reduced is not None:
            return reduced
    if not (mentioned - names):
        # A closed question: decide it now.
        verdict = _decide(formula)
        return formula if verdict is None else z3.BoolVal(verdict)
    # One disjunctive conjunct: ∃y. C ∧ (D1 ∨ D2) = ∃y. (C ∧ D1) ∨ ∃y. (C ∧ D2).
    ors = [c for c in conjuncts if z3.is_or(c)]
    if ors and depth < _MAX_DEPTH and ors[0].num_args() <= _MAX_SPLIT:
        split, rest = ors[0], [c for c in conjuncts if not c.eq(ors[0])]
        return z3.Or(*(_scope(z3.simplify(z3.And(*rest, d)), names, depth + 1)
                       for d in split.children()))
    return _tactics(formula, variables)


def _tactics(formula, variables):
    """`qe-light` removes a variable an equality defines, of any sort; `qe` the arithmetic
    rest, tried only when every remaining variable is of a sort it decides."""
    result = _apply("qe-light", z3.Exists(variables, formula))
    if result is not None and has_quantifier(result):
        if all(_arithmetic(s) for s in _bound_sorts(result)):
            result = _apply("qe", result)
    if result is None or has_quantifier(result):
        return formula
    return result


def _decide(formula) -> bool | None:
    solver = z3.Solver()
    solver.set("timeout", TACTIC_TIMEOUT_MS)
    solver.add(formula)
    verdict = solver.check()
    if verdict == z3.sat:
        return True
    return False if verdict == z3.unsat else None


def _constant_nodes(expr) -> list:
    return z3walk.constant_nodes(expr)


def _constants(expr) -> frozenset[str]:
    """The names of the uninterpreted constants in `expr` (bound variables excluded)."""
    return z3walk.constants(expr)


def _bound_sorts(expr) -> list:
    sorts = []
    seen: set[int] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if node.get_id() in seen:
            continue
        seen.add(node.get_id())
        if z3.is_quantifier(node):
            sorts.extend(node.var_sort(i) for i in range(node.num_vars()))
            stack.append(node.body())
        else:
            stack.extend(node.children())
    return sorts


def implies(stronger: z3.BoolRef, weaker: z3.BoolRef, *, timeout_ms: int = TACTIC_TIMEOUT_MS
            ) -> bool:
    """True only when `stronger → weaker` is proved valid. `UNKNOWN` answers False."""
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(stronger, z3.Not(weaker))
    return solver.check() == z3.unsat
