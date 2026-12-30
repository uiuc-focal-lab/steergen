"""Typed, backend-neutral theory AST.

This is what the type checker produces and what both the concrete evaluator and the Z3
lowering consume, so a guard can never mean one thing when evaluated and another when
encoded. No Z3 object appears here.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .regex import Regex
from .sorts import BOOL, INT, REAL, STRING, Sort

LOCAL = "local"
REGISTER = "register"
PARAM = "param"  # query parameters, used by parameterised objectives later
#: The slice id: persistent like a register, but bound from the first event of the slice,
#: so it has no port and no bit in the register mask.
SLICE = "slice"
#: A list persistent variable (M14). Its `Var` has the element sort and only ever appears as
#: `InList.lst`, `ListLast.lst` or `ListLen.lst`; the list's value is the tuple of its
#: elements in the order they were appended (F3: duplicates allowed).
LIST = "list"


@dataclass(frozen=True)
class Var:
    name: str
    sort: Sort
    kind: str = LOCAL

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Const:
    """A literal. `value` is int, Decimal, str, bool, or an enum member name."""

    value: object
    sort: Sort

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class Arith:
    op: str  # + - * / %
    left: Term
    right: Term
    sort: Sort


@dataclass(frozen=True)
class Neg:
    operand: Term
    sort: Sort


@dataclass(frozen=True)
class ListLast:
    """`last(L)` (`back == 0`) or `prev(L)` (`back == 1`) for a list persistent variable `L`
    (F3): the element `back` places before the end, read from the post-update list like a
    register. Undefined when the list holds `back` elements or fewer; a formula reading an
    undefined value follows Kleene's three-valued logic and counts as false where it is
    undecided (`core.evaluate`, `list_step_relation.definite`)."""

    lst: Var
    back: int
    sort: Sort


@dataclass(frozen=True)
class ListLen:
    """`len(L)` (F3): how many elements list `L` holds after the event. Always defined."""

    lst: Var
    sort: Sort = INT


Term = Var | Const | Arith | Neg | ListLast | ListLen


@dataclass(frozen=True)
class BoolConst:
    value: bool


@dataclass(frozen=True)
class Not:
    operand: Formula


@dataclass(frozen=True)
class And:
    operands: tuple[Formula, ...]


@dataclass(frozen=True)
class Or:
    operands: tuple[Formula, ...]


@dataclass(frozen=True)
class Cmp:
    op: str  # <= >= == != < >
    left: Term
    right: Term


@dataclass(frozen=True)
class InSet:
    """Membership in a finite set of constants. Sugar for a disjunction of equalities."""

    term: Term
    values: tuple[Const, ...]


@dataclass(frozen=True)
class InRegex:
    term: Term
    regex: Regex
    pattern: str  # the source text, kept for diagnostics and rendering


@dataclass(frozen=True)
class InList:
    """`term in L` for a list persistent variable `L` (M14): true iff some element of the
    list equals `term`, false on an empty list. `lst` is a `Var` of kind `LIST`.

    Only the list channel ever sees one: the online evaluator reads the list's tuple, and the
    offline relation rewrites it into equalities over the filled slots before any solver,
    eliminator or letter enumeration reads the formula."""

    term: Term
    lst: Var


@dataclass(frozen=True)
class BoolVar:
    """A Bool-sorted term used directly as a formula."""

    term: Term


Formula = BoolConst | Not | And | Or | Cmp | InSet | InRegex | InList | BoolVar

TRUE = BoolConst(True)
FALSE = BoolConst(False)


def sort_of(term: Term) -> Sort:
    return term.sort


def conjoin(*formulas: Formula) -> Formula:
    """Flattening conjunction. `And(())` is `true`, which is what an empty guard means."""
    parts: list[Formula] = []
    for f in formulas:
        if isinstance(f, BoolConst):
            if not f.value:
                return FALSE
            continue
        if isinstance(f, And):
            parts.extend(f.operands)
        else:
            parts.append(f)
    if not parts:
        return TRUE
    return parts[0] if len(parts) == 1 else And(tuple(parts))


def disjoin(*formulas: Formula) -> Formula:
    parts: list[Formula] = []
    for f in formulas:
        if isinstance(f, BoolConst):
            if f.value:
                return TRUE
            continue
        if isinstance(f, Or):
            parts.extend(f.operands)
        else:
            parts.append(f)
    if not parts:
        return FALSE
    return parts[0] if len(parts) == 1 else Or(tuple(parts))


def free_vars(node: Formula | Term) -> frozenset[Var]:
    if isinstance(node, Var):
        return frozenset({node})
    if isinstance(node, (Const, BoolConst)):
        return frozenset()
    if isinstance(node, (ListLast, ListLen)):
        return frozenset({node.lst})
    if isinstance(node, Arith):
        return free_vars(node.left) | free_vars(node.right)
    if isinstance(node, Neg):
        return free_vars(node.operand)
    if isinstance(node, Not):
        return free_vars(node.operand)
    if isinstance(node, (And, Or)):
        out: frozenset[Var] = frozenset()
        for f in node.operands:
            out |= free_vars(f)
        return out
    if isinstance(node, Cmp):
        return free_vars(node.left) | free_vars(node.right)
    if isinstance(node, InSet):
        return free_vars(node.term)
    if isinstance(node, InRegex):
        return free_vars(node.term)
    if isinstance(node, InList):
        return free_vars(node.term) | {node.lst}
    if isinstance(node, BoolVar):
        return free_vars(node.term)
    raise AssertionError(f"unhandled node {node!r}")


def substitute(node, mapping: dict[Var, Term]):
    """Capture-free by construction: the language has no binders."""
    if isinstance(node, Var):
        return mapping.get(node, node)
    if isinstance(node, (Const, BoolConst, ListLast, ListLen)):
        return node                       # a list is never substituted, only lowered
    if isinstance(node, Arith):
        return Arith(node.op, substitute(node.left, mapping),
                     substitute(node.right, mapping), node.sort)
    if isinstance(node, Neg):
        return Neg(substitute(node.operand, mapping), node.sort)
    if isinstance(node, Not):
        return Not(substitute(node.operand, mapping))
    if isinstance(node, And):
        return And(tuple(substitute(f, mapping) for f in node.operands))
    if isinstance(node, Or):
        return Or(tuple(substitute(f, mapping) for f in node.operands))
    if isinstance(node, Cmp):
        return Cmp(node.op, substitute(node.left, mapping), substitute(node.right, mapping))
    if isinstance(node, InSet):
        return InSet(substitute(node.term, mapping), node.values)
    if isinstance(node, InRegex):
        return InRegex(substitute(node.term, mapping), node.regex, node.pattern)
    if isinstance(node, InList):
        return InList(substitute(node.term, mapping), node.lst)
    if isinstance(node, BoolVar):
        inner = substitute(node.term, mapping)
        if isinstance(inner, Const) and inner.sort == BOOL:
            return BoolConst(bool(inner.value))
        return BoolVar(inner)
    raise AssertionError(f"unhandled node {node!r}")


def rename(node, suffix: str, kinds: frozenset[str] | None = None):
    """Freshen variables by suffixing their names. Used at composition boundaries."""
    targets = {v: Var(f"{v.name}{suffix}", v.sort, v.kind)
               for v in free_vars(node)
               if kinds is None or v.kind in kinds}
    return substitute(node, targets)


__all__ = [
    "LOCAL", "REGISTER", "PARAM", "SLICE", "LIST", "Var", "Const", "Arith", "Neg", "ListLast",
    "ListLen", "Term",
    "BoolConst", "Not", "And", "Or", "Cmp", "InSet", "InRegex", "InList", "BoolVar", "Formula",
    "TRUE", "FALSE", "conjoin", "disjoin", "free_vars", "substitute", "rename", "sort_of",
    "BOOL", "INT", "REAL", "STRING", "Decimal",
]


def list_reads(node) -> frozenset:
    """The `last`/`prev`/`len` reads in a term or formula (F3)."""
    if isinstance(node, (ListLast, ListLen)):
        return frozenset({node})
    if isinstance(node, (Var, Const, BoolConst)):
        return frozenset()
    if isinstance(node, Arith):
        return list_reads(node.left) | list_reads(node.right)
    if isinstance(node, (Neg, Not)):
        return list_reads(node.operand)
    if isinstance(node, (And, Or)):
        out: frozenset = frozenset()
        for f in node.operands:
            out |= list_reads(f)
        return out
    if isinstance(node, Cmp):
        return list_reads(node.left) | list_reads(node.right)
    if isinstance(node, (InSet, InRegex, InList, BoolVar)):
        return list_reads(node.term)
    raise AssertionError(f"unhandled node {node!r}")
