"""Source AST.

Immutable, span-carrying, and deliberately *untyped*: the parser records what was written,
the type checker decides what it means. No lark object survives past `parse.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.diagnostics import Span
from ..core.ports import BIND, EXTEND, USE, Port  # noqa: F401  (re-exported: parser API)

# --- theory expressions (source level) -------------------------------------------


@dataclass(frozen=True)
class SRef:
    """A bare name: local, register, enum constant, or `true`/`false`. Resolved later."""

    name: str
    span: Span


@dataclass(frozen=True)
class SIndex:
    """`name[i]`: component `i` of a tuple slice id (only `id` can be indexed)."""

    name: str
    index: int
    span: Span


@dataclass(frozen=True)
class SInt:
    value: int
    span: Span


@dataclass(frozen=True)
class SDecimal:
    value: str  # kept as text so no binary float rounding enters the semantics
    span: Span


@dataclass(frozen=True)
class SString:
    value: str
    span: Span


@dataclass(frozen=True)
class SArith:
    op: str  # + - * / %
    left: SExpr
    right: SExpr
    span: Span


@dataclass(frozen=True)
class SSign:
    op: str  # + or -
    operand: SExpr
    span: Span


@dataclass(frozen=True)
class SCompare:
    op: str  # <= >= == != < >
    left: SExpr
    right: SExpr
    span: Span


@dataclass(frozen=True)
class SList:
    items: tuple[SExpr, ...]
    span: Span


@dataclass(frozen=True)
class SRegex:
    pattern: str
    span: Span


@dataclass(frozen=True)
class SListFn:
    """F3: `last(L)`, `prev(L)`, `len(L)`, or `?L` (fn `"?"`) for a list `L`."""

    fn: str
    name: str
    span: Span


@dataclass(frozen=True)
class SListRef:
    """`e in L` for a declared list persistent variable `L` (M14)."""

    name: str
    span: Span


@dataclass(frozen=True)
class SMember:
    term: SExpr
    collection: SList | SRegex | SListRef
    negated: bool
    span: Span


@dataclass(frozen=True)
class SNot:
    operand: SExpr
    span: Span


@dataclass(frozen=True)
class SAnd:
    left: SExpr
    right: SExpr
    span: Span


@dataclass(frozen=True)
class SOr:
    left: SExpr
    right: SExpr
    span: Span


SExpr = (SRef | SIndex | SListFn
         | SInt | SDecimal | SString | SArith | SSign | SCompare | SMember | SNot
         | SAnd | SOr)


# --- temporal formulas -----------------------------------------------------------


@dataclass(frozen=True)
class TTrue:
    span: Span


@dataclass(frozen=True)
class TFalse:
    span: Span


@dataclass(frozen=True)
class TEnd:
    span: Span


@dataclass(frozen=True)
class TProp:
    name: str
    ports: tuple[Port, ...]
    span: Span


@dataclass(frozen=True)
class TUnary:
    op: str  # not X Y F G O
    operand: TFormula
    span: Span


@dataclass(frozen=True)
class TBinary:
    op: str  # and or implies U S
    left: TFormula
    right: TFormula
    span: Span


TFormula = TTrue | TFalse | TEnd | TProp | TUnary | TBinary

FUTURE_OPS = frozenset({"X", "F", "G", "U"})
PAST_OPS = frozenset({"Y", "O", "S"})


# --- declarations ----------------------------------------------------------------


@dataclass(frozen=True)
class SortDecl:
    name: str
    members: tuple[str, ...]  # non-empty => enum
    alias_of: str | None  # set => alias
    span: Span


@dataclass(frozen=True)
class IdField:
    name: str | None  # optional; components are read by position, id[i]
    sort_name: str
    span: Span


@dataclass(frozen=True)
class IdDecl:
    """`id : S` (a plain id) or `id : (n0 : S0, ...)` (a tuple id, read as id[i])."""

    fields: tuple[IdField, ...]
    is_tuple: bool
    span: Span


@dataclass(frozen=True)
class RegisterDecl:
    name: str
    sort_name: str
    span: Span


@dataclass(frozen=True)
class ListDecl:
    """`list L : S[k]`: a list persistent variable of capacity `k` (M14). `set L : S[k]`
    (F3, `is_set`): the same slots, but `+L` skips a value already held."""

    name: str
    sort_name: str
    capacity: int
    span: Span
    is_set: bool = False


@dataclass(frozen=True)
class LocalDecl:
    name: str
    sort_name: str
    span: Span


@dataclass(frozen=True)
class EventDecl:
    name: str
    ports: tuple[Port, ...]
    locals: tuple[LocalDecl, ...]
    well_formed: SExpr
    span: Span


@dataclass(frozen=True)
class EventLabelDecl:
    """A semantic label an event may carry. Only labels may appear in the temporal formula."""

    name: str
    ports: tuple[Port, ...]
    matches: str
    when: SExpr
    span: Span


@dataclass(frozen=True)
class GoalDecl:
    name: str
    params: tuple[LocalDecl, ...]
    formula: TFormula
    span: Span


@dataclass(frozen=True)
class ResponseDecl:
    """F6: the agent event `call` is always followed by exactly one of `results`, which the
    environment chooses (its values too). Every other event is the agent's."""

    call: str
    results: tuple[str, ...]
    span: Span


Declaration = (SortDecl | IdDecl | RegisterDecl | ListDecl | EventDecl | EventLabelDecl
               | GoalDecl | ResponseDecl)


@dataclass(frozen=True)
class Policy:
    name: str
    declarations: tuple[Declaration, ...]
    formula: TFormula
    span: Span

    def of_type(self, cls):
        return tuple(d for d in self.declarations if isinstance(d, cls))
