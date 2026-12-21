"""Z3 lowering for the typed theory AST.

Z3 stays behind this module: nothing above it imports z3, and no Z3 object appears in a
public API. Expressions are built structurally, never from strings, so a policy can never
be reinterpreted by Z3's parser.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

import z3

from ..core import theory_ast as T
from ..core.regex import (
    ReAny,
    ReChar,
    ReClass,
    ReConcat,
    ReEpsilon,
    Regex,
    ReRepeat,
    ReUnion,
)
from ..core.sorts import BOOL, INT, REAL, STRING, Sort


class SatStatus(StrEnum):
    SAT = "SAT"
    UNSAT = "UNSAT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class SatResult:
    """UNKNOWN is deliberately distinct from UNSAT: the monitor must fail closed on it."""

    status: SatStatus
    model: dict[str, object] | None = None
    reason: str | None = None

    @property
    def is_sat(self) -> bool:
        return self.status is SatStatus.SAT

    def __bool__(self) -> bool:
        return self.is_sat


def string_val(text: str) -> z3.SeqRef:
    """A Z3 string constant with exactly these characters.

    `z3.StringVal` parses escapes in its argument, so the Python string `x\\u{41}` would
    become `xA` inside Z3 while every concrete check sees seven characters. Values reach
    Z3 from the model's output, so they are passed as code points, never as text.
    """
    ctx = z3.main_ctx()
    codes = (ctypes.c_uint * len(text))(*(ord(c) for c in text))
    return z3.SeqRef(z3.Z3_mk_u32string(ctx.ref(), len(text), codes), ctx)


def string_of(expr) -> str:
    """The characters of a Z3 string constant (`as_string` escapes some of them)."""
    ctx = expr.ctx.ref()
    n = z3.Z3_get_string_length(ctx, expr.as_ast())
    codes = (ctypes.c_uint * n)()
    z3.Z3_get_string_contents(ctx, expr.as_ast(), n, codes)
    return "".join(chr(c) for c in codes)


# Z3's context is process-wide and refuses to declare an enumeration sort name twice, so
# the registry has to outlive any one Z3Context.
_ENUM_CACHE: dict[Sort, tuple] = {}
_ENUM_NAMES: dict[str, Sort] = {}


#: Lowered formulas a context remembers before it starts over (`Z3Context.formula`).
LOWERING_MEMO = 200_000


class Z3Context:
    """Lowers the typed AST to Z3. Enum sorts come from a process-wide registry.

    `formula` and `regex` remember what they lowered, by node identity: the offline build
    lowers the same well-formedness and label formulas (shared `SchemaStep` objects) once per
    automaton edge. Z3 hash-conses terms, so the remembered term is the very term lowering
    again would build. The node is kept with its term, so its id cannot be reused while the
    entry exists; past `LOWERING_MEMO` entries the memo starts over.
    """

    def _memo(self) -> dict:
        memo = self.__dict__.get("_lowered")
        if memo is None or len(memo) > LOWERING_MEMO:
            memo = self.__dict__["_lowered"] = {}
        return memo

    def enum(self, sort: Sort):
        cached = _ENUM_CACHE.get(sort)
        if cached is not None:
            return cached
        # Two policies may declare different enums under the same name; give the second one
        # a distinct Z3 name rather than letting Z3 reject the declaration.
        z3_name = sort.name
        if z3_name in _ENUM_NAMES:
            z3_name = f"{sort.name}!{abs(hash(sort.members)) % 100000}"
        z3_sort, constructors = z3.EnumSort(z3_name, list(sort.members))
        _ENUM_NAMES[sort.name] = sort
        _ENUM_CACHE[sort] = (z3_sort, dict(zip(sort.members, constructors, strict=True)))
        return _ENUM_CACHE[sort]

    def sort(self, sort: Sort):
        if sort == BOOL:
            return z3.BoolSort()
        if sort == INT:
            return z3.IntSort()
        if sort == REAL:
            return z3.RealSort()
        if sort == STRING:
            return z3.StringSort()
        if sort.is_enum:
            return self.enum(sort)[0]
        raise NotImplementedError(f"no Z3 sort for {sort}")

    def var(self, var: T.Var):
        return z3.Const(var.name, self.sort(var.sort))

    def const(self, node: T.Const):
        sort = node.sort
        if sort == BOOL:
            return z3.BoolVal(bool(node.value))
        if sort == INT:
            return z3.IntVal(int(node.value))
        if sort == REAL:
            return z3.RealVal(str(node.value))
        if sort == STRING:
            return string_val(str(node.value))
        if sort.is_enum:
            return self.enum(sort)[1][str(node.value)]
        raise NotImplementedError(f"no Z3 constant for {sort}")

    # -- terms ---------------------------------------------------------------
    def term(self, node: T.Term):
        if isinstance(node, T.Var):
            return self.var(node)
        if isinstance(node, T.Const):
            return self.const(node)
        if isinstance(node, T.Neg):
            return -self.term(node.operand)
        if isinstance(node, T.Arith):
            left, right = self.term(node.left), self.term(node.right)
            if node.sort == REAL:
                left, right = _to_real(left), _to_real(right)
            if node.op == "+":
                return left + right
            if node.op == "-":
                return left - right
            if node.op == "*":
                return left * right
            if node.op == "/":
                return left / right
            if node.op == "%":
                return left % right
            raise NotImplementedError(f"operator {node.op!r}")
        raise NotImplementedError(f"term {node!r}")

    # -- formulas ------------------------------------------------------------
    def formula(self, node: T.Formula):
        memo = self._memo()
        hit = memo.get(id(node))
        if hit is not None and hit[0] is node:
            return hit[1]
        lowered = self._formula(node)
        memo[id(node)] = (node, lowered)
        return lowered

    def _formula(self, node: T.Formula):
        if isinstance(node, T.BoolConst):
            return z3.BoolVal(node.value)
        if isinstance(node, T.Not):
            return z3.Not(self.formula(node.operand))
        if isinstance(node, T.And):
            return z3.And(*[self.formula(f) for f in node.operands]) if node.operands \
                else z3.BoolVal(True)
        if isinstance(node, T.Or):
            return z3.Or(*[self.formula(f) for f in node.operands]) if node.operands \
                else z3.BoolVal(False)
        if isinstance(node, T.BoolVar):
            return self.term(node.term)
        if isinstance(node, T.Cmp):
            left, right = self.term(node.left), self.term(node.right)
            if _needs_real(node.left, node.right):
                left, right = _to_real(left), _to_real(right)
            return {
                "<": lambda: left < right,
                "<=": lambda: left <= right,
                ">": lambda: left > right,
                ">=": lambda: left >= right,
                "==": lambda: left == right,
                "!=": lambda: left != right,
            }[node.op]()
        if isinstance(node, T.InSet):
            term = self.term(node.term)
            options = []
            for value in node.values:
                lowered = self.const(value)
                if _needs_real(node.term, value):
                    options.append(_to_real(term) == _to_real(lowered))
                else:
                    options.append(term == lowered)
            return z3.Or(*options) if len(options) > 1 else options[0]
        if isinstance(node, T.InRegex):
            return z3.InRe(self.term(node.term), self.regex(node.regex))
        raise NotImplementedError(f"formula {node!r}")

    # -- regular expressions --------------------------------------------------
    def regex(self, node: Regex):
        memo = self._memo()
        hit = memo.get(id(node))
        if hit is not None and hit[0] is node:
            return hit[1]
        lowered = self._regex(node)
        memo[id(node)] = (node, lowered)
        return lowered

    def _regex(self, node: Regex):
        if isinstance(node, ReEpsilon):
            return z3.Re("")
        if isinstance(node, ReChar):
            return z3.Re(string_val(node.char))
        if isinstance(node, ReAny):
            return z3.AllChar(z3.ReSort(z3.StringSort()))
        if isinstance(node, ReClass):
            ranges = [z3.Range(string_val(lo), string_val(hi)) for lo, hi in node.ranges]
            union = ranges[0] if len(ranges) == 1 else z3.Union(*ranges)
            if node.negated:
                return z3.Intersect(z3.AllChar(z3.ReSort(z3.StringSort())),
                                    z3.Complement(union))
            return union
        if isinstance(node, ReConcat):
            parts = [self.regex(p) for p in node.parts]
            return parts[0] if len(parts) == 1 else z3.Concat(*parts)
        if isinstance(node, ReUnion):
            options = [self.regex(o) for o in node.options]
            return options[0] if len(options) == 1 else z3.Union(*options)
        if isinstance(node, ReRepeat):
            body = self.regex(node.body)
            if (node.low, node.high) == (0, None):
                return z3.Star(body)
            if (node.low, node.high) == (1, None):
                return z3.Plus(body)
            if (node.low, node.high) == (0, 1):
                return z3.Option(body)
            if node.high == 0:
                # z3py reads `Loop(r, lo, 0)` as "at least lo, no upper bound": r{0} is ε.
                return z3.Re("")
            if node.high is None:
                return z3.Concat(z3.Loop(body, node.low, node.low), z3.Star(body))
            return z3.Loop(body, node.low, node.high)
        raise NotImplementedError(f"regex {node!r}")

    # -- quantification and solving -------------------------------------------
    def exists(self, variables, formula: T.Formula):
        """Existentially close over `variables`; an empty list returns the body."""
        body = self.formula(formula)
        bound = [self.var(v) for v in variables]
        return z3.Exists(bound, body) if bound else body

    def decode(self, model, var: T.Var):
        value = model.eval(self.var(var), model_completion=True)
        return _decode_value(value, var.sort)


def _needs_real(*terms) -> bool:
    sorts = {t.sort for t in terms}
    return REAL in sorts and INT in sorts


def _to_real(expr):
    return z3.ToReal(expr) if expr.sort() == z3.IntSort() else expr


def _decode_value(value, sort: Sort):
    if sort == BOOL:
        return z3.is_true(value)
    if sort == INT:
        return value.as_long()
    if sort == REAL:
        return Decimal(value.as_fraction().numerator) / Decimal(value.as_fraction().denominator)
    if sort == STRING:
        return string_of(value)
    if sort.is_enum:
        return str(value)
    raise NotImplementedError(f"cannot decode {sort}")


def is_satisfiable(formula: T.Formula, *, timeout_ms: int | None = None,
                   context: Z3Context | None = None) -> SatResult:
    """Decide a closed-or-free theory formula. Free variables are implicitly existential."""
    ctx = context or Z3Context()
    solver = z3.Solver()
    if timeout_ms is not None:
        solver.set("timeout", timeout_ms)
    solver.add(ctx.formula(formula))
    verdict = solver.check()
    if verdict == z3.sat:
        model = solver.model()
        decoded = {v.name: ctx.decode(model, v) for v in sorted(T.free_vars(formula),
                                                               key=lambda v: v.name)}
        return SatResult(SatStatus.SAT, decoded)
    if verdict == z3.unsat:
        return SatResult(SatStatus.UNSAT)
    return SatResult(SatStatus.UNKNOWN, reason=solver.reason_unknown())


def is_valid(formula: T.Formula, *, timeout_ms: int | None = None) -> SatResult:
    """Validity by refutation; SAT here means the negation is satisfiable, i.e. not valid."""
    negated = T.Not(formula)
    result = is_satisfiable(negated, timeout_ms=timeout_ms)
    if result.status is SatStatus.SAT:
        return SatResult(SatStatus.UNSAT, result.model)  # a counterexample
    if result.status is SatStatus.UNSAT:
        return SatResult(SatStatus.SAT)
    return result
