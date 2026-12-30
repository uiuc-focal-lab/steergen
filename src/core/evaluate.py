"""Concrete evaluation of the typed theory AST.

Deliberately independent of Z3: a guard evaluated here and encoded there must agree, and
the differential tests check exactly that. Integer division and modulo follow Python's
floor semantics, which the type checker keeps in range by requiring a positive literal
divisor.
"""

from __future__ import annotations

from decimal import Decimal

from . import theory_ast as T
from .regex import matches as regex_matches
from .sorts import BOOL, INT, REAL, STRING


class EvaluationError(Exception):
    """An unbound variable, or a value whose Python type contradicts its sort."""


class Undefined(EvaluationError):
    """`last(L)` / `prev(L)` on a list too short to have that element (F3).

    Formulas follow Kleene's strong three-valued logic: `and` is false if any operand is
    false, `or` is true if any operand is true, whatever the undefined operands; otherwise an
    undefined operand makes the whole undefined. Every caller already reads an
    `EvaluationError` as "does not hold", so an undecided guard or label is false. The
    offline lowering (`list_step_relation.definite`) computes exactly this, per mask."""


Env = dict[T.Var, object]


def _coerce(value: object, sort):
    if sort == INT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise EvaluationError(f"expected an Int, got {value!r}")
        return value
    if sort == REAL:
        if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
            raise EvaluationError(f"expected a Real, got {value!r}")
        return Decimal(value) if isinstance(value, int) else value
    if sort == BOOL:
        if not isinstance(value, bool):
            raise EvaluationError(f"expected a Bool, got {value!r}")
        return value
    if sort == STRING or sort.is_enum:
        if not isinstance(value, str):
            raise EvaluationError(f"expected a {sort}, got {value!r}")
        if sort.is_enum and value not in sort.members:
            raise EvaluationError(f"{value!r} is not a member of {sort}")
        return value
    raise EvaluationError(f"unsupported sort {sort}")


def eval_term(node: T.Term, env: Env):
    if isinstance(node, T.Var):
        if node not in env:
            raise EvaluationError(f"unbound variable {node.name!r}")
        return _coerce(env[node], node.sort)
    if isinstance(node, T.Const):
        return _coerce(node.value, node.sort)
    if isinstance(node, (T.ListLast, T.ListLen)):
        if node.lst not in env:
            raise EvaluationError(f"unbound list {node.lst.name!r}")
        elements = env[node.lst]
        if isinstance(node, T.ListLen):
            return len(elements)
        if len(elements) <= node.back:
            raise Undefined(f"{'prev' if node.back == 1 else 'last'}({node.lst.name}) of a "
                            f"list holding {len(elements)} element(s)")
        return _coerce(elements[-1 - node.back], node.sort)
    if isinstance(node, T.Neg):
        return -eval_term(node.operand, env)
    if isinstance(node, T.Arith):
        left = eval_term(node.left, env)
        right = eval_term(node.right, env)
        if node.sort == REAL:
            left, right = Decimal(left), Decimal(right)
        if node.op == "+":
            return left + right
        if node.op == "-":
            return left - right
        if node.op == "*":
            return left * right
        if node.op == "/":
            return left // right if node.sort == INT else left / right
        if node.op == "%":
            return left % right
        raise EvaluationError(f"unknown operator {node.op!r}")
    raise EvaluationError(f"unhandled term {node!r}")


_COMPARE = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def eval_formula(node: T.Formula, env: Env) -> bool:
    if isinstance(node, T.BoolConst):
        return node.value
    if isinstance(node, T.Not):
        return not eval_formula(node.operand, env)
    if isinstance(node, (T.And, T.Or)):
        # Kleene: a deciding operand (false for `and`, true for `or`) wins over an undefined
        # one, in any order, so the result never depends on how the operands are listed.
        decider = isinstance(node, T.Or)
        undefined = None
        for f in node.operands:
            try:
                if eval_formula(f, env) == decider:
                    return decider
            except Undefined as err:
                undefined = err
        if undefined is not None:
            raise undefined
        return not decider
    if isinstance(node, T.BoolVar):
        return bool(eval_term(node.term, env))
    if isinstance(node, T.Cmp):
        left = eval_term(node.left, env)
        right = eval_term(node.right, env)
        if isinstance(left, Decimal) or isinstance(right, Decimal):
            left, right = Decimal(left), Decimal(right)
        return _COMPARE[node.op](left, right)
    if isinstance(node, T.InSet):
        value = eval_term(node.term, env)
        options = [eval_term(c, env) for c in node.values]
        if isinstance(value, Decimal) or any(isinstance(o, Decimal) for o in options):
            value = Decimal(value)
            options = [Decimal(o) for o in options]
        return value in options
    if isinstance(node, T.InRegex):
        return regex_matches(node.regex, eval_term(node.term, env))
    if isinstance(node, T.InList):
        if node.lst not in env:
            raise EvaluationError(f"unbound list {node.lst.name!r}")
        value = eval_term(node.term, env)
        elements = [_coerce(e, node.lst.sort) for e in env[node.lst]]
        if isinstance(value, Decimal) or any(isinstance(e, Decimal) for e in elements):
            value = Decimal(value)
            elements = [Decimal(e) for e in elements]
        return value in elements
    raise EvaluationError(f"unhandled formula {node!r}")
