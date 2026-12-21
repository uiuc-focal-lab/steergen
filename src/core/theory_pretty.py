"""Typed theory formulas -> policy-language source.

`parser/pretty.py` renders the *source* AST; this renders the *checked* one, which is what
survives into `CheckedPolicy`. Anything shown to a generator or to a person — a task's
well-formedness condition, an explanation's blocking guard — comes through here, so the
output is the concrete syntax a policy author would have written, not a debug repr.
"""

from __future__ import annotations

from decimal import Decimal

from . import theory_ast as T
from .sorts import BOOL, STRING

# Binding strength, loosest first, matching grammar.lark's theory layers.
_OR, _AND, _NOT, _REL, _SUM, _PROD, _ATOM = range(7)
_ARITH_LEVEL = {"+": _SUM, "-": _SUM, "*": _PROD, "/": _PROD, "%": _PROD}


def render(node: T.Formula | T.Term) -> str:
    """Render a formula or term as policy source, parenthesised only where needed."""
    return _formula(node, _OR) if _is_formula(node) else _term(node, _OR)


def _is_formula(node) -> bool:
    return isinstance(node, (T.BoolConst, T.Not, T.And, T.Or, T.Cmp, T.InSet,
                             T.InRegex, T.InList, T.BoolVar))


def _wrap(text: str, inner: int, outer: int) -> str:
    return f"({text})" if inner < outer else text


def _formula(node: T.Formula, outer: int) -> str:
    if isinstance(node, T.BoolConst):
        return "true" if node.value else "false"
    if isinstance(node, T.BoolVar):
        return _term(node.term, _ATOM)
    if isinstance(node, T.Not):
        return _wrap(f"not {_formula(node.operand, _NOT)}", _NOT, outer)
    if isinstance(node, T.And):
        if not node.operands:
            return "true"
        body = " and ".join(_formula(o, _AND) for o in node.operands)
        return _wrap(body, _AND, outer)
    if isinstance(node, T.Or):
        if not node.operands:
            return "false"
        body = " or ".join(_formula(o, _OR + 1) for o in node.operands)
        return _wrap(body, _OR, outer)
    if isinstance(node, T.Cmp):
        body = f"{_term(node.left, _REL)} {node.op} {_term(node.right, _REL)}"
        return _wrap(body, _REL, outer)
    if isinstance(node, T.InSet):
        values = ", ".join(_const(v) for v in node.values)
        return _wrap(f"{_term(node.term, _REL)} in [{values}]", _REL, outer)
    if isinstance(node, T.InRegex):
        body = f'{_term(node.term, _REL)} in re"{node.pattern}"'
        return _wrap(body, _REL, outer)
    if isinstance(node, T.InList):
        return _wrap(f"{_term(node.term, _REL)} in {node.lst.name}", _REL, outer)
    raise TypeError(f"not a formula: {node!r}")


def _term(node: T.Term, outer: int) -> str:
    if isinstance(node, T.Var):
        return node.name
    if isinstance(node, T.ListLen):
        return f"len({node.lst.name})"
    if isinstance(node, T.ListLast):
        return f"{'prev' if node.back == 1 else 'last'}({node.lst.name})"
    if isinstance(node, T.Const):
        return _const(node)
    if isinstance(node, T.Neg):
        return _wrap(f"-{_term(node.operand, _PROD + 1)}", _PROD + 1, outer)
    if isinstance(node, T.Arith):
        level = _ARITH_LEVEL[node.op]
        body = (f"{_term(node.left, level)} {node.op} "
                f"{_term(node.right, level + 1)}")
        return _wrap(body, level, outer)
    raise TypeError(f"not a term: {node!r}")


def _const(node: T.Const) -> str:
    if node.sort == BOOL:
        return "true" if node.value else "false"
    if node.sort == STRING:
        escaped = str(node.value).replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if node.sort.is_enum:
        return str(node.value)
    if isinstance(node.value, Decimal):
        return format(node.value, "f")
    return str(node.value)
