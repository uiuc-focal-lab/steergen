"""Canonical, fully parenthesised printing.

Full parenthesisation is deliberate: `pretty` is the round-trip oracle for the grammar, so
it must not depend on the precedence it is meant to check.
"""

from __future__ import annotations

from . import ast as A


def _ports(ports: tuple[A.Port, ...]) -> str:
    return ", ".join(str(p) for p in ports)


def expr(node: A.SExpr) -> str:
    if isinstance(node, A.SRef):
        return node.name
    if isinstance(node, A.SIndex):
        return f"{node.name}[{node.index}]"
    if isinstance(node, A.SInt):
        return str(node.value)
    if isinstance(node, A.SDecimal):
        return node.value
    if isinstance(node, A.SString):
        return '"' + node.value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(node, A.SListFn):
        return f"?{node.name}" if node.fn == "?" else f"{node.fn}({node.name})"
    if isinstance(node, A.SArith):
        return f"({expr(node.left)} {node.op} {expr(node.right)})"
    if isinstance(node, A.SSign):
        return f"({node.op}{expr(node.operand)})"
    if isinstance(node, A.SCompare):
        return f"({expr(node.left)} {node.op} {expr(node.right)})"
    if isinstance(node, A.SMember):
        op = "not in" if node.negated else "in"
        if isinstance(node.collection, A.SList):
            rhs = "[" + ", ".join(expr(i) for i in node.collection.items) + "]"
        elif isinstance(node.collection, A.SListRef):
            rhs = node.collection.name
        else:
            rhs = 're"' + node.collection.pattern + '"'
        return f"({expr(node.term)} {op} {rhs})"
    if isinstance(node, A.SNot):
        return f"(not {expr(node.operand)})"
    if isinstance(node, A.SAnd):
        return f"({expr(node.left)} and {expr(node.right)})"
    if isinstance(node, A.SOr):
        return f"({expr(node.left)} or {expr(node.right)})"
    raise AssertionError(f"unhandled expression {node!r}")


def formula(node: A.TFormula) -> str:
    if isinstance(node, A.TTrue):
        return "true"
    if isinstance(node, A.TFalse):
        return "false"
    if isinstance(node, A.TEnd):
        return "End"
    if isinstance(node, A.TProp):
        return f"{node.name}[{_ports(node.ports)}]"
    if isinstance(node, A.TUnary):
        return f"({node.op} {formula(node.operand)})"
    if isinstance(node, A.TBinary):
        return f"({formula(node.left)} {node.op} {formula(node.right)})"
    raise AssertionError(f"unhandled formula {node!r}")


def declaration(node: A.Declaration) -> str:
    if isinstance(node, A.SortDecl):
        body = "{ " + ", ".join(node.members) + " }" if node.members else node.alias_of
        return f"sort {node.name} = {body}"
    if isinstance(node, A.IdDecl):
        if not node.is_tuple:
            return f"id : {node.fields[0].sort_name}"
        return "id : (" + ", ".join(f"{f.name} : {f.sort_name}" if f.name else f.sort_name
                                    for f in node.fields) + ")"
    if isinstance(node, A.RegisterDecl):
        return f"register {node.name} : {node.sort_name}"
    if isinstance(node, A.ListDecl):
        return f"{'set' if node.is_set else 'list'} {node.name} : {node.sort_name}[{node.capacity}]"
    if isinstance(node, A.EventDecl):
        locals_ = ", ".join(f"{d.name} : {d.sort_name}" for d in node.locals)
        return (f"event {node.name}[{_ports(node.ports)}]({locals_})\n"
                f"  well_formed {expr(node.well_formed)}")
    if isinstance(node, A.EventLabelDecl):
        return (f"eventLabel {node.name}[{_ports(node.ports)}]\n"
                f"  matches {node.matches}\n"
                f"  when {expr(node.when)}")
    if isinstance(node, A.GoalDecl):
        params = ", ".join(f"{d.name} : {d.sort_name}" for d in node.params)
        return f"goal {node.name}({params})\n  formula {formula(node.formula)}"
    if isinstance(node, A.ResponseDecl):
        return f"response {node.call} -> {' | '.join(node.results)}"
    raise AssertionError(f"unhandled declaration {node!r}")


def policy(node: A.Policy) -> str:
    body = "\n".join(declaration(d) for d in node.declarations)
    return f"policy {node.name} {{\n{body}\nformula {formula(node.formula)}\n}}"
