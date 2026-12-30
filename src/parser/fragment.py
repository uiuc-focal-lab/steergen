"""Temporal fragment classification.

Decides which construction compiles a formula, before any backend is invoked. A maximal
past subformula is one not contained in another past subformula. When every such
subformula is future-free (`PAST_IN_FUTURE`), each compiles to a deterministic past monitor
that is producted with the future automaton. When one contains a future operator
(`MIXED_NESTED`), its truth at a position depends on the rest of the word, so no past
monitor exists for it; since M12 the whole formula is compiled through first-order logic
instead (`automata/fol_backend.py`). Every fragment compiles.
"""

from __future__ import annotations

from enum import StrEnum

from . import ast as A


class Fragment(StrEnum):
    FUTURE_ONLY = "FUTURE_ONLY"
    PAST_IN_FUTURE = "PAST_IN_FUTURE"
    MIXED_NESTED = "MIXED_NESTED"


def _ops(node: A.TFormula) -> set[str]:
    if isinstance(node, A.TUnary):
        return {node.op} | _ops(node.operand)
    if isinstance(node, A.TBinary):
        return {node.op} | _ops(node.left) | _ops(node.right)
    return set()


def has_future(node: A.TFormula) -> bool:
    return bool(_ops(node) & A.FUTURE_OPS)


def has_past(node: A.TFormula) -> bool:
    return bool(_ops(node) & A.PAST_OPS)


def maximal_past_subformulas(node: A.TFormula) -> tuple[A.TFormula, ...]:
    """Past-rooted subformulas that are not inside another past-rooted subformula."""
    if isinstance(node, A.TUnary):
        if node.op in A.PAST_OPS:
            return (node,)
        return maximal_past_subformulas(node.operand)
    if isinstance(node, A.TBinary):
        if node.op in A.PAST_OPS:
            return (node,)
        return maximal_past_subformulas(node.left) + maximal_past_subformulas(node.right)
    return ()


def offending_subformula(node: A.TFormula) -> A.TFormula | None:
    """The first maximal past subformula containing a future operator, if any: what makes a
    formula `MIXED_NESTED`."""
    for sub in maximal_past_subformulas(node):
        if has_future(sub):
            return sub
    return None


def classify(node: A.TFormula) -> Fragment:
    if not has_past(node):
        return Fragment.FUTURE_ONLY
    if offending_subformula(node) is not None:
        return Fragment.MIXED_NESTED
    return Fragment.PAST_IN_FUTURE
