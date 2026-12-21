"""Replace maximal pure-past subformulas by fresh atoms.

This and the product in `product.py` are the only constructions steergen owns in the
automata layer; everything else is delegated. Both are validated against the direct
semantics, because no external tool can check a composition it did not perform.

Only `PAST_IN_FUTURE` formulas come here: a past subformula containing a future operator
is `MIXED_NESTED` and goes to `fol_backend.py` instead, so every subformula extracted here
is compilable by the past backend.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.diagnostics import Span
from ..parser import ast as A
from ..parser.fragment import maximal_past_subformulas

ATOM_PREFIX = "__past"


@dataclass(frozen=True)
class PastAbstraction:
    skeleton: A.TFormula
    """The formula with each maximal past subformula replaced by its atom."""

    parts: tuple[tuple[str, A.TFormula], ...]
    """(atom name, the pure-past subformula it stands for), in extraction order."""

    @property
    def atoms(self) -> frozenset[str]:
        return frozenset(name for name, _ in self.parts)


def abstract(formula: A.TFormula, *, taken: frozenset[str] = frozenset()) -> PastAbstraction:
    parts: list[tuple[str, A.TFormula]] = []
    counter = 0

    def fresh() -> str:
        nonlocal counter
        while f"{ATOM_PREFIX}{counter}" in taken:
            counter += 1
        name = f"{ATOM_PREFIX}{counter}"
        counter += 1
        return name

    def walk(node: A.TFormula) -> A.TFormula:
        if node in maximal_past_subformulas(node):
            name = fresh()
            parts.append((name, node))
            return A.TProp(name, (), node.span)
        if isinstance(node, A.TUnary):
            return A.TUnary(node.op, walk(node.operand), node.span)
        if isinstance(node, A.TBinary):
            return A.TBinary(node.op, walk(node.left), walk(node.right), node.span)
        return node

    skeleton = walk(formula)
    return PastAbstraction(skeleton, tuple(parts))


def atom_for(name: str) -> A.TProp:
    return A.TProp(name, (), Span.unknown())
