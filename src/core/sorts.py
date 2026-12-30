"""Sorts.

Four predeclared sorts plus nominal enums. `sort Money = Real` is a *transparent* alias:
it resolves to `Real`, so `Money` and `Real` are the same sort and no coercion is needed.
Enums are nominal — two enums with the same members are different sorts.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sort:
    name: str
    members: tuple[str, ...] = ()

    @property
    def is_enum(self) -> bool:
        return bool(self.members)

    @property
    def is_numeric(self) -> bool:
        return self in (INT, REAL)

    def __str__(self) -> str:
        return self.name


BOOL = Sort("Bool")
INT = Sort("Int")
REAL = Sort("Real")
STRING = Sort("String")

PREDECLARED: dict[str, Sort] = {s.name: s for s in (BOOL, INT, REAL, STRING)}


def numeric_join(left: Sort, right: Sort) -> Sort | None:
    """Int promotes to Real; anything else must match exactly."""
    if not (left.is_numeric and right.is_numeric):
        return None
    return REAL if REAL in (left, right) else INT


def compatible(left: Sort, right: Sort) -> bool:
    """Equality-compatibility: identical, or both numeric (Int promotes to Real)."""
    return left == right or numeric_join(left, right) is not None
