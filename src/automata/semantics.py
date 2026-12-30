"""Direct finite-trace semantics for the temporal AST.

This is the oracle. Every compiled automaton is checked against it on short traces, which
is what validates the parts no external tool can validate for us: the past abstraction, the
product, and the import itself.

Positions are 0-based over a word of label sets. `X` is strong next throughout, so it is
false at the last position and there is no weak next in the language.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations
from itertools import product as iproduct

from ..parser import ast as A

Word = Sequence[frozenset[str]]


def satisfies_at(formula: A.TFormula, word: Word, i: int) -> bool:
    n = len(word)
    if not 0 <= i < n:
        raise IndexError(f"position {i} outside a word of length {n}")

    if isinstance(formula, A.TTrue):
        return True
    if isinstance(formula, A.TFalse):
        return False
    if isinstance(formula, A.TEnd):
        return "End" in word[i]
    if isinstance(formula, A.TProp):
        return formula.name in word[i]

    if isinstance(formula, A.TUnary):
        op, inner = formula.op, formula.operand
        if op == "not":
            return not satisfies_at(inner, word, i)
        if op == "X":                                   # strong next
            return i + 1 < n and satisfies_at(inner, word, i + 1)
        if op == "Y":                                   # previous
            return i > 0 and satisfies_at(inner, word, i - 1)
        if op == "F":
            return any(satisfies_at(inner, word, j) for j in range(i, n))
        if op == "G":
            return all(satisfies_at(inner, word, j) for j in range(i, n))
        if op == "O":                                   # once
            return any(satisfies_at(inner, word, j) for j in range(0, i + 1))
        raise AssertionError(f"unhandled unary {op!r}")

    if isinstance(formula, A.TBinary):
        op, left, right = formula.op, formula.left, formula.right
        if op == "and":
            return satisfies_at(left, word, i) and satisfies_at(right, word, i)
        if op == "or":
            return satisfies_at(left, word, i) or satisfies_at(right, word, i)
        if op == "implies":
            return (not satisfies_at(left, word, i)) or satisfies_at(right, word, i)
        if op == "U":
            for j in range(i, n):
                if satisfies_at(right, word, j):
                    if all(satisfies_at(left, word, k) for k in range(i, j)):
                        return True
            return False
        if op == "S":
            for j in range(i, -1, -1):
                if satisfies_at(right, word, j):
                    if all(satisfies_at(left, word, k) for k in range(j + 1, i + 1)):
                        return True
            return False
        raise AssertionError(f"unhandled binary {op!r}")

    raise AssertionError(f"unhandled formula {formula!r}")


def satisfies(formula: A.TFormula, word: Word) -> bool:
    """Truth at the first position. The empty word is not a trace."""
    if len(word) == 0:
        raise ValueError("the empty word is not a trace")
    return satisfies_at(formula, word, 0)


def letters(propositions: Iterable[str]) -> tuple[frozenset[str], ...]:
    """Every subset of the propositions: the full alphabet 2^AP, for exhaustive tests."""
    names = sorted(propositions)
    return tuple(frozenset(c)
                 for size in range(len(names) + 1)
                 for c in combinations(names, size))


def traces(propositions: Iterable[str], max_length: int,
           *, end_symbol: str | None = "End",
           ordinary: Iterable[frozenset[str]] | None = None,
           ) -> tuple[tuple[frozenset[str], ...], ...]:
    """All runtime-shaped traces up to a length: ordinary letters then one `{End}`.

    Ordinary letters never contain `End`, and `End` occurs exactly once, last — the
    discipline §4.4 of the specification fixes and §10.8 asks to be tested. `ordinary`
    restricts the ordinary letters, e.g. to the feasible alphabet Σ (M13.4); by default they
    are every subset of `propositions`.
    """
    if ordinary is None:
        ordinary = letters(propositions)
    ordinary = list(dict.fromkeys(frozenset(letter) for letter in ordinary
                                  if end_symbol is None or end_symbol not in letter))
    out: list[tuple[frozenset[str], ...]] = []
    for length in range(0, max_length + 1):
        for prefix in iproduct(ordinary, repeat=length):
            out.append(tuple(prefix) + ((frozenset({end_symbol}),) if end_symbol else ()))
    return tuple(t for t in out if t)
