"""Checks every imported or composed automaton must pass.

Determinism and completeness are decided with Z3 over Boolean proposition variables rather
than by enumerating 2^AP, which is the point of keeping guards symbolic. Conformance
against the direct semantics is the check that covers what no external tool can: the past
abstraction, the product, and the import.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import z3

from ..parser import ast as A
from .semantics import satisfies, satisfies_at, traces
from .symbolic_dfa import (
    GAnd,
    GFalse,
    GNot,
    GOr,
    GProp,
    GTrue,
    Guard,
    SymbolicDFA,
    holds,
)


class ValidationError(AssertionError):
    """An automaton is not deterministic, not complete, or not what the formula means."""


def to_z3(guard: Guard):
    if isinstance(guard, GTrue):
        return z3.BoolVal(True)
    if isinstance(guard, GFalse):
        return z3.BoolVal(False)
    if isinstance(guard, GProp):
        return z3.Bool(guard.name)
    if isinstance(guard, GNot):
        return z3.Not(to_z3(guard.operand))
    if isinstance(guard, GAnd):
        return z3.And(*[to_z3(o) for o in guard.operands])
    if isinstance(guard, GOr):
        return z3.Or(*[to_z3(o) for o in guard.operands])
    raise AssertionError(f"unhandled guard {guard!r}")


def satisfiable(guard: Guard) -> bool:
    solver = z3.Solver()
    solver.add(to_z3(guard))
    return solver.check() == z3.sat


def valid(guard: Guard) -> bool:
    solver = z3.Solver()
    solver.add(z3.Not(to_z3(guard)))
    return solver.check() == z3.unsat


def _per_letter(dfa: SymbolicDFA) -> tuple[list[str], list[str]]:
    """Over an explicit alphabet: (nondeterminism, incompleteness) problems, exactly."""
    ambiguous, missing = [], []
    for state in sorted(dfa.states):
        for letter in dfa.alphabet:
            targets = {t.target for t in dfa.outgoing(state) if holds(t.guard, letter)}
            shown = "{" + ",".join(sorted(letter)) + "}"
            if len(targets) > 1:
                ambiguous.append(f"state {state}: {shown} leads to {sorted(targets)}")
            elif not targets:
                missing.append(f"state {state}: no transition on {shown}")
    return ambiguous, missing


def check_deterministic(dfa: SymbolicDFA) -> list[str]:
    """Outgoing guards must be pairwise contradictory at every state (on every letter of the
    alphabet, when the automaton has one)."""
    if dfa.alphabet is not None:
        return _per_letter(dfa)[0]
    problems: list[str] = []
    for state in sorted(dfa.states):
        out = dfa.outgoing(state)
        for i, first in enumerate(out):
            for second in out[i + 1:]:
                if first.target == second.target:
                    continue
                if satisfiable(GAnd((first.guard, second.guard))):
                    problems.append(
                        f"state {state}: guards {first.guard} -> {first.target} and "
                        f"{second.guard} -> {second.target} overlap")
    return problems


def check_complete(dfa: SymbolicDFA) -> list[str]:
    """Some outgoing guard must hold for every letter (of the alphabet, when there is one)."""
    if dfa.alphabet is not None:
        return _per_letter(dfa)[1]
    problems = []
    for state in sorted(dfa.states):
        out = dfa.outgoing(state)
        if not out:
            problems.append(f"state {state}: no outgoing transitions")
            continue
        if not valid(GOr(tuple(t.guard for t in out))):
            problems.append(f"state {state}: outgoing guards are not exhaustive")
    return problems


def conformance_failures(dfa: SymbolicDFA, formula: A.TFormula,
                         propositions: frozenset[str], max_length: int = 3,
                         *, at_last_position: bool = False,
                         letters: Iterable[frozenset[str]] | None = None,
                         ) -> list[Sequence[frozenset[str]]]:
    """Traces where the automaton and the direct semantics disagree.

    `at_last_position` is the past-automaton convention: such an automaton accepts a word
    exactly when the formula holds at its final position, not at its first. `letters`
    restricts the ordinary letters to the feasible alphabet Σ (M13.4): the automaton is only
    ever run on those, and an automaton built with Γ_Σ rejects every other.
    """
    if at_last_position:
        from itertools import product as iproduct

        from .semantics import letters

        words = [w for n in range(1, max_length + 1)
                 for w in iproduct(letters(propositions), repeat=n)]
        return [w for w in words
                if dfa.accepts(w) != satisfies_at(formula, w, len(w) - 1)]
    words = traces(propositions - {"End"}, max_length, ordinary=letters)
    return [w for w in words if dfa.accepts(w) != satisfies(formula, w)]


def validate(dfa: SymbolicDFA, formula: A.TFormula | None = None,
             *, max_length: int = 3, at_last_position: bool = False,
             letters: Iterable[frozenset[str]] | None = None) -> None:
    """Raise unless the automaton is deterministic, complete and means the formula (over
    the feasible letters `letters`, when given)."""
    problems = check_deterministic(dfa) + check_complete(dfa)
    if formula is not None:
        failures = conformance_failures(dfa, formula, dfa.propositions, max_length,
                                        at_last_position=at_last_position, letters=letters)
        problems += [
            "disagrees with the direct semantics on "
            + " ".join("{" + ",".join(sorted(letter)) + "}" for letter in word)
            for word in failures[:5]
        ]
    if problems:
        raise ValidationError("; ".join(problems))
