"""Checked policy -> validated deterministic symbolic automaton.

The default route (M13) sends every formula, whatever its fragment, through ltlf2dfa's own
translation to MONA (`mona_backend.py`), conjoined with the feasible-alphabet constraint Γ_Σ
when the letters Σ are known. MONA does every product and every minimization.

`route="legacy"` keeps the pre-M13 dispatch, used as a test oracle:

- `FUTURE_ONLY` goes to Spot;
- `PAST_IN_FUTURE` goes to Spot for the skeleton and to MONA for each pure-past part,
  then through the product (`product.py`);
- `MIXED_NESTED` (a future operator inside a past one, M12) goes whole to the
  first-order translation (`fol_backend.py`), which MONA decides exactly.

`End` is an ordinary proposition, and the trace's final letter is `{End}`, so
`Terminal(q)` is `delta(q, {End})` being accepting. The specification allows the other
convention; this is the one steergen uses everywhere.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..core.policy import uses_lists
from ..parser import ast as A
from ..parser.fragment import Fragment, classify
from ..parser.typecheck import CheckedPolicy
from .fol_backend import FolBackend
from .ltlf2dfa_backend import Ltlf2DfaBackend
from .mona_backend import MonaBackend
from .past_abstraction import abstract
from .product import compose_past
from .spot_backend import SpotBackend
from .symbolic_dfa import END, SymbolicDFA
from .validate import validate as run_validation


@dataclass(frozen=True)
class CompiledAutomaton:
    dfa: SymbolicDFA
    fragment: Fragment
    past_parts: tuple[tuple[str, A.TFormula], ...] = ()
    """The pure-past subformulas that were compiled separately and producted in."""

    @property
    def terminal(self) -> frozenset[int]:
        return self.dfa.terminal_states()


ROUTES = ("mona", "legacy")


def compile_formula(formula: A.TFormula, propositions: frozenset[str], *,
                    letters: Iterable[frozenset[str]] | None = None, route: str = "mona",
                    mona_backend=None, future_backend=None, past_backend=None,
                    mixed_backend=None,
                    validate: bool = True, validate_length: int = 3) -> CompiledAutomaton:
    """`letters`, when given, is the feasible alphabet Σ over `propositions` (`End`
    excluded): the automaton is built for, and validated on, Σ-words only."""
    if route not in ROUTES:
        raise ValueError(f"unknown route {route!r}; expected one of {ROUTES}")
    alphabet = propositions | {END}
    fragment = classify(formula)
    if letters is not None:
        letters = tuple(frozenset(s) for s in letters)

    if route == "mona":
        dfa = (mona_backend or MonaBackend()).compile(formula, alphabet, letters=letters)
        if letters is not None:
            dfa = dfa.restrict_to((*letters, frozenset({END})))
        if validate:
            run_validation(dfa, formula, max_length=validate_length, letters=letters)
        return CompiledAutomaton(dfa, fragment)

    future_backend = future_backend or SpotBackend()
    past_backend = past_backend or Ltlf2DfaBackend(past=True)

    if fragment is Fragment.MIXED_NESTED:
        dfa = (mixed_backend or FolBackend()).compile(formula, alphabet)
        if validate:
            run_validation(dfa, formula, max_length=validate_length)
        return CompiledAutomaton(dfa, fragment)

    if fragment is Fragment.FUTURE_ONLY:
        dfa = future_backend.compile(formula, alphabet)
        if validate:
            run_validation(dfa, formula, max_length=validate_length)
        return CompiledAutomaton(dfa, fragment)

    abstraction = abstract(formula, taken=alphabet)
    skeleton_alphabet = alphabet | abstraction.atoms
    skeleton = future_backend.compile(abstraction.skeleton, skeleton_alphabet)

    monitors = []
    for name, part in abstraction.parts:
        monitor = past_backend.compile(part, alphabet)
        if validate:
            run_validation(monitor, part, max_length=validate_length,
                           at_last_position=True)
        monitors.append((name, monitor))

    dfa = compose_past(skeleton, monitors, alphabet)
    if validate:
        run_validation(dfa, formula, max_length=validate_length)
    return CompiledAutomaton(dfa, fragment, abstraction.parts)


def compile_policy(policy: CheckedPolicy, *, restrict: bool = True,
                   **kwargs) -> CompiledAutomaton:
    """Compile a checked policy's formula over the labels it reads (`AP_Phi`).

    Declared labels the formula never mentions are left out: removing them from every letter
    cannot change the formula's truth, and each one would double the letters validation
    enumerates. Whoever steps this automaton must still evaluate every label it reads —
    `StepContext` and `StepRelation` check that, rather than reading a missing label as false.
    """
    if restrict and kwargs.get("route", "mona") == "mona" and "letters" not in kwargs:
        from ..offlineProcessor.letters import feasible_letters

        enumerated = policy
        if uses_lists(policy):                   # M14: the list channel's letter view
            from ..offlineProcessor.list_letters import letters_view
            enumerated = letters_view(policy)
        kwargs["letters"] = feasible_letters(enumerated, policy.formula_propositions)
    return compile_formula(policy.formula, policy.formula_propositions, **kwargs)
