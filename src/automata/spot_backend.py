"""Spot adapter: the future fragment.

Spot does the translation; this module only serializes, imports and checks. Two behaviours
of the toolchain are pinned here because they are easy to get silently wrong:

- DSL `X` is strong next and must be emitted as Spot's `X[!]`, never weak next.
- `spot.to_finite` drops the parts of the Büchi automaton that are not alive, which leaves
  the result incomplete; it is re-completed afterwards.
- Completion must happen *after* `to_finite`, never before. Asking `translate` for a
  complete Büchi automaton adds a sink whose transitions are alive, which breaks
  `to_finite`'s assumption that `alive` only ever switches from true to false: it then
  returns an automaton with no transitions at all. `not (X true)` — "this is the last
  position" — compiles to the empty language that way, and a generated-formula test is
  what caught it.
"""

from __future__ import annotations

from ..parser import ast as A
from ..parser.fragment import Fragment
from .backend import AlphabetCoding, BackendUnavailable, TranslationError
from .symbolic_dfa import (
    FALSE,
    TRUE,
    GProp,
    Guard,
    StateId,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_not,
    g_or,
)

_UNARY = {"not": "!", "X": "X[!]", "F": "F", "G": "G"}
_BINARY = {"and": "&", "or": "|", "implies": "->", "U": "U"}


def serialize(formula: A.TFormula, encode: dict[str, str]) -> str:
    """Render to Spot syntax, fully parenthesised, with mangled proposition names."""
    if isinstance(formula, A.TTrue):
        return "1"
    if isinstance(formula, A.TFalse):
        return "0"
    if isinstance(formula, A.TEnd):
        return encode["End"]
    if isinstance(formula, A.TProp):
        return encode[formula.name]
    if isinstance(formula, A.TUnary):
        if formula.op not in _UNARY:
            raise TranslationError(f"{formula.op!r} is not in the future fragment")
        return f"({_UNARY[formula.op]}({serialize(formula.operand, encode)}))"
    if isinstance(formula, A.TBinary):
        if formula.op not in _BINARY:
            raise TranslationError(f"{formula.op!r} is not in the future fragment")
        left = serialize(formula.left, encode)
        right = serialize(formula.right, encode)
        return f"({left} {_BINARY[formula.op]} {right})"
    raise AssertionError(f"unhandled formula {formula!r}")


def _guard_of(spot_formula, decode: dict[str, str]) -> Guard:
    kind = spot_formula.kindstr()
    if kind == "tt":
        return TRUE
    if kind == "ff":
        return FALSE
    if kind == "ap":
        symbol = spot_formula.ap_name()
        if symbol not in decode:
            raise TranslationError(f"Spot returned an unknown atom {symbol!r}")
        return GProp(decode[symbol])
    if kind == "Not":
        return g_not(_guard_of(spot_formula[0], decode))
    if kind == "And":
        return g_and(*[_guard_of(child, decode) for child in spot_formula])
    if kind == "Or":
        return g_or(*[_guard_of(child, decode) for child in spot_formula])
    raise TranslationError(f"unsupported Spot guard node {kind!r}")


class SpotBackend:
    name = "spot"
    capability = frozenset({Fragment.FUTURE_ONLY})

    def available(self) -> bool:
        try:
            import spot  # noqa: F401
        except ImportError:
            return False
        return True

    def compile(self, formula: A.TFormula, propositions: frozenset[str]) -> SymbolicDFA:
        try:
            import spot
        except ImportError as err:  # pragma: no cover - environment dependent
            raise BackendUnavailable(
                "the Spot Python bindings are not installed; "
                "install them from conda-forge (`conda install -c conda-forge spot`)"
            ) from err

        coding = AlphabetCoding.of(propositions)
        encode, decode = coding.encode, coding.decode
        source = serialize(formula, encode)

        ltl = spot.from_ltlf(spot.formula(source))
        automaton = spot.translate(ltl, "generic", "deterministic")
        finite = spot.complete(spot.to_finite(automaton))

        if not finite.prop_state_acc():
            raise TranslationError("Spot returned transition-based acceptance")

        bdd_dict = finite.get_dict()
        transitions: list[SymbolicTransition] = []
        accepting: set[StateId] = set()
        for state in range(finite.num_states()):
            if list(finite.state_acc_sets(state).sets()):
                accepting.add(state)
            for edge in finite.out(state):
                guard = _guard_of(spot.bdd_to_formula(edge.cond, bdd_dict), decode)
                transitions.append(SymbolicTransition(state, guard, edge.dst))

        return SymbolicDFA(
            propositions=propositions,
            states=frozenset(range(finite.num_states())),
            initial=finite.get_init_state_number(),
            accepting=frozenset(accepting),
            transitions=tuple(transitions),
        )
