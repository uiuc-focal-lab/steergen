"""Every temporal formula through ltlf2dfa's own translation and MONA (M13.2).

The whole formula — future, past and mixed nesting alike — is turned into ltlf2dfa formula
objects, one class per operator, and ltlf2dfa writes the MONA sentence (`to_mona`). MONA
builds the minimal DFA: every product and every minimization is MONA's. What is ours:

* the one-to-one mapping from our AST to ltlf2dfa's classes (`to_library`);
* evaluating the root at position 0, with past operators that sit at the root rewritten by
  exact identities (`at_start`) — ltlf2dfa evaluates a past root at the *last* position,
  and writes `0-1` for `Y` at position 0, which MONA rejects;
* the feasible-alphabet constraint Γ_Σ (`feasible`), an ordinary conjunct.

**Γ_Σ.** An event of action `A` carries a letter of `letters(A)` (`offlineProcessor/
letters.py`), and the automaton reads nothing but those letters and `{End}`. Conjoining
`G(⋁_{σ∈Σ} cube(σ))` therefore changes no decision on any trace the system produces, and
MONA's minimal DFA of `L(φ) ∩ Σ*` sends every other letter to one rejecting sink. Two
states of it are told apart only by Σ-words, so it is minimal over Σ as well.

MONA runs in a private directory with a timeout (`fol_backend.run_mona`); ltlf2dfa's own
`to_dfa` is not used, because it writes its program into ltlf2dfa's package directory.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..parser import ast as A
from ..parser.fragment import Fragment
from .backend import AlphabetCoding, BackendUnavailable, TranslationError
from .fol_backend import _HEADER, run_mona
from .symbolic_dfa import (
    END,
    TRUE,
    GProp,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_not,
    g_or,
)

Letter = frozenset[str]


def at_start(node: A.TFormula) -> A.TFormula:
    """`node` evaluated at position 0, with every past operator reachable from the root
    through Boolean connectives resolved: at position 0, `Y φ` is false, `O φ` is `φ` and
    `φ S ψ` is `ψ`. Operators under a future one are left alone."""
    if isinstance(node, A.TUnary):
        if node.op == "Y":
            return A.TFalse(node.span)
        if node.op == "O":
            return at_start(node.operand)
        if node.op == "not":
            return A.TUnary("not", at_start(node.operand), node.span)
        return node                                              # X F G
    if isinstance(node, A.TBinary):
        if node.op == "S":
            return at_start(node.right)
        if node.op in ("and", "or", "implies"):
            return A.TBinary(node.op, at_start(node.left), at_start(node.right), node.span)
        return node                                              # U
    return node


def to_library(node: A.TFormula, encode: dict[str, str], *, past: bool = False):
    """Our AST as ltlf2dfa formula objects. `past` picks the class family for Boolean nodes
    and atoms: PPLTL under a past operator, LTLf elsewhere."""
    from ltlf2dfa import ltlf as F
    from ltlf2dfa import ppltl as P

    fam = P if past else F
    prefix = "PPLTL" if past else "LTLf"

    def cls(name: str):
        return getattr(fam, prefix + name)

    if isinstance(node, A.TTrue):
        return cls("True")()
    if isinstance(node, A.TFalse):
        return cls("False")()
    if isinstance(node, A.TEnd):
        return cls("Atomic")(encode[END])
    if isinstance(node, A.TProp):
        return cls("Atomic")(encode[node.name])
    if isinstance(node, A.TUnary):
        if node.op == "not":
            return cls("Not")(to_library(node.operand, encode, past=past))
        future = {"X": F.LTLfNext, "F": F.LTLfEventually, "G": F.LTLfAlways}
        if node.op in future:
            return future[node.op](to_library(node.operand, encode, past=False))
        backward = {"Y": P.PPLTLBefore, "O": P.PPLTLOnce}
        if node.op in backward:
            return backward[node.op](to_library(node.operand, encode, past=True))
        raise TranslationError(f"unhandled unary operator {node.op!r}")
    if isinstance(node, A.TBinary):
        if node.op in ("and", "or", "implies"):
            name = {"and": "And", "or": "Or", "implies": "Implies"}[node.op]
            return cls(name)([to_library(node.left, encode, past=past),
                              to_library(node.right, encode, past=past)])
        if node.op == "U":
            return F.LTLfUntil([to_library(node.left, encode, past=False),
                                to_library(node.right, encode, past=False)])
        if node.op == "S":
            return P.PPLTLSince([to_library(node.left, encode, past=True),
                                 to_library(node.right, encode, past=True)])
        raise TranslationError(f"unhandled binary operator {node.op!r}")
    raise TranslationError(f"unhandled formula {node!r}")


def _conjoin(parts: list):
    from ltlf2dfa import ltlf as F

    return parts[0] if len(parts) == 1 else F.LTLfAnd(parts)


def feasible(letters: Iterable[Letter], alphabet: frozenset[str], encode: dict[str, str]):
    """Γ_Σ = `G(⋁ cube(σ))` over `letters ∪ {{End}}`; a cube fixes every proposition."""
    from ltlf2dfa import ltlf as F

    names = sorted(alphabet)
    cubes = []
    for letter in sorted({frozenset(s) for s in letters} | {frozenset({END})},
                         key=lambda s: sorted(s)):
        literals = [F.LTLfAtomic(encode[p]) if p in letter else F.LTLfNot(F.LTLfAtomic(encode[p]))
                    for p in names]
        cubes.append(_conjoin(literals))
    return F.LTLfAlways(cubes[0] if len(cubes) == 1 else F.LTLfOr(cubes))


_FREE = re.compile(r"DFA for formula with free variables:[ \t]*([^\n]*)")
_ACCEPTING = re.compile(r"Accepting states:[ \t]*([^\n]*)")
_LINE = re.compile(r"State (\d+): ([01X]*) -> state (\d+)")


def parse_mona_listing(output: str, propositions: frozenset[str],
                       decode: dict[str, str]) -> SymbolicDFA:
    """Import MONA's `-w` listing: one `State i: <bits> -> state j` line per BDD path, bits
    in the order of the free-variable line, `X` meaning either value.

    The conventions are ltlf2dfa's `parse_mona`: MONA's state 0 only reads the extra first
    position of the `$` encoding, so it is dropped and state 1 is initial; an unsatisfiable
    formula is one rejecting state. Unlike `parse_mona`, guards are not simplified — that
    step (sympy) is exponential in the number of propositions, and a guard here is just the
    disjunction of its paths.
    """
    if "Formula is unsatisfiable" in output:
        return SymbolicDFA(propositions=propositions, states=frozenset({1}), initial=1,
                           accepting=frozenset(), transitions=(SymbolicTransition(1, TRUE, 1),))
    free = _FREE.search(output)
    variables = free.group(1).split() if free else []
    try:
        names = [decode[v.lower()] for v in variables]
    except KeyError as missing:
        raise TranslationError(f"MONA returned an unknown variable {missing}") from None
    accepting_line = _ACCEPTING.search(output)
    if accepting_line is None:
        raise TranslationError("MONA's output has no automaton listing")
    accepting = {int(s) for s in accepting_line.group(1).split()}

    paths: dict[tuple[int, int], list] = {}
    states: set[int] = {1}
    for source, bits, target in _LINE.findall(output):
        source, target = int(source), int(target)
        if source == 0:
            continue
        if len(bits) != len(names):
            raise TranslationError(f"MONA path {bits!r} does not match {len(names)} variables")
        literals = [GProp(name) if bit == "1" else g_not(GProp(name))
                    for name, bit in zip(names, bits, strict=True) if bit != "X"]
        paths.setdefault((source, target), []).append(g_and(*literals))
        states.update((source, target))
    transitions = tuple(SymbolicTransition(source, g_or(*cubes), target)
                        for (source, target), cubes in sorted(paths.items()))
    return SymbolicDFA(propositions=propositions, states=frozenset(states), initial=1,
                       accepting=frozenset(accepting & states), transitions=transitions)


def mona_program(formula: A.TFormula, coding: AlphabetCoding, alphabet: frozenset[str],
                 letters: Iterable[Letter] | None) -> str:
    root = to_library(at_start(formula), coding.encode)
    if letters is not None:
        root = _conjoin([root, feasible(letters, alphabet, coding.encode)])
    variables = sorted(symbol.upper() for _, symbol in coding.forward)
    declared = f"var2 {', '.join(variables)};\n" if variables else ""
    return f"{_HEADER}\n{declared}{root.to_mona(v='0')};\n"


class MonaBackend:
    """Every fragment through ltlf2dfa's translation; MONA builds the minimal DFA."""

    name = "ltlf2dfa-mona"
    capability = frozenset(Fragment)

    def available(self) -> bool:
        import shutil

        try:
            import ltlf2dfa  # noqa: F401
        except ImportError:
            return False
        return shutil.which("mona") is not None

    def compile(self, formula: A.TFormula, propositions: frozenset[str], *,
                letters: Iterable[Letter] | None = None) -> SymbolicDFA:
        """`propositions` includes `End`. `letters`, when given, are the feasible ordinary
        letters Σ over `propositions - {End}`; `{End}` is added here."""
        if not self.available():
            raise BackendUnavailable(
                "compiling a policy needs MONA on PATH and the ltlf2dfa package; build MONA "
                "from github.com/cs-au-dk/MONA")
        if letters is not None:
            ordinary = propositions - {END}
            letters = [frozenset(s) for s in letters]
            stray = [s for s in letters if not s <= ordinary]
            if stray:
                raise TranslationError(f"feasible letters outside the alphabet: {stray[:3]}")
        coding = AlphabetCoding.of(propositions)
        program = mona_program(formula, coding, propositions, letters)
        return parse_mona_listing(run_mona(program), propositions, coding.decode)
