"""MONA-backed adapter, via `ltlf2dfa`.

Used for the pure-past fragment, which Spot does not cover, and as a differential oracle on
the future fragment. `ltlf2dfa` returns MONA's DOT text rather than an object, so this
module parses it; the parse is validated against the direct semantics like every other
import, which is what keeps a DOT-shaped surprise from becoming a silent semantic change.

A past automaton accepts a word exactly when the formula holds at its **last** position.
That is the property the product construction relies on.
"""

from __future__ import annotations

import re

from ..parser import ast as A
from ..parser.fragment import Fragment
from .backend import AlphabetCoding, BackendUnavailable, TranslationError
from .symbolic_dfa import (
    FALSE,
    TRUE,
    GProp,
    Guard,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_not,
    g_or,
)

_PAST_UNARY = {"not": "!", "Y": "Y", "O": "O"}
_PAST_BINARY = {"and": "&", "or": "|", "implies": "->", "S": "S"}
_FUTURE_UNARY = {"not": "!", "X": "X", "F": "F", "G": "G"}
_FUTURE_BINARY = {"and": "&", "or": "|", "implies": "->", "U": "U"}

_EDGE = re.compile(r'^\s*(\d+)\s*->\s*(\d+)\s*\[label="([^"]*)"\]\s*;?\s*$')
_INIT = re.compile(r'^\s*init\s*->\s*(\d+)\s*;?\s*$')
_ACCEPTING = re.compile(r'node\s*\[shape\s*=\s*doublecircle\]\s*;([^\n]*)')


def serialize(formula: A.TFormula, encode: dict[str, str], *, past: bool) -> str:
    unary = _PAST_UNARY if past else _FUTURE_UNARY
    binary = _PAST_BINARY if past else _FUTURE_BINARY
    if isinstance(formula, A.TTrue):
        return "true"
    if isinstance(formula, A.TFalse):
        return "false"
    if isinstance(formula, A.TEnd):
        return encode["End"]
    if isinstance(formula, A.TProp):
        return encode[formula.name]
    if isinstance(formula, A.TUnary):
        if formula.op not in unary:
            raise TranslationError(f"{formula.op!r} is outside this backend's fragment")
        return f"({unary[formula.op]}({serialize(formula.operand, encode, past=past)}))"
    if isinstance(formula, A.TBinary):
        if formula.op not in binary:
            raise TranslationError(f"{formula.op!r} is outside this backend's fragment")
        left = serialize(formula.left, encode, past=past)
        right = serialize(formula.right, encode, past=past)
        return f"({left} {binary[formula.op]} {right})"
    raise AssertionError(f"unhandled formula {formula!r}")


# --- MONA guard syntax: ~ binds tighter than &, which binds tighter than | ------------


class _GuardParser:
    def __init__(self, text: str, decode: dict[str, str]) -> None:
        self.tokens = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[~&|()]", text)
        self.i = 0
        self.decode = decode

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def parse(self) -> Guard:
        guard = self.disjunction()
        if self.i != len(self.tokens):
            raise TranslationError(f"trailing tokens in MONA guard: {self.tokens[self.i:]}")
        return guard

    def disjunction(self) -> Guard:
        parts = [self.conjunction()]
        while self.peek() == "|":
            self.i += 1
            parts.append(self.conjunction())
        return g_or(*parts)

    def conjunction(self) -> Guard:
        parts = [self.atom()]
        while self.peek() == "&":
            self.i += 1
            parts.append(self.atom())
        return g_and(*parts)

    def atom(self) -> Guard:
        token = self.peek()
        if token is None:
            raise TranslationError("MONA guard ended early")
        self.i += 1
        if token == "~":
            return g_not(self.atom())
        if token == "(":
            inner = self.disjunction()
            if self.peek() != ")":
                raise TranslationError("unclosed '(' in MONA guard")
            self.i += 1
            return inner
        if token == "true":
            return TRUE
        if token == "false":
            return FALSE
        if token not in self.decode:
            raise TranslationError(f"MONA returned an unknown atom {token!r}")
        return GProp(self.decode[token])


def parse_mona_dot(dot: str, propositions: frozenset[str],
                   decode: dict[str, str]) -> SymbolicDFA:
    """Import MONA's DOT.

    Accepting states are the ones listed after `node [shape = doublecircle]`. MONA also
    emits a `node [shape = circle]` line naming the initial state, which may repeat an
    accepting state; it is deliberately ignored, since treating it as a shape override
    would silently unmark an accepting initial state.
    """
    accepting: set[int] = set()
    match = _ACCEPTING.search(dot)
    if match:
        accepting = {int(s) for s in re.findall(r"\d+", match.group(1))}

    initial: int | None = None
    transitions: list[SymbolicTransition] = []
    states: set[int] = set()
    for line in dot.splitlines():
        if (init_match := _INIT.match(line)) is not None:
            initial = int(init_match.group(1))
            continue
        if (edge := _EDGE.match(line)) is not None:
            source, target, label = int(edge.group(1)), int(edge.group(2)), edge.group(3)
            states.update((source, target))
            transitions.append(
                SymbolicTransition(source, _GuardParser(label, decode).parse(), target))
    if initial is None:
        raise TranslationError("MONA DOT has no initial state")
    states.add(initial)
    return SymbolicDFA(
        propositions=propositions,
        states=frozenset(states),
        initial=initial,
        accepting=frozenset(accepting & states),
        transitions=tuple(transitions),
    )


class Ltlf2DfaBackend:
    """`past=True` compiles PPLTL; `past=False` compiles LTLf, used only as an oracle."""

    name = "ltlf2dfa"

    def __init__(self, *, past: bool = True) -> None:
        self.past = past
        self.capability = frozenset(
            {Fragment.PAST_IN_FUTURE} if past else {Fragment.FUTURE_ONLY})

    def available(self) -> bool:
        import shutil

        try:
            import ltlf2dfa  # noqa: F401
        except ImportError:
            return False
        return shutil.which("mona") is not None

    def compile(self, formula: A.TFormula, propositions: frozenset[str]) -> SymbolicDFA:
        if not self.available():
            raise BackendUnavailable(
                "ltlf2dfa needs MONA on PATH; MONA is packaged for neither Homebrew nor "
                "conda-forge and must be built from github.com/cs-au-dk/MONA"
            )
        if self.past:
            from ltlf2dfa.parser.ppltl import PPLTLParser as Parser
        else:
            from ltlf2dfa.parser.ltlf import LTLfParser as Parser

        coding = AlphabetCoding.of(propositions)
        source = serialize(formula, coding.encode, past=self.past)
        dot = Parser()(source).to_dfa()
        return parse_mona_dot(dot, propositions, coding.decode)
