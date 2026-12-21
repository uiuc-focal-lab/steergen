"""Project-owned deterministic symbolic automaton.

Guards stay symbolic: the alphabet is 2^AP and enumerating it is exactly what this
representation exists to avoid. No Spot or MONA value reaches this module. It lives in `core`
because the monitor steps it too: an automaton loaded from an artifact (`src.artifact`) is
stepped with no import of the `automata` package, which is the compiler.

`End` is an ordinary proposition here. The runtime word for a slice is the sequence of
event labels followed by one final `{End}` letter, so the empty word is never a legal
trace and `accepts` rejects it outright rather than answering for it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

StateId = int
Letter = frozenset[str]

END = "End"


# --- Boolean guards ---------------------------------------------------------------


@dataclass(frozen=True)
class GTrue:
    def __str__(self) -> str:
        return "true"


@dataclass(frozen=True)
class GFalse:
    def __str__(self) -> str:
        return "false"


@dataclass(frozen=True)
class GProp:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class GNot:
    operand: Guard

    def __str__(self) -> str:
        return f"!{self.operand}"


@dataclass(frozen=True)
class GAnd:
    operands: tuple[Guard, ...]

    def __str__(self) -> str:
        return "(" + " & ".join(str(o) for o in self.operands) + ")"


@dataclass(frozen=True)
class GOr:
    operands: tuple[Guard, ...]

    def __str__(self) -> str:
        return "(" + " | ".join(str(o) for o in self.operands) + ")"


Guard = GTrue | GFalse | GProp | GNot | GAnd | GOr

TRUE = GTrue()
FALSE = GFalse()


def g_and(*guards: Guard) -> Guard:
    parts: list[Guard] = []
    for g in guards:
        if isinstance(g, GFalse):
            return FALSE
        if isinstance(g, GTrue):
            continue
        if isinstance(g, GAnd):
            parts.extend(g.operands)
        else:
            parts.append(g)
    if not parts:
        return TRUE
    return parts[0] if len(parts) == 1 else GAnd(tuple(parts))


def g_or(*guards: Guard) -> Guard:
    parts: list[Guard] = []
    for g in guards:
        if isinstance(g, GTrue):
            return TRUE
        if isinstance(g, GFalse):
            continue
        if isinstance(g, GOr):
            parts.extend(g.operands)
        else:
            parts.append(g)
    if not parts:
        return FALSE
    return parts[0] if len(parts) == 1 else GOr(tuple(parts))


def g_not(guard: Guard) -> Guard:
    if isinstance(guard, GTrue):
        return FALSE
    if isinstance(guard, GFalse):
        return TRUE
    if isinstance(guard, GNot):
        return guard.operand
    return GNot(guard)


def holds(guard: Guard, letter: Letter) -> bool:
    if isinstance(guard, GTrue):
        return True
    if isinstance(guard, GFalse):
        return False
    if isinstance(guard, GProp):
        return guard.name in letter
    if isinstance(guard, GNot):
        return not holds(guard.operand, letter)
    if isinstance(guard, GAnd):
        return all(holds(o, letter) for o in guard.operands)
    if isinstance(guard, GOr):
        return any(holds(o, letter) for o in guard.operands)
    raise AssertionError(f"unhandled guard {guard!r}")


def guard_props(guard: Guard) -> frozenset[str]:
    if isinstance(guard, GProp):
        return frozenset({guard.name})
    if isinstance(guard, GNot):
        return guard_props(guard.operand)
    if isinstance(guard, (GAnd, GOr)):
        out: frozenset[str] = frozenset()
        for o in guard.operands:
            out |= guard_props(o)
        return out
    return frozenset()


def rename_props(guard: Guard, mapping: dict[str, str]) -> Guard:
    if isinstance(guard, GProp):
        return GProp(mapping.get(guard.name, guard.name))
    if isinstance(guard, GNot):
        return GNot(rename_props(guard.operand, mapping))
    if isinstance(guard, GAnd):
        return GAnd(tuple(rename_props(o, mapping) for o in guard.operands))
    if isinstance(guard, GOr):
        return GOr(tuple(rename_props(o, mapping) for o in guard.operands))
    return guard


# --- the automaton -----------------------------------------------------------------


@dataclass(frozen=True)
class SymbolicTransition:
    source: StateId
    guard: Guard
    target: StateId


class EmptyTraceError(ValueError):
    """The empty word is not a trace: every run ends with the `End` letter."""


@dataclass(frozen=True)
class SymbolicDFA:
    propositions: frozenset[str]
    states: frozenset[StateId]
    initial: StateId
    accepting: frozenset[StateId]
    transitions: tuple[SymbolicTransition, ...]
    labels: tuple[tuple[StateId, str], ...] = ()
    """Optional human-readable state annotations, for rendering and explanation."""
    alphabet: tuple[frozenset[str], ...] | None = None
    """The feasible letters Σ, `{End}` included (M13), or None for every subset of
    `propositions`. When set, the automaton is complete and deterministic over these letters
    only, and `step` on one of them is a table lookup."""

    def __post_init__(self) -> None:
        if self.alphabet is not None:
            object.__setattr__(self, "alphabet",
                               tuple(sorted({frozenset(s) for s in self.alphabet}, key=sorted)))
        object.__setattr__(self, "_outgoing", None)
        object.__setattr__(self, "_table", None)

    def outgoing(self, state: StateId) -> tuple[SymbolicTransition, ...]:
        if self._outgoing is None:
            by_source: dict[StateId, list[SymbolicTransition]] = {}
            for t in self.transitions:
                by_source.setdefault(t.source, []).append(t)
            object.__setattr__(self, "_outgoing",
                               {q: tuple(ts) for q, ts in by_source.items()})
        return self._outgoing.get(state, ())

    def successor_table(self) -> dict[tuple[StateId, frozenset[str]], StateId]:
        """`(q, σ) -> q'` for every state and every letter of `alphabet`, by evaluating the
        guards once. Empty when there is no alphabet."""
        if self._table is None:
            table: dict[tuple[StateId, frozenset[str]], StateId] = {}
            for q in self.states:
                for letter in self.alphabet or ():
                    target = self._by_guards(q, letter)
                    if target is not None:
                        table[(q, letter)] = target
            object.__setattr__(self, "_table", table)
        return self._table

    def seed_successor_table(self, table: dict[tuple[StateId, frozenset[str]], StateId]
                             ) -> None:
        """Install `successor_table()` when the builder already knows it (a product built
        by lookup). It must be exactly what evaluating the guards gives: one entry for every
        state and every letter of `alphabet` that some guard takes."""
        if self.alphabet is None:
            raise ValueError("only an automaton with an alphabet has a successor table")
        if self._table is not None:
            raise ValueError("the successor table is already built")
        object.__setattr__(self, "_table", dict(table))

    def read_propositions(self) -> frozenset[str]:
        """The propositions some guard actually reads: what a letter must be exact over."""
        out: frozenset[str] = frozenset()
        for transition in self.transitions:
            out |= guard_props(transition.guard)
        return out

    def step(self, state: StateId, letter: Iterable[str]) -> StateId | None:
        """The unique successor, or None if no guard matches (an incomplete automaton).

        With an alphabet, a letter is projected onto `propositions` first (a label the
        formula never reads cannot change the step) and looked up; a letter outside the
        alphabet — which no event produces — falls back to the guards."""
        frozen = frozenset(letter)
        if self.alphabet is not None:
            projected = frozen & self.propositions
            target = self.successor_table().get((state, projected))
            if target is not None:
                return target
            return self._by_guards(state, projected)
        return self._by_guards(state, frozen)

    def _by_guards(self, state: StateId, letter: frozenset[str]) -> StateId | None:
        for transition in self.outgoing(state):
            if holds(transition.guard, letter):
                return transition.target
        return None

    def restrict_to(self, letters: Iterable[Iterable[str]]) -> SymbolicDFA:
        """The same automaton over the feasible letters only: `alphabet` set, and every
        state no word over `letters` reaches from the initial state removed, with the
        transitions into it. On `letters*` it accepts exactly what `self` accepts."""
        alphabet = tuple({frozenset(s) for s in letters})
        seen, frontier = {self.initial}, [self.initial]
        while frontier:
            q = frontier.pop()
            for letter in alphabet:
                target = self._by_guards(q, letter)
                if target is not None and target not in seen:
                    seen.add(target)
                    frontier.append(target)
        return SymbolicDFA(
            propositions=self.propositions,
            states=frozenset(seen),
            initial=self.initial,
            accepting=self.accepting & seen,
            transitions=tuple(t for t in self.transitions
                              if t.source in seen and t.target in seen),
            labels=tuple((q, text) for q, text in self.labels if q in seen),
            alphabet=alphabet,
        )

    def run(self, word: Sequence[Iterable[str]]) -> StateId | None:
        state = self.initial
        for letter in word:
            state = self.step(state, letter)
            if state is None:
                return None
        return state

    def accepts(self, word: Sequence[Iterable[str]]) -> bool:
        if len(word) == 0:
            raise EmptyTraceError(
                "the empty word is not a trace: a run always ends with the End letter"
            )
        state = self.run(word)
        return state is not None and state in self.accepting

    def terminal_states(self) -> frozenset[StateId]:
        """States from which the single letter `{End}` is accepted.

        This is the spec's `Terminal(q)`, under the convention that `End` is an ordinary
        proposition and the trace's last letter is `{End}`.
        """
        end = frozenset({END})
        return frozenset(q for q in self.states
                         if (nxt := self.step(q, end)) is not None and nxt in self.accepting)

    def label_of(self, state: StateId) -> str:
        return dict(self.labels).get(state, str(state))
