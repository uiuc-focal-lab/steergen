"""M9c.6 (structural half) — what a state still owes, ignoring the data.

The graph here has one edge per `(q, action, letter)` that the letters map says is possible
under *some* values: `q --(A, s)--> delta(q, s)`. Masks and stored values are ignored, so it
has every path a real run has, and more. That makes each fact below a sound over-approximation
in the direction it is stated:

    required(q)   every path from q to a legal ending uses it     -> it really must happen
    forbidden(q)  no path from q to a legal ending uses it        -> it really cannot happen
    min_dist(q)   the fewest events before the sequence may end   -> a real lower bound

Items are actions and labels (of `AP_Phi`). Data-aware necessity (`Avoid(A)` UNSAT) is the
exact version and is not built yet; what is missing from `required` here may still be owed.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

from ..offlineProcessor.letters import ActionLetters


@dataclass(frozen=True)
class Obligations:
    state: int
    #: Can the sequence end at all from here, structurally? If not, nothing else holds.
    can_end: bool
    min_dist: int | None
    required_actions: tuple[str, ...] = ()
    required_labels: tuple[str, ...] = ()
    forbidden_actions: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Edge:
    source: int
    action: str
    letter: frozenset[str]
    target: int


class LetterGraph:
    def __init__(self, dfa, letters: ActionLetters) -> None:
        self.dfa = dfa
        self.terminal = dfa.terminal_states()
        self.edges = tuple(_Edge(q, action, letter, letters.edge(dfa, q, letter))
                           for q in sorted(dfa.states)
                           for action, options in sorted(letters.letters.items())
                           for letter in options)
        self.actions = tuple(sorted(letters.letters))
        self.labels = tuple(sorted(letters.relevant))
        self.distance = self._distances()
        self.can_end = frozenset(self.distance)
        self._without: dict[tuple[str, str], frozenset[int]] = {}
        self._cache: dict[int, Obligations] = {}

    def _distances(self) -> dict[int, int]:
        back: dict[int, list[int]] = {}
        for edge in self.edges:
            back.setdefault(edge.target, []).append(edge.source)
        distance = {q: 0 for q in self.terminal}
        queue = deque(self.terminal)
        while queue:
            current = queue.popleft()
            for source in back.get(current, ()):
                if source not in distance:
                    distance[source] = distance[current] + 1
                    queue.append(source)
        return distance

    def _coreach_without(self, kind: str, item: str) -> frozenset[int]:
        """States that reach a legal ending using no edge that carries `item`."""
        key = (kind, item)
        if key not in self._without:
            def carries(edge: _Edge) -> bool:
                return edge.action == item if kind == "action" else item in edge.letter
            back: dict[int, list[int]] = {}
            for edge in self.edges:
                if not carries(edge):
                    back.setdefault(edge.target, []).append(edge.source)
            seen = set(self.terminal)
            queue = deque(self.terminal)
            while queue:
                current = queue.popleft()
                for source in back.get(current, ()):
                    if source not in seen:
                        seen.add(source)
                        queue.append(source)
            self._without[key] = frozenset(seen)
        return self._without[key]

    def _usable_actions(self, q: int) -> frozenset[str]:
        """Actions on some edge that lies on a path from `q` to a legal ending."""
        seen, queue = {q}, deque([q])
        while queue:
            current = queue.popleft()
            for edge in self.edges:
                if edge.source == current and edge.target in self.can_end \
                        and edge.target not in seen:
                    seen.add(edge.target)
                    queue.append(edge.target)
        return frozenset(edge.action for edge in self.edges
                         if edge.source in seen and edge.target in self.can_end)

    def at(self, q: int) -> Obligations:
        if q not in self._cache:
            if q not in self.can_end:
                self._cache[q] = Obligations(q, False, None)
            else:
                usable = self._usable_actions(q)
                self._cache[q] = Obligations(
                    q, True, self.distance[q],
                    required_actions=tuple(
                        a for a in self.actions
                        if q not in self._coreach_without("action", a)),
                    required_labels=tuple(
                        label for label in self.labels
                        if q not in self._coreach_without("label", label)),
                    forbidden_actions=tuple(a for a in self.actions if a not in usable))
        return self._cache[q]

    def table(self) -> dict[int, Obligations]:
        """`at(q)` for every state: what an artifact stores."""
        return {q: self.at(q) for q in sorted(self.dfa.states)}


class StoredObligations:
    """`LetterGraph.at`, read back from an artifact instead of recomputed."""

    def __init__(self, by_state: Mapping[int, Obligations]) -> None:
        self.by_state = dict(by_state)

    def at(self, q: int) -> Obligations:
        return self.by_state[q]

    def table(self) -> dict[int, Obligations]:
        return dict(self.by_state)
