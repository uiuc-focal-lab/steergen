"""M9c.5 — up to N ways to reach action `A` within `d` events.

A symbolic depth-first search (`Stepper.search`) whose pruning table says what must still
hold after each move:

    a move that is `A`         plain `CoReach` at its target: the path ends here
    any other move, r left     `WithinK(@A, r)` at its target: `A` still fits in the budget

so every prefix the search keeps extends to at least one answer. Paths are deduplicated by
action sequence (the part the model can act on) and stop at `A`: the table already
guarantees a completion after it, and showing more would read as further required steps.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..onlineProcessor.slice_state import SliceState
from .search import Budget, Found


@dataclass(frozen=True)
class PathStep:
    event: object                  # RawEvent
    labels: frozenset[str]         # visible labels (hidden `@` ones removed)
    edge: tuple[int, int]


@dataclass(frozen=True)
class Path:
    steps: tuple[PathStep, ...]

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(s.event.action for s in self.steps)


def visible(labels) -> frozenset[str]:
    from ..offlineProcessor.letters import is_hidden
    return frozenset(label for label in labels if not is_hidden(label))


def as_path(found: Found) -> Path:
    return Path(tuple(PathStep(e, visible(labels), edge) for e, labels, edge
                      in zip(found.events, found.labels, found.edges, strict=True)))


def paths_to(explainer, state: SliceState, action: str, depth: int, budget: Budget,
             limit: int, *, prefer=None, target=None, strict: bool = False,
             exact=None) -> tuple[Path, ...]:
    """Distinct action sequences of at most `depth` events that end with `action`. With
    `target` and `strict`, every path ends in exactly that event (the one being explained);
    `prefer` keeps the registers to its values (`Stepper.search`). `exact` (an
    `exact.ExactOnward` for `depth`) replaces `WithinK` as the onward condition, so a strict
    search keeps only prefixes that still end in exactly `target`."""
    if depth < 1 or limit < 1:
        return ()

    def onward(move, remaining):
        if exact is not None:
            return exact.onward(move, remaining)
        if move.action == action:
            return explainer.table
        if remaining < 1:
            return None
        return explainer.objective_table(action, remaining)

    out: list[Path] = []
    seen: set[tuple[str, ...]] = set()
    for found in explainer.stepper.search(state, depth, onward,
                                          lambda move: move.action == action, budget,
                                          prefer=prefer, target=target, strict=strict):
        if found.actions in seen:
            continue
        seen.add(found.actions)
        out.append(as_path(found))
        if len(out) >= limit:
            break
    return tuple(out)


def paths_to_end(explainer, state: SliceState, depth: int, budget: Budget,
                 limit: int) -> tuple[Path, ...]:
    """Distinct action sequences of exactly the events needed to reach a state where the
    sequence may end, at most `depth` of them. Every prefix is kept only where the plain
    table still holds (so it extends to a legal ending), and a path stops at the first move
    into a terminal state: `End` is accepted right after it."""
    if depth < 1 or limit < 1:
        return ()
    terminal = explainer.dfa.terminal_states()
    out: list[Path] = []
    seen: set[tuple[str, ...]] = set()
    for found in explainer.stepper.search(state, depth, lambda move, remaining: explainer.table,
                                          lambda move: move.target in terminal, budget):
        if found.actions in seen:
            continue
        seen.add(found.actions)
        out.append(as_path(found))
        if len(out) >= limit:
            break
    return tuple(out)
