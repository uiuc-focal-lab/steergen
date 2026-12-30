"""M9c.3 — what could have been done instead, from the configuration the slice is in.

One query per move `(action, letter)`: the move's formula and `CoReach[q', B']`, instantiated
with the stored values. A model is an event that produces exactly that letter and after which
a compliant completion exists. A letter is decided by the values, so one query per letter of
an action covers "the same action, with any values".

Ranking, closest to what the model tried first:

    1. the candidate's action with the candidate's letter (only its values change)
    2. the candidate's action with another letter
    3. any other action
    4. ending the sequence, if it may end here

Rank 1 is skipped when the candidate's action has nothing it could vary — no locals, no
register it would bind for the first time and no list it would extend — because the same
event would come back.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.events import RawEvent
from ..core.ports import EXTEND
from ..offlineProcessor.table import CoReachTable
from ..onlineProcessor.slice_state import SliceState
from .search import Budget, Found, Stepper

SAME_LETTER, OTHER_LETTER, OTHER_ACTION, END_HERE = 1, 2, 3, 4


@dataclass(frozen=True)
class Alternative:
    rank: int
    event: RawEvent | None                 # None for ending the sequence
    labels: frozenset[str] = frozenset()   # every declared label, hidden ones included
    edge: tuple[int, int] | None = None

    @property
    def action(self) -> str:
        return "End" if self.event is None else self.event.action


def has_freedom(stepper: Stepper, action: str, state: SliceState) -> bool:
    """Can an `action` event from `state` differ from another at all?"""
    schema = stepper.policy.event_table[action]
    fresh = stepper.relation.binds(schema) - state.bound
    extends = any(p.mode == EXTEND for p in schema.signature.ports)
    return bool(schema.locals) or bool(fresh) or extends


def alternatives(stepper: Stepper, table: CoReachTable, state: SliceState,
                 candidate: RawEvent | None, candidate_letter: frozenset[str] | None,
                 budget: Budget, *, table_for=None) -> tuple[Alternative, ...]:
    """Every move from `state` that can be completed, one event each, best rank first. A
    register the slice does not hold yet is shown, where it can be, with the value the
    candidate offered for it (its patient, its item), not a value the solver made up; with
    `Stepper.keep_most`, so is a value of the event's own (its quantity): an alternative then
    differs from the candidate only where it has to.

    `table_for(move)`, when given, names the table that must hold after each move instead
    of `table` (None leaves the move out): the strict game guard's view (F6), where a call
    with a response must keep a win whatever answers it, and a result is not a move."""
    action = None if candidate is None else candidate.action
    letter = None if candidate_letter is None else stepper.letters.project(candidate_letter)
    skip_same = action is not None and not has_freedom(stepper, action, state)

    def rank_of(found: Found) -> int:
        move = found.moves[0]
        if move.action != action:
            return OTHER_ACTION
        return SAME_LETTER if move.letter == letter else OTHER_LETTER

    def onward(move, remaining):
        if skip_same and move.action == action and move.letter == letter:
            return None                      # the same event would come back: no query
        return table if table_for is None else table_for(move)

    out: list[Alternative] = []
    prefer = None if candidate is None else candidate.payload
    for found in stepper.search(state, 1, onward, lambda move: True, budget, prefer=prefer,
                                target=candidate if stepper.keep_most else None):
        rank = rank_of(found)
        out.append(Alternative(rank, found.events[0], found.labels[0], found.edges[0]))
    if state.q in stepper.dfa.terminal_states():
        out.append(Alternative(END_HERE, None))
    return tuple(sorted(out, key=lambda a: (a.rank, a.action, sorted(a.labels))))
