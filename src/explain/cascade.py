"""M9c.4 — where can the rejected action still go?

From the committed configuration, for the candidate's action `A`:

    1. can `A` be done now, with other values?     the one-step alternatives   -> NOW
    2. can `A` happen at all?                      Eventually(@A)              -> IMPOSSIBLE
    3. how soon?  smallest d <= k_max              WithinK(@A, d)              -> WITHIN(d)
                  none                                                         -> LATER_THAN

`IMPOSSIBLE` carries what *can* be done now instead; `WITHIN` carries up to N paths of
exactly `d` events (d is the minimum, so none is shorter); `LATER_THAN` carries the next
events after which `A` stays possible. A solver that gives up yields `UNKNOWN`, never a guess:
a `WithinK` that is unknown for some smaller k means `d` is not known to be the minimum.

Given the rejected event itself (`target`), the outcome also carries `exact`: the shortest
sequences, of at most `k_max` events, that end in *that* event, values and all — what has to
happen first for the very call the generator made to be accepted. They are searched at each
depth `WithinK(@A, d)` allows (a necessary condition), so none is shorter than shown.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..onlineProcessor.concrete_step import concrete_step
from ..onlineProcessor.slice_state import SliceState
from .counterfactual import Alternative
from .paths import Path, paths_to
from .search import Budget

NOW, IMPOSSIBLE, WITHIN, LATER_THAN, UNKNOWN = (
    "NOW", "IMPOSSIBLE", "WITHIN", "LATER_THAN", "UNKNOWN")


@dataclass(frozen=True)
class Outcome:
    kind: str
    action: str
    #: NOW: the closest `A` event that works now.
    now: Alternative | None = None
    #: WITHIN: the minimum number of events up to and including `A`.
    deadline: int | None = None
    paths: tuple[Path, ...] = ()
    #: LATER_THAN: next events after which `A` is still possible.
    first_steps: tuple[Alternative, ...] = ()
    #: The shortest sequences ending in the rejected event itself (values included), and
    #: their length; empty when none fits in k_max events, or no event was given.
    exact: tuple[Path, ...] = ()
    exact_deadline: int | None = None
    k_max: int = 0


def exact_paths(explainer, state: SliceState, target, budget: Budget):
    """The shortest sequences of at most `k_max` events ending in exactly `target` (F10).

    `WithinK(@A, d)` is necessary (a sequence ending in `target` ends in a call of `A`), so
    it rules a depth out cheaply. The exact condition (`ExactOnward`) then decides it: the
    first depth where it holds is the exact minimum, and the strict search, steered by it,
    keeps only prefixes that still end in `target`."""
    from .exact import ExactOnward
    for d in range(2, explainer.k_max + 1):
        if budget.exhausted():
            return (), None
        if explainer.ask(explainer.objective_table(target.action, d), state, budget) != "SAT":
            continue
        exact = ExactOnward(explainer.stepper, explainer.table, state, target, d)
        status, _ = explainer.stepper.solve([exact.node(0, state.q, state.bound)], state,
                                            budget)
        if status == "UNKNOWN":
            return (), None
        if status != "SAT":
            continue
        paths = paths_to(explainer, state, target.action, d, budget, explainer.max_paths,
                         prefer=target.payload, target=target, strict=True, exact=exact)
        if paths:
            return paths, d
    return (), None


def cascade(explainer, state: SliceState, action: str,
            alternatives: tuple[Alternative, ...], budget: Budget, target=None) -> Outcome:
    exact, exact_d = (exact_paths(explainer, state, target, budget) if target is not None
                      else ((), None))
    outcome = _cascade(explainer, state, action, alternatives, budget,
                       None if target is None else target.payload)
    if not exact:
        return outcome
    return replace(outcome, exact=exact, exact_deadline=exact_d)


def _cascade(explainer, state: SliceState, action: str,
             alternatives: tuple[Alternative, ...], budget: Budget, prefer=None) -> Outcome:
    same = [a for a in alternatives if a.action == action]
    if same:
        return Outcome(NOW, action, now=same[0])

    possible = explainer.ask(explainer.objective_table(action), state, budget)
    if possible == "UNSAT":
        return Outcome(IMPOSSIBLE, action)
    if possible != "SAT":
        return Outcome(UNKNOWN, action)

    k_max = explainer.k_max
    for k in range(1, k_max + 1):
        answer = explainer.ask(explainer.objective_table(action, k), state, budget)
        if answer == "UNKNOWN":
            return Outcome(UNKNOWN, action, k_max=k_max)
        if answer == "SAT":
            paths = paths_to(explainer, state, action, k, budget, explainer.max_paths,
                             prefer=prefer)
            return Outcome(WITHIN, action, deadline=k, paths=paths, k_max=k_max)

    eventually = explainer.objective_table(action)
    steps = []
    for alternative in alternatives:
        if alternative.event is None:
            continue
        result = concrete_step(state, alternative.event, explainer.stepper.full)
        if result.accepted and explainer.ask(eventually, result.state, budget) == "SAT":
            steps.append(alternative)
    return Outcome(LATER_THAN, action, first_steps=tuple(steps), k_max=k_max)
