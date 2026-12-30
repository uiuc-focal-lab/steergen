"""Pure automaton facts, computed once at compile time and cached in the artifact.

Nothing here looks at data, so every answer is a *structural over-approximation* of the real
question. That is exactly what makes it useful online: a structural "no" is a real no and
costs no solver call, while a structural "yes" still has to be confirmed by `CoReach`.
"""

from __future__ import annotations

from collections import defaultdict

from .symbolic_dfa import StateId, SymbolicDFA


def predecessors(dfa: SymbolicDFA) -> dict[StateId, set[StateId]]:
    back: dict[StateId, set[StateId]] = defaultdict(set)
    for state in dfa.states:
        for transition in dfa.outgoing(state):
            back[transition.target].add(state)
    return back


def can_reach_terminal(dfa: SymbolicDFA) -> frozenset[StateId]:
    """States from which some ordinary-event path ends somewhere that may legally terminate.

    Backward reachability from `terminal_states()` over the transition relation, ignoring
    guards. A state outside this set is a dead end **whatever the data**: no continuation of
    any kind can reach a legal ending, so an event landing there is rejectable for free.
    """
    back = predecessors(dfa)
    frontier = list(dfa.terminal_states())
    seen = set(frontier)
    while frontier:
        state = frontier.pop()
        for source in back[state]:
            if source not in seen:
                seen.add(source)
                frontier.append(source)
    return frozenset(seen)


def dead_states(dfa: SymbolicDFA) -> frozenset[StateId]:
    """The complement: states no completion can escape. Non-empty is usually a policy bug."""
    return frozenset(dfa.states) - can_reach_terminal(dfa)
