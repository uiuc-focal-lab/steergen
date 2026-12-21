"""Re-export of `core.dfa`, where the automaton representation lives.

It moved to `core` so that the monitor can step an automaton loaded from an artifact without
importing the `automata` package, which is the compiler (Spot, MONA, validation).
"""

from ..core.dfa import *  # noqa: F403
from ..core.dfa import (  # noqa: F401  (names `*` would skip)
    END,
    EmptyTraceError,
    GAnd,
    GFalse,
    GNot,
    GOr,
    GProp,
    GTrue,
    Guard,
    Letter,
    StateId,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_not,
    g_or,
    guard_props,
    holds,
    rename_props,
)
