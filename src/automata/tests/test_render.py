"""M4: printing automata. A debugging and explanation aid, never monitoring semantics."""

import pytest
from src.automata.render import (
    format_automaton,
    format_guard,
    reachable_states,
    state_flags,
    to_dot,
)
from src.automata.symbolic_dfa import (
    END,
    TRUE,
    GProp,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_not,
    g_or,
)

A, B, C = GProp("A"), GProp("B"), GProp("C")


@pytest.mark.parametrize("guard,expected", [
    (TRUE, "true"),
    (A, "A"),
    (g_not(A), "!A"),
    (g_not(g_or(A, B)), "!(A | B)"),
    (g_and(A, g_not(B)), "!B & A"),
    (g_or(A, B), "A | B"),
    (g_and(A, g_or(B, C)), "A & (B | C)"),
])
def test_guard_rendering(guard, expected):
    assert format_guard(guard) == expected


def test_guard_rendering_is_order_stable():
    """Operand order comes from the backend, so it is sorted to keep output diffable."""
    assert format_guard(g_and(B, A)) == format_guard(g_and(A, B))


def _dfa() -> SymbolicDFA:
    return SymbolicDFA(
        propositions=frozenset({"A", END}),
        states=frozenset({0, 1, 2, 3}),
        initial=0,
        accepting=frozenset({1}),
        transitions=(
            SymbolicTransition(0, GProp(END), 1),
            SymbolicTransition(0, g_not(GProp(END)), 2),
            SymbolicTransition(1, TRUE, 1),
            SymbolicTransition(2, TRUE, 2),
            SymbolicTransition(3, TRUE, 3),
        ),
    )


def test_reachable_states_excludes_the_orphan():
    assert reachable_states(_dfa()) == {0, 1, 2}


def test_state_flags():
    dfa = _dfa()
    terminal, reachable = dfa.terminal_states(), reachable_states(dfa)
    flags = lambda s: state_flags(dfa, s, terminal=terminal, reachable=reachable)  # noqa: E731
    assert "initial" in flags(0) and "terminal" in flags(0)
    assert "accepting" in flags(1) and "sink" in flags(1)
    assert flags(2) == ("sink",)
    assert "unreachable" in flags(3)


def test_format_automaton_reports_the_header_facts():
    text = format_automaton(_dfa(), title="demo", fragment="FUTURE_ONLY")
    assert "demo" in text
    assert "fragment    FUTURE_ONLY" in text
    assert "initial 0" in text and "accepting {1}" in text and "terminal {0, 1}" in text
    assert "transitions 5" in text


def test_format_automaton_lists_every_transition():
    text = format_automaton(_dfa())
    assert text.count("->") == 5


def test_format_automaton_marks_an_unreachable_state():
    assert "unreachable" in format_automaton(_dfa())


def test_format_automaton_reports_a_state_with_no_transitions():
    stranded = SymbolicDFA(
        propositions=frozenset({"A"}), states=frozenset({0, 1}), initial=0,
        accepting=frozenset(), transitions=(SymbolicTransition(0, TRUE, 1),))
    assert "(no outgoing transitions)" in format_automaton(stranded)


def test_to_dot_is_well_formed():
    dot = to_dot(_dfa(), title="demo")
    assert dot.startswith("digraph automaton {") and dot.rstrip().endswith("}")
    assert "doublecircle" in dot          # the accepting state
    assert dot.count("->") == 6           # five transitions plus the initial arrow


def test_to_dot_highlights_requested_states():
    assert "fillcolor" in to_dot(_dfa(), highlight=[1])
    assert "fillcolor" not in to_dot(_dfa())
