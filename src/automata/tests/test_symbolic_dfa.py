"""M4: the guard algebra and the automaton's own behaviour."""

import pytest
from src.automata.symbolic_dfa import (
    END,
    FALSE,
    TRUE,
    EmptyTraceError,
    GProp,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_not,
    g_or,
    guard_props,
    holds,
    rename_props,
)

A, B = GProp("A"), GProp("B")


@pytest.mark.parametrize("guard,letter,expected", [
    (TRUE, set(), True),
    (FALSE, {"A"}, False),
    (A, {"A"}, True),
    (A, {"B"}, False),
    (g_not(A), {"B"}, True),
    (g_and(A, B), {"A", "B"}, True),
    (g_and(A, B), {"A"}, False),
    (g_or(A, B), {"B"}, True),
    (g_and(A, g_not(B)), {"A", "B"}, False),
])
def test_guard_evaluation(guard, letter, expected):
    assert holds(guard, frozenset(letter)) is expected


def test_smart_constructors_fold_constants():
    assert g_and(TRUE, A) is A
    assert g_and(FALSE, A) is FALSE
    assert g_or(TRUE, A) is TRUE
    assert g_or(FALSE, A) is A
    assert g_not(g_not(A)) is A
    assert g_and() is TRUE and g_or() is FALSE


def test_conjunction_flattens():
    assert g_and(g_and(A, B), TRUE).operands == (A, B)


def test_guard_props_and_renaming():
    guard = g_and(A, g_not(B))
    assert guard_props(guard) == {"A", "B"}
    renamed = rename_props(guard, {"A": "C"})
    assert guard_props(renamed) == {"C", "B"}


def _two_state_dfa() -> SymbolicDFA:
    """Accepts exactly the words whose last letter contains A."""
    return SymbolicDFA(
        propositions=frozenset({"A", END}),
        states=frozenset({0, 1}),
        initial=0,
        accepting=frozenset({1}),
        transitions=(
            SymbolicTransition(0, A, 1),
            SymbolicTransition(0, g_not(A), 0),
            SymbolicTransition(1, A, 1),
            SymbolicTransition(1, g_not(A), 0),
        ),
    )


def test_run_and_accept():
    dfa = _two_state_dfa()
    assert dfa.accepts([{"A"}]) is True
    assert dfa.accepts([{"A"}, set()]) is False
    assert dfa.run([set(), {"A"}]) == 1


def test_the_empty_word_is_not_a_trace():
    """Every run ends with the End letter, so answering for the empty word would mislead."""
    with pytest.raises(EmptyTraceError):
        _two_state_dfa().accepts([])


def test_step_returns_none_when_no_guard_matches():
    incomplete = SymbolicDFA(
        propositions=frozenset({"A"}), states=frozenset({0}), initial=0,
        accepting=frozenset(), transitions=(SymbolicTransition(0, A, 0),))
    assert incomplete.step(0, set()) is None
    assert incomplete.run([set()]) is None


def test_terminal_states_use_the_end_letter():
    """Terminal(q) is delta(q, {End}) being accepting, the convention steergen fixes."""
    dfa = SymbolicDFA(
        propositions=frozenset({"A", END}),
        states=frozenset({0, 1, 2}),
        initial=0,
        accepting=frozenset({1}),
        transitions=(
            SymbolicTransition(0, GProp(END), 1),
            SymbolicTransition(0, g_not(GProp(END)), 2),
            SymbolicTransition(1, TRUE, 1),
            SymbolicTransition(2, TRUE, 2),
        ),
    )
    assert dfa.terminal_states() == {0, 1}
