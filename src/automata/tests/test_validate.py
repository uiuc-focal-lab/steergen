"""M4: validation must fail on deliberately malformed automata, or it proves nothing."""

import pytest
from src.automata.symbolic_dfa import (
    TRUE,
    GProp,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_not,
)
from src.automata.validate import (
    ValidationError,
    check_complete,
    check_deterministic,
    satisfiable,
    valid,
    validate,
)
from src.parser.parse import parse_formula

A, B = GProp("A"), GProp("B")


def test_guard_satisfiability_and_validity():
    assert satisfiable(A) and not satisfiable(g_and(A, g_not(A)))
    assert valid(TRUE) and not valid(A)


def test_overlapping_guards_are_reported():
    bad = SymbolicDFA(
        propositions=frozenset({"A", "B"}), states=frozenset({0, 1, 2}), initial=0,
        accepting=frozenset({1}),
        transitions=(SymbolicTransition(0, A, 1), SymbolicTransition(0, B, 2)))
    assert check_deterministic(bad)


def test_identical_targets_do_not_count_as_nondeterminism():
    fine = SymbolicDFA(
        propositions=frozenset({"A", "B"}), states=frozenset({0}), initial=0,
        accepting=frozenset(),
        transitions=(SymbolicTransition(0, A, 0), SymbolicTransition(0, B, 0)))
    assert not check_deterministic(fine)


def test_non_exhaustive_guards_are_reported():
    bad = SymbolicDFA(
        propositions=frozenset({"A"}), states=frozenset({0, 1}), initial=0,
        accepting=frozenset({1}), transitions=(SymbolicTransition(0, A, 1),))
    assert check_complete(bad)


def test_a_state_with_no_transitions_is_reported():
    bad = SymbolicDFA(
        propositions=frozenset({"A"}), states=frozenset({0, 1}), initial=0,
        accepting=frozenset({1}), transitions=(SymbolicTransition(0, TRUE, 1),))
    assert any("no outgoing" in problem for problem in check_complete(bad))


def test_validation_catches_an_automaton_that_means_something_else():
    """Deterministic and complete, but for `F A` rather than `G A`."""
    wrong = SymbolicDFA(
        propositions=frozenset({"A", "End"}), states=frozenset({0, 1}), initial=0,
        accepting=frozenset({1}),
        transitions=(
            SymbolicTransition(0, A, 1), SymbolicTransition(0, g_not(A), 0),
            SymbolicTransition(1, TRUE, 1)))
    with pytest.raises(ValidationError, match="disagrees with the direct semantics"):
        validate(wrong, parse_formula("G A[]"), max_length=2)
