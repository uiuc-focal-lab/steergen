"""M4: the direct finite-trace semantics that every backend is validated against."""

import pytest
from src.automata.semantics import letters, satisfies, satisfies_at, traces
from src.parser.parse import parse_formula


def w(*sets) -> list[frozenset[str]]:
    return [frozenset(s) for s in sets]


def holds(source: str, *sets) -> bool:
    return satisfies(parse_formula(source), w(*sets))


# --- strong next ---------------------------------------------------------------------


def test_next_is_strong_at_the_last_position():
    assert holds("X true", {"A"}) is False
    assert holds("X true", {"A"}, {"B"}) is True


def test_next_looks_one_position_ahead():
    assert holds("X B[]", {"A"}, {"B"}) is True
    assert holds("X B[]", {"B"}, {"A"}) is False


# --- future ---------------------------------------------------------------------------


@pytest.mark.parametrize("source,word,expected", [
    ("F B[]", ({"A"}, {"B"}), True),
    ("F B[]", ({"A"}, {"A"}), False),
    ("G A[]", ({"A"}, {"A"}), True),
    ("G A[]", ({"A"}, set()), False),
    ("A[] U B[]", ({"A"}, {"B"}), True),
    ("A[] U B[]", ({"B"},), True),
    ("A[] U B[]", (set(), {"B"}), False),
])
def test_future_operators(source, word, expected):
    assert holds(source, *word) is expected


# --- past -------------------------------------------------------------------------------


def test_previous_is_false_at_the_first_position():
    assert satisfies_at(parse_formula("Y A[]"), w({"A"}), 0) is False
    assert satisfies_at(parse_formula("Y A[]"), w({"A"}, set()), 1) is True


def test_once_includes_the_current_position():
    assert satisfies_at(parse_formula("O A[]"), w({"A"}), 0) is True
    assert satisfies_at(parse_formula("O A[]"), w(set(), {"A"}), 1) is True
    assert satisfies_at(parse_formula("O A[]"), w({"A"}, set()), 1) is True


def test_since():
    formula = parse_formula("A[] S B[]")
    assert satisfies_at(formula, w({"B"}, {"A"}), 1) is True
    assert satisfies_at(formula, w({"B"}, set()), 1) is False
    assert satisfies_at(formula, w({"B"}), 0) is True


def test_mixed_past_inside_future():
    assert holds("G(A[] implies O B[])", {"B"}, {"A"}) is True
    assert holds("G(A[] implies O B[])", {"A"}, {"B"}) is False


# --- End and trace shapes -----------------------------------------------------------------


def test_end_is_an_ordinary_proposition():
    assert holds("F End", {"A"}, {"End"}) is True
    assert holds("F End", {"A"}) is False


def test_the_empty_word_is_not_a_trace():
    with pytest.raises(ValueError):
        satisfies(parse_formula("true"), [])


def test_generated_traces_follow_the_runtime_discipline():
    """Ordinary letters never contain End, and End occurs exactly once, last."""
    for trace in traces({"A", "B"}, 3):
        assert trace[-1] == frozenset({"End"})
        assert all("End" not in letter for letter in trace[:-1])


def test_letters_enumerate_the_powerset():
    assert len(letters({"A", "B"})) == 4
