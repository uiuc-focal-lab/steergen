"""M4b: the two constructions steergen owns — past abstraction and the product."""

import pytest
from src.automata.past_abstraction import ATOM_PREFIX, abstract
from src.automata.product import compose_past, substitute_atoms
from src.automata.symbolic_dfa import (
    FALSE,
    TRUE,
    GProp,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_not,
)
from src.automata.validate import check_complete, check_deterministic
from src.parser import pretty
from src.parser.parse import parse_formula

# --- abstraction -----------------------------------------------------------------------


def test_a_future_only_formula_is_left_alone():
    result = abstract(parse_formula("G(A[] implies F B[])"))
    assert result.parts == ()
    assert pretty.formula(result.skeleton) == "(G (A[] implies (F B[])))"


def test_a_maximal_past_subformula_becomes_an_atom():
    result = abstract(parse_formula("G(A[] implies O B[])"))
    assert len(result.parts) == 1
    name, part = result.parts[0]
    assert name == f"{ATOM_PREFIX}0"
    assert pretty.formula(part) == "(O B[])"
    assert pretty.formula(result.skeleton) == f"(G (A[] implies {name}[]))"


def test_nested_past_is_extracted_once_at_its_maximal_point():
    """`O(Y A)` is one past subformula, not two."""
    result = abstract(parse_formula("G(O (Y A[]))"))
    assert len(result.parts) == 1
    assert pretty.formula(result.parts[0][1]) == "(O (Y A[]))"


def test_two_past_subformulas_get_separate_atoms():
    result = abstract(parse_formula("(O A[]) and (Y B[])"))
    assert [name for name, _ in result.parts] == [f"{ATOM_PREFIX}0", f"{ATOM_PREFIX}1"]


def test_fresh_atoms_avoid_names_already_in_use():
    result = abstract(parse_formula("O A[]"), taken=frozenset({f"{ATOM_PREFIX}0"}))
    assert result.parts[0][0] == f"{ATOM_PREFIX}1"


def test_a_whole_past_formula_abstracts_to_a_single_atom():
    result = abstract(parse_formula("A[] S B[]"))
    assert pretty.formula(result.skeleton) == f"{ATOM_PREFIX}0[]"


# --- guard substitution -------------------------------------------------------------------


@pytest.mark.parametrize("guard,assignment,expected", [
    (GProp("p"), {"p": True}, TRUE),
    (GProp("p"), {"p": False}, FALSE),
    (g_not(GProp("p")), {"p": True}, FALSE),
    (g_and(GProp("A"), GProp("p")), {"p": True}, GProp("A")),
    (g_and(GProp("A"), GProp("p")), {"p": False}, FALSE),
])
def test_substitute_atoms(guard, assignment, expected):
    assert substitute_atoms(guard, assignment) == expected


def test_substitution_leaves_other_propositions_alone():
    guard = g_and(GProp("A"), g_not(GProp("p")))
    assert substitute_atoms(guard, {"p": False}) == GProp("A")


# --- product -------------------------------------------------------------------------------


def _once_monitor() -> SymbolicDFA:
    """Accepts a word whose final position is preceded-or-equalled by an A: `O A`."""
    A = GProp("A")
    return SymbolicDFA(
        propositions=frozenset({"A"}),
        states=frozenset({0, 1}),
        initial=0,
        accepting=frozenset({1}),
        transitions=(
            SymbolicTransition(0, A, 1),
            SymbolicTransition(0, g_not(A), 0),
            SymbolicTransition(1, TRUE, 1),
        ),
    )


def _future_requiring_atom() -> SymbolicDFA:
    """Accepts words whose first letter carries the past atom `p`."""
    p = GProp("p")
    return SymbolicDFA(
        propositions=frozenset({"A", "p"}),
        states=frozenset({0, 1, 2}),
        initial=0,
        accepting=frozenset({1}),
        transitions=(
            SymbolicTransition(0, p, 1),
            SymbolicTransition(0, g_not(p), 2),
            SymbolicTransition(1, TRUE, 1),
            SymbolicTransition(2, TRUE, 2),
        ),
    )


def test_product_without_monitors_is_the_identity():
    future = _future_requiring_atom()
    assert compose_past(future, (), future.propositions) is future


def test_the_monitor_moves_before_the_future_automaton_reads():
    """`p` at a position reflects the prefix *including* that position."""
    product = compose_past(_future_requiring_atom(), (("p", _once_monitor()),),
                           frozenset({"A"}))
    assert product.accepts([{"A"}]) is True     # O A holds at position 0
    assert product.accepts([set()]) is False    # it does not


def test_the_product_mentions_only_ordinary_propositions():
    from src.automata.symbolic_dfa import guard_props

    product = compose_past(_future_requiring_atom(), (("p", _once_monitor()),),
                           frozenset({"A"}))
    used = set().union(*(guard_props(t.guard) for t in product.transitions))
    assert "p" not in used


def test_the_product_inherits_determinism_and_completeness():
    product = compose_past(_future_requiring_atom(), (("p", _once_monitor()),),
                           frozenset({"A"}))
    assert not check_deterministic(product)
    assert not check_complete(product)


def test_only_reachable_product_states_are_kept():
    product = compose_past(_future_requiring_atom(), (("p", _once_monitor()),),
                           frozenset({"A"}))
    assert len(product.states) <= 3 * 2
    assert product.initial == 0
