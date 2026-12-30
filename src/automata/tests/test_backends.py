"""M4/M4b: the two delegated backends, and what each one is trusted for.

Neither tool is trusted blindly: every import is checked against the direct semantics, and
these tests pin the two behaviours that are easy to get silently wrong — strong next, and
`to_finite` leaving the result incomplete.
"""

import pytest
from src.automata.backend import (
    AlphabetCoding,
    TranslationError,
    backend_status,
    missing_backends,
)
from src.automata.ltlf2dfa_backend import Ltlf2DfaBackend, parse_mona_dot
from src.automata.ltlf2dfa_backend import serialize as mona_serialize
from src.automata.spot_backend import SpotBackend
from src.automata.spot_backend import serialize as spot_serialize
from src.automata.validate import check_complete, check_deterministic, validate
from src.parser.parse import parse_formula

SPOT = SpotBackend()
MONA = Ltlf2DfaBackend(past=True)

spot_only = pytest.mark.skipif(not SPOT.available(), reason="Spot is not installed")
mona_only = pytest.mark.skipif(not MONA.available(), reason="MONA is not on PATH")

AP = frozenset({"A", "B", "End"})


def coding(propositions=AP):
    return AlphabetCoding.of(propositions)


# --- symbol coding ---------------------------------------------------------------------


def test_propositions_are_mangled_to_backend_safe_symbols():
    """ltlf2dfa's parser accepts only lowercase names, so CamelCase must not reach it."""
    code = AlphabetCoding.of(frozenset({"HighValueTransfer", "End"}))
    assert set(code.encode.values()) == {"p0", "p1"}
    assert code.decode[code.encode["HighValueTransfer"]] == "HighValueTransfer"


@mona_only
def test_camelcase_would_break_the_past_backend_without_coding():
    from lark.exceptions import UnexpectedInput
    from ltlf2dfa.parser.ppltl import PPLTLParser

    with pytest.raises(UnexpectedInput):
        PPLTLParser()("O(HighValueTransfer)").to_dfa()


# --- serialization ----------------------------------------------------------------------


def test_dsl_next_is_emitted_as_spot_strong_next():
    """`X[!]` is strong next; Spot's bare `X` is weak and would change the meaning."""
    source = spot_serialize(parse_formula("X A[]"), coding().encode)
    assert "X[!]" in source
    assert "X(" not in source.replace("X[!](", "")


def test_serialization_uses_mangled_names_only():
    source = spot_serialize(parse_formula("G(A[] implies F B[])"), coding().encode)
    assert "A" not in source and "B" not in source
    assert "p0" in source


@pytest.mark.parametrize("source", ["Y A[]", "O A[]", "A[] S B[]"])
def test_spot_serializer_refuses_past_operators(source):
    with pytest.raises(TranslationError):
        spot_serialize(parse_formula(source), coding().encode)


@pytest.mark.parametrize("source", ["X A[]", "F A[]", "A[] U B[]"])
def test_past_serializer_refuses_future_operators(source):
    with pytest.raises(TranslationError):
        mona_serialize(parse_formula(source), coding().encode, past=True)


# --- Spot import -------------------------------------------------------------------------


@spot_only
@pytest.mark.spot
@pytest.mark.parametrize("source", [
    "true", "A[]", "X A[]", "F A[]", "G A[]", "A[] U B[]",
    "G(A[] implies F B[])", "F(A[] and X B[])", "not A[]", "A[] implies B[]",
])
def test_spot_compiles_and_conforms(source):
    formula = parse_formula(source)
    dfa = SPOT.compile(formula, AP)
    validate(dfa, formula, max_length=3)


@spot_only
@pytest.mark.spot
def test_spot_output_is_completed_after_to_finite():
    """`to_finite` drops non-alive parts, so the result needs re-completing."""
    import spot

    formula = parse_formula("G(A[] implies X B[])")
    raw = spot.to_finite(spot.translate(
        spot.from_ltlf(spot.formula(spot_serialize(formula, coding().encode))),
        "generic", "deterministic"))
    raw_total = sum(1 for s in range(raw.num_states()) for _ in raw.out(s))

    imported = SPOT.compile(formula, AP)
    assert not check_complete(imported), "the adapter must return a complete automaton"
    assert len(imported.transitions) > raw_total, "completion should add a sink edge"


@spot_only
@pytest.mark.spot
def test_completing_before_to_finite_would_lose_the_language():
    """Why the adapter completes only afterwards.

    Asking `translate` for a complete Büchi automaton adds a sink whose transitions are
    alive, which breaks `to_finite`'s assumption that `alive` only switches from true to
    false. It then returns an automaton with no transitions, so `not (X true)` — "this is
    the last position" — becomes the empty language. A generated-formula test caught this;
    this test records it so the option cannot quietly come back.
    """
    import spot

    source = spot_serialize(parse_formula("not (X true)"), coding().encode)
    ltl = spot.from_ltlf(spot.formula(source))

    completed_first = spot.to_finite(spot.translate(ltl, "generic", "deterministic",
                                                    "complete"))
    assert sum(1 for s in range(completed_first.num_states())
               for _ in completed_first.out(s)) == 0

    correct = SPOT.compile(parse_formula("not (X true)"), AP)
    assert correct.accepts([{"End"}]) is True
    assert correct.accepts([{"A"}, {"End"}]) is False


@spot_only
@pytest.mark.spot
def test_strong_next_rejects_a_one_position_trace():
    dfa = SPOT.compile(parse_formula("X true"), AP)
    assert dfa.accepts([{"End"}]) is False
    assert dfa.accepts([{"A"}, {"End"}]) is True


# --- MONA import ---------------------------------------------------------------------------


def test_mona_dot_parsing():
    dot = '''digraph MONA_DFA {
 node [shape = doublecircle]; 1; 2;
 node [shape = circle]; 1;
 init -> 1;
 1 -> 1 [label="~p0 & ~p1"];
 1 -> 2 [label="p1"];
 1 -> 3 [label="p0 & ~p1"];
 2 -> 2 [label="true"];
 3 -> 3 [label="true"];
}'''
    dfa = parse_mona_dot(dot, frozenset({"A", "B"}), {"p0": "A", "p1": "B"})
    assert dfa.initial == 1
    assert dfa.accepting == {1, 2}
    assert dfa.states == {1, 2, 3}
    assert dfa.step(1, {"B"}) == 2


def test_mona_initial_state_marker_does_not_unmark_acceptance():
    """MONA re-declares the initial state as a plain circle; that must not override it."""
    dot = ('digraph MONA_DFA {\n node [shape = doublecircle]; 1;\n'
           ' node [shape = circle]; 1;\n init -> 1;\n 1 -> 1 [label="true"];\n}')
    dfa = parse_mona_dot(dot, frozenset({"A"}), {"p0": "A"})
    assert dfa.accepting == {1}


@pytest.mark.parametrize("label,letter,expected", [
    ("true", set(), True),
    ("p0", {"A"}, True),
    ("~p0", {"A"}, False),
    ("p0 & ~p1", {"A"}, True),
    ("p0 | p1", {"B"}, True),
    ("~p0 & ~p1", set(), True),
])
def test_mona_guard_syntax(label, letter, expected):
    from src.automata.symbolic_dfa import holds

    dot = (f'digraph d {{\n node [shape = doublecircle]; 2;\n init -> 1;\n'
           f' 1 -> 2 [label="{label}"];\n}}')
    dfa = parse_mona_dot(dot, frozenset({"A", "B"}), {"p0": "A", "p1": "B"})
    assert holds(dfa.transitions[0].guard, frozenset(letter)) is expected


def test_unknown_atom_in_a_mona_guard_is_an_error():
    dot = 'digraph d {\n init -> 1;\n 1 -> 1 [label="pZ"];\n}'
    with pytest.raises(TranslationError):
        parse_mona_dot(dot, frozenset({"A"}), {"p0": "A"})


@mona_only
@pytest.mark.mona
@pytest.mark.parametrize("source", [
    "O A[]", "Y A[]", "A[] S B[]", "Y Y A[]", "O(A[] and B[])", "not O A[]",
])
def test_past_backend_compiles_and_conforms(source):
    """A past automaton accepts exactly when the formula holds at the last position."""
    formula = parse_formula(source)
    dfa = MONA.compile(formula, frozenset({"A", "B"}))
    validate(dfa, formula, max_length=3, at_last_position=True)


@mona_only
@pytest.mark.mona
def test_imported_past_automata_are_deterministic_and_complete():
    dfa = MONA.compile(parse_formula("A[] S B[]"), frozenset({"A", "B"}))
    assert not check_deterministic(dfa)
    assert not check_complete(dfa)


# --- availability reporting -------------------------------------------------------------


def test_backend_status_reports_both_backends():
    names = {status.name for status in backend_status()}
    assert names == {"spot", "mona"}


def test_every_status_carries_an_actionable_remedy():
    """A missing backend silently removes suites, so the report must say how to fix it."""
    for status in backend_status():
        assert status.remedy and status.covers
        assert len(status.remedy) > 20


def test_missing_backends_is_a_subset_of_all_backends():
    assert set(missing_backends()) <= set(backend_status())


def test_the_past_backend_status_names_the_past_operators():
    """The warning has to say what goes untested, not merely that something is missing."""
    mona = next(s for s in backend_status() if s.name == "mona")
    assert "Y" in mona.covers and "O" in mona.covers and "S" in mona.covers
    assert "MONA" in mona.remedy


def test_status_renders_for_a_terminal_line():
    for status in backend_status():
        rendered = str(status)
        assert status.name in rendered
        assert ("ok" in rendered) == status.available
