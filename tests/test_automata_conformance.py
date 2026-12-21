"""High-level: compiled automata must mean what the formula means.

These are the tests that cover what no external tool can check for us — the past
abstraction, the product, and the two imports — and the differential between the two
backends on the fragment they share.
"""

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from src.automata.compile import compile_formula, compile_policy
from src.automata.ltlf2dfa_backend import Ltlf2DfaBackend
from src.automata.semantics import satisfies, traces
from src.automata.spot_backend import SpotBackend
from src.automata.symbolic_dfa import END
from src.automata.validate import check_complete, check_deterministic
from src.parser.fragment import Fragment
from src.parser.parse import parse, parse_formula
from src.parser.typecheck import check

SPOT = SpotBackend()
MONA = Ltlf2DfaBackend(past=True)
MONA_FUTURE = Ltlf2DfaBackend(past=False)

spot_only = pytest.mark.skipif(not SPOT.available(), reason="Spot is not installed")
mona_only = pytest.mark.skipif(not MONA.available(), reason="MONA is not on PATH")

AP = frozenset({"A", "B"})

FUTURE = [
    "true", "A[]", "not A[]", "X A[]", "X X A[]", "F A[]", "G A[]",
    "A[] U B[]", "G(A[] implies F B[])", "F(A[] and X B[])",
    "G A[] implies F B[]", "(F A[]) U B[]", "G(A[] implies X B[])",
    "F End", "G(A[] implies F End)",
    # "this is the last position": the case that exposed the completion-ordering bug
    "not (X true)", "not (X (X true))", "G(not (X true) implies End)",
]

PAST_IN_FUTURE = [
    "O A[]", "Y A[]", "A[] S B[]", "G(A[] implies O B[])",
    "F(O A[])", "G(O A[] implies B[])", "(O A[]) and (F B[])",
    "G(B[] implies Y A[])", "not O A[]", "X(O A[])",
    "(A[] S B[]) or (F A[])", "G(O (Y A[]) implies B[])",
]


@spot_only
@pytest.mark.spot
@pytest.mark.parametrize("source", FUTURE)
def test_future_formulas_conform(source):
    formula = parse_formula(source)
    dfa = compile_formula(formula, AP).dfa
    for trace in traces(AP, 3):
        assert dfa.accepts(trace) == satisfies(formula, trace), (source, trace)


@spot_only
@mona_only
@pytest.mark.spot
@pytest.mark.mona
@pytest.mark.parametrize("source", PAST_IN_FUTURE)
def test_past_in_future_formulas_conform(source):
    """The abstraction and the product are steergen's own; this is their only check. They
    are the legacy route since M13, kept as a test oracle."""
    formula = parse_formula(source)
    compiled = compile_formula(formula, AP, route="legacy")
    assert compiled.fragment is Fragment.PAST_IN_FUTURE
    assert compiled.past_parts
    for trace in traces(AP, 3):
        assert compiled.dfa.accepts(trace) == satisfies(formula, trace), (source, trace)


@spot_only
@mona_only
@pytest.mark.parametrize("source", FUTURE + PAST_IN_FUTURE)
def test_every_compiled_automaton_is_deterministic_and_complete(source):
    dfa = compile_formula(parse_formula(source), AP).dfa
    assert not check_deterministic(dfa)
    assert not check_complete(dfa)


# --- the two backends against each other -------------------------------------------------


@spot_only
@mona_only
@pytest.mark.spot
@pytest.mark.mona
@pytest.mark.parametrize("source", FUTURE)
def test_spot_and_mona_agree_on_the_common_fragment(source):
    """Two independent implementations of the same finite-trace semantics."""
    formula = parse_formula(source)
    alphabet = AP | {END}
    from_spot = SPOT.compile(formula, alphabet)
    from_mona = MONA_FUTURE.compile(formula, alphabet)
    for trace in traces(AP, 3):
        assert from_spot.accepts(trace) == from_mona.accepts(trace), (source, trace)


# --- generated formulas --------------------------------------------------------------------


ATOMS = st.sampled_from(["A[]", "B[]", "true", "End"])


@st.composite
def future_formulas(draw, depth=2):
    if depth == 0:
        return draw(ATOMS)
    kind = draw(st.sampled_from(["atom", "unary", "binary"]))
    if kind == "atom":
        return draw(ATOMS)
    if kind == "unary":
        op = draw(st.sampled_from(["not", "X", "F", "G"]))
        return f"({op} ({draw(future_formulas(depth - 1))}))"
    op = draw(st.sampled_from(["and", "or", "implies", "U"]))
    return f"(({draw(future_formulas(depth - 1))}) {op} ({draw(future_formulas(depth - 1))}))"


@st.composite
def past_formulas(draw, depth=2):
    if depth == 0:
        return draw(ATOMS)
    kind = draw(st.sampled_from(["atom", "unary", "binary"]))
    if kind == "atom":
        return draw(ATOMS)
    if kind == "unary":
        op = draw(st.sampled_from(["not", "Y", "O"]))
        return f"({op} ({draw(past_formulas(depth - 1))}))"
    op = draw(st.sampled_from(["and", "or", "implies", "S"]))
    return f"(({draw(past_formulas(depth - 1))}) {op} ({draw(past_formulas(depth - 1))}))"


@spot_only
@pytest.mark.spot
@given(source=future_formulas())
@settings(max_examples=25, deadline=None,
          suppress_health_check=[HealthCheck.too_slow])
def test_generated_future_formulas_conform(source):
    formula = parse_formula(source)
    dfa = compile_formula(formula, AP, validate=False).dfa
    for trace in traces(AP, 2):
        assert dfa.accepts(trace) == satisfies(formula, trace), (source, trace)


@spot_only
@mona_only
@pytest.mark.mona
@given(inner=past_formulas())
@settings(max_examples=15, deadline=None,
          suppress_health_check=[HealthCheck.too_slow])
def test_generated_past_subformulas_conform_inside_a_future_context(inner):
    """A generated pure-past formula, placed under `G(A implies ...)`."""
    source = f"G(A[] implies ({inner}))"
    formula = parse_formula(source)
    dfa = compile_formula(formula, AP, validate=False).dfa
    for trace in traces(AP, 2):
        assert dfa.accepts(trace) == satisfies(formula, trace), (source, trace)


# --- policies -------------------------------------------------------------------------------


@spot_only
@pytest.mark.spot
def test_the_example_policy_compiles(example_source):
    policy = check(parse(example_source))
    compiled = compile_policy(policy)
    assert compiled.fragment is Fragment.FUTURE_ONLY
    # The alphabet is what the formula reads; `Transfer` is declared but unread (M9c.0).
    assert compiled.dfa.propositions == {"HighValueTransfer", "Confirmed", END}
    assert "Transfer" in policy.propositions
    assert compiled.terminal


@spot_only
@pytest.mark.spot
def test_terminal_states_are_those_that_can_end_now(example_source):
    """A pending obligation means the state is not terminal."""
    compiled = compile_policy(check(parse(example_source)))
    dfa = compiled.dfa
    after_high_value = dfa.run([{"Transfer", "HighValueTransfer"}])
    assert after_high_value not in compiled.terminal
    after_confirmed = dfa.run([{"Transfer", "HighValueTransfer"}, {"Confirmed"}])
    assert after_confirmed in compiled.terminal


@spot_only
@pytest.mark.spot
def test_the_example_policy_accepts_and_rejects_the_expected_traces(example_source):
    dfa = compile_policy(check(parse(example_source))).dfa
    assert dfa.accepts([{"Transfer", "HighValueTransfer"}, {"Confirmed"}, {END}]) is True
    assert dfa.accepts([{"Transfer", "HighValueTransfer"}, {END}]) is False
    assert dfa.accepts([{"Transfer"}, {END}]) is True


@mona_only
@pytest.mark.mona
def test_a_mixed_policy_type_checks_and_compiles():
    """M12: a future operator inside a past one reaches the automata layer and compiles."""
    source = ("policy P { id : String event E[]() well_formed true "
              "eventLabel A[] matches E when true formula O (X A[]) }")
    # Over every letter: `∅` is not a letter E can carry (A holds whenever E occurs), so the
    # automaton restricted to the feasible letters would not read it.
    compiled = compile_policy(check(parse(source)), restrict=False)
    assert compiled.fragment is Fragment.MIXED_NESTED
    assert compiled.dfa.accepts([frozenset(), {"A"}, {END}])
    assert not compiled.dfa.accepts([{"A"}, {END}])
