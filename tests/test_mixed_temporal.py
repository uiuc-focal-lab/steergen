"""M12: mixed past/future formulas, compiled exactly through first-order logic and MONA.

Four claims, each a test:

1. **Exact on arbitrary nesting**: a generated formula over every operator, past and future
   nested any way, gives an automaton that agrees with the direct semantics on every trace
   up to length 4.
2. **The same language as the existing routes** where those apply: Spot on the future
   fragment, abstraction + product on past-in-future — equal as languages over *every*
   word, decided on the automata, not sampled.
3. **A mixed policy works end to end**: it type-checks, compiles into an artifact, and the
   monitor enforces the obligation the future operator inside the past one creates.
4. **Failure is reported, never silent**: a MONA error or timeout is a `TranslationError`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from src.automata.backend import TranslationError
from src.automata.compile import compile_formula
from src.automata.fol_backend import FolBackend, run_mona
from src.automata.semantics import letters, satisfies, traces
from src.automata.spot_backend import SpotBackend
from src.automata.symbolic_dfa import END
from src.automata.validate import check_complete, check_deterministic
from src.parser.fragment import Fragment, classify
from src.parser.parse import parse_formula

FOL = FolBackend()
pytestmark = [pytest.mark.mona,
              pytest.mark.skipif(not FOL.available(), reason="MONA is not on PATH")]

AP = frozenset({"A", "B"})
ALPHABET = AP | {END}

MIXED = [
    "O(X A[])", "Y(X A[])", "Y(F A[])", "O(G A[])", "O(A[] U B[])", "A[] S (F B[])",
    "(X A[]) S B[]", "G(O(A[] U B[]))", "G(B[] implies O(A[] and F B[]))",
    "F(Y(X A[]))", "X(O(G A[]))", "G(A[] implies Y(F B[]))",
    "G(B[] implies O(A[] and X B[]))", "not O(F A[])", "(O(X X B[])) U A[]",
    "G(F(O(B[] and X A[])))", "O(F End)", "G(End implies O(A[] and not F B[]))",
]


def conforms(dfa, formula, length):
    return [t for t in traces(AP, length) if dfa.accepts(t) != satisfies(formula, t)]


@pytest.mark.parametrize("source", MIXED)
def test_named_mixed_formulas_conform(source):
    formula = parse_formula(source)
    assert classify(formula) is Fragment.MIXED_NESTED
    compiled = compile_formula(formula, AP, validate=False)
    assert compiled.fragment is Fragment.MIXED_NESTED
    assert not conforms(compiled.dfa, formula, 4), source
    assert not check_deterministic(compiled.dfa)
    assert not check_complete(compiled.dfa)


ATOMS = st.sampled_from(["A[]", "B[]", "true", "End"])
UNARY = ["not", "X", "F", "G", "Y", "O"]
BINARY = ["and", "or", "implies", "U", "S"]


@st.composite
def any_formulas(draw, depth=3):
    """Every operator, nested without restriction."""
    if depth == 0 or draw(st.integers(0, 4)) == 0:
        return draw(ATOMS)
    if draw(st.booleans()):
        return f"({draw(st.sampled_from(UNARY))} ({draw(any_formulas(depth - 1))}))"
    left, right = draw(any_formulas(depth - 1)), draw(any_formulas(depth - 1))
    return f"(({left}) {draw(st.sampled_from(BINARY))} ({right}))"


@given(source=any_formulas())
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_generated_formulas_of_any_nesting_conform(source):
    formula = parse_formula(source)
    dfa = FOL.compile(formula, ALPHABET)
    assert not conforms(dfa, formula, 4), source


# --- against the existing routes: language equality over every word ------------------------


def equivalent(first, second) -> list:
    """A word the two automata disagree on, or [] — by search over the product."""
    alphabet = letters(ALPHABET)
    start = (first.initial, second.initial)
    seen, frontier = {start: ()}, [start]
    while frontier:
        pair = frontier.pop()
        for letter in alphabet:
            nxt = (first.step(pair[0], letter), second.step(pair[1], letter))
            if nxt in seen:
                continue
            word = seen[pair] + (letter,)
            if (nxt[0] in first.accepting) != (nxt[1] in second.accepting):
                return list(word)
            seen[nxt] = word
            frontier.append(nxt)
    return []


FUTURE = ["A[]", "X A[]", "F A[]", "G A[]", "A[] U B[]", "G(A[] implies F B[])",
          "not (X true)", "F(A[] and X B[])", "G(not (X true) implies End)"]
PAST_IN_FUTURE = ["O A[]", "Y A[]", "A[] S B[]", "G(A[] implies O B[])", "F(O A[])",
                  "not O A[]", "X(O A[])", "G(O (Y A[]) implies B[])", "(O A[]) and (F B[])"]


@pytest.mark.skipif(not SpotBackend().available(), reason="Spot is not installed")
@pytest.mark.spot
@pytest.mark.parametrize("source", FUTURE + PAST_IN_FUTURE)
def test_the_same_language_as_spot_and_the_product(source):
    formula = parse_formula(source)
    existing = compile_formula(formula, AP).dfa
    assert equivalent(FOL.compile(formula, ALPHABET), existing) == [], source


def test_the_equivalence_check_finds_a_difference():
    """Non-vacuity. At position 0, `O(X A)` is `X A`; `F A` is a different language."""
    one = FOL.compile(parse_formula("O(X A[])"), ALPHABET)
    assert equivalent(one, FOL.compile(parse_formula("X A[]"), ALPHABET)) == []
    assert equivalent(one, FOL.compile(parse_formula("F A[]"), ALPHABET)) != []


# --- a mixed policy, end to end ------------------------------------------------------------


EXAMPLE = Path(__file__).parents[1] / "examples" / "audited_approval.policy"
APPROVE = '{"id": "s", "action": "Approve", "payload": {"account": "acct-1"}}'
PAY = '{"id": "s", "action": "Pay", "payload": {"account": "acct-1"}, "locals": {"amount": 5}}'
AUDIT = '{"id": "s", "action": "Audit", "payload": {"account": "acct-1"}}'
OTHER = '{"id": "s", "action": "Pay", "payload": {"account": "acct-2"}, "locals": {"amount": 5}}'


@pytest.fixture(scope="module")
def audited():
    from src import api
    return api.compile_policy(EXAMPLE.read_text())


def outcomes(artifact, steps):
    from src import api
    session = api.Session(artifact)
    return [(session.end("s") if step == "End" else session.check(step)).accepted
            for step in steps]


@pytest.mark.spot
def test_the_mixed_example_compiles_through_first_order_logic(audited):
    from src.parser.parse import parse
    from src.parser.typecheck import check
    assert check(parse(EXAMPLE.read_text())).fragment is Fragment.MIXED_NESTED
    dfa = audited.dfa
    assert dfa.accepts([{"Approve"}, {"Pay"}, {"Audit"}, {END}])
    assert dfa.accepts([{"Approve"}, {"Audit"}, {"Pay"}, {END}])
    assert not dfa.accepts([{"Approve"}, {"Pay"}, {END}])
    assert not dfa.accepts([{"Pay"}, {"Approve"}, {"Audit"}, {END}])


@pytest.mark.spot
@pytest.mark.parametrize("steps,expected", [
    ([APPROVE, PAY, "End"], [True, True, False]),       # the audit is still owed
    ([APPROVE, PAY, AUDIT, "End"], [True, True, True, True]),   # audited afterwards
    ([APPROVE, AUDIT, PAY, "End"], [True, True, True, True]),   # ... or before
    ([APPROVE, "End"], [True, True]),                   # nothing paid, nothing owed
    ([PAY], [False]),                                   # no approval to point back to
    ([APPROVE, OTHER], [True, False]),                  # a different account
])
def test_the_monitor_enforces_the_obligation_inside_the_past(audited, steps, expected):
    assert outcomes(audited, steps) == expected


@pytest.mark.spot
def test_the_mixed_artifact_survives_a_trip_through_json(audited, tmp_path):
    from src import api
    path = tmp_path / "audited.json"
    api.save_artifact(audited, path)
    assert outcomes(api.load_artifact(path), [APPROVE, PAY, "End"]) == [True, True, False]


# --- failures ------------------------------------------------------------------------------


def test_a_mona_error_is_a_translation_error():
    with pytest.raises(TranslationError, match="MONA failed"):
        run_mona("this is not MONA;")


def test_a_timeout_is_a_translation_error_not_a_hang():
    program = "var2 $ where true;\nex1 x: x in $;\n"
    with pytest.raises(TranslationError, match="did not finish"):
        run_mona(program, timeout_s=1e-6)

