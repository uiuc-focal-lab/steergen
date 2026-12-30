"""M13: the ltlf2dfa -> MONA route, the feasible alphabet, and the restricted automaton.

The route replaces Spot, the past abstraction + product, and the hand-written first-order
translation as the default. Those stay as oracles, and this file holds the new route to them:

* the three position-0 identities it relies on;
* the listing parser against ltlf2dfa's own parser;
* language equality with every legacy route and with Spot, over every letter;
* conformance with the direct semantics on generated formulas of any nesting;
* over the feasible letters Σ: the same verdict as the legacy automaton on every Σ-word, a
  minimal automaton, and the alphabet surviving an artifact round trip.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from src.automata.backend import AlphabetCoding
from src.automata.compile import compile_formula, compile_policy
from src.automata.fol_backend import FolBackend, run_mona
from src.automata.mona_backend import (
    MonaBackend,
    at_start,
    mona_program,
    parse_mona_listing,
)
from src.automata.semantics import satisfies, satisfies_at, traces
from src.automata.spot_backend import SpotBackend
from src.automata.symbolic_dfa import END
from src.automata.validate import check_complete, check_deterministic
from src.offlineProcessor.letters import feasible_letters
from src.parser.parse import parse, parse_formula
from src.parser.typecheck import check
from tests.policy_generator import generate
from tests.test_mixed_temporal import (
    ALPHABET,
    AP,
    FUTURE,
    MIXED,
    PAST_IN_FUTURE,
    any_formulas,
    equivalent,
)

ROOT = Path(__file__).resolve().parents[1]
MONA = MonaBackend()
pytestmark = pytest.mark.skipif(not MONA.available(), reason="MONA / ltlf2dfa not installed")


# --- position 0 ----------------------------------------------------------------------------

@pytest.mark.parametrize("source, expected", [
    ("Y A[]", "false"),
    ("O A[]", "A[]"),
    ("A[] S B[]", "B[]"),
    ("O(Y A[])", "false"),
    ("(Y A[]) or (O B[])", "false or B[]"),
    ("not (A[] S (O B[]))", "not B[]"),
    ("X(Y A[])", "X(Y A[])"),              # under a future operator: untouched
    ("G(A[] implies Y B[])", "G(A[] implies Y B[])"),
])
def test_past_operators_at_the_root_are_resolved(source, expected):
    got, want = at_start(parse_formula(source)), parse_formula(expected)
    for trace in traces(AP, 3):
        assert satisfies_at(got, trace, 0) == satisfies_at(want, trace, 0), (source, trace)
        assert satisfies(got, trace) == satisfies(parse_formula(source), trace), source


# --- the listing parser ----------------------------------------------------------------------

@pytest.mark.parametrize("source", MIXED[:6] + FUTURE[:4] + PAST_IN_FUTURE[:4] + ["false"])
def test_the_listing_parser_agrees_with_ltlf2dfas(source):
    from ltlf2dfa.ltlf2dfa import output2dot
    from src.automata.ltlf2dfa_backend import parse_mona_dot

    coding = AlphabetCoding.of(ALPHABET)
    output = run_mona(mona_program(parse_formula(source), coding, ALPHABET, None))
    ours = parse_mona_listing(output, ALPHABET, coding.decode)
    theirs = parse_mona_dot(output2dot(output), ALPHABET, coding.decode)
    assert equivalent(ours, theirs) == [], source


def test_an_unsatisfiable_formula_is_one_rejecting_state():
    dfa = MONA.compile(parse_formula("A[] and not A[]"), ALPHABET)
    assert len(dfa.states) == 1 and not dfa.accepting
    assert not check_deterministic(dfa) and not check_complete(dfa)


# --- against every other route, over every letter -------------------------------------------

@pytest.mark.parametrize("source", MIXED + FUTURE + PAST_IN_FUTURE)
def test_the_same_language_as_the_first_order_route(source):
    formula = parse_formula(source)
    assert equivalent(MONA.compile(formula, ALPHABET), FolBackend().compile(formula, ALPHABET)) \
        == [], source


@pytest.mark.skipif(not SpotBackend().available(), reason="Spot is not installed")
@pytest.mark.spot
@pytest.mark.parametrize("source", FUTURE + PAST_IN_FUTURE)
def test_the_same_language_as_spot_and_the_product(source):
    formula = parse_formula(source)
    legacy = compile_formula(formula, AP, route="legacy").dfa
    assert equivalent(MONA.compile(formula, ALPHABET), legacy) == [], source


@given(source=any_formulas())
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_generated_formulas_of_any_nesting_conform(source):
    formula = parse_formula(source)
    dfa = compile_formula(formula, AP, validate=False).dfa
    assert [t for t in traces(AP, 4) if dfa.accepts(t) != satisfies(formula, t)] == [], source


# --- over the feasible letters ---------------------------------------------------------------

def equivalent_over(first, second, letters) -> list:
    """A word over `letters` the two automata disagree on, or []."""
    start = (first.initial, second.initial)
    seen, frontier = {start: ()}, [start]
    while frontier:
        pair = frontier.pop()
        for letter in letters:
            nxt = (first.step(pair[0], letter), second.step(pair[1], letter))
            if nxt in seen:
                continue
            word = seen[pair] + (letter,)
            if (nxt[0] in first.accepting) != (nxt[1] in second.accepting):
                return list(word)
            seen[nxt] = word
            frontier.append(nxt)
    return []


def minimal_over(dfa, letters) -> list:
    """Pairs of states no word over `letters` tells apart (Moore's refinement)."""
    table = {(q, s): dfa.step(q, s) for q in dfa.states for s in letters}
    block = {q: q in dfa.accepting for q in dfa.states}
    while True:
        signature = {q: (block[q], tuple(block[table[(q, s)]] for s in letters))
                     for q in dfa.states}
        ids = {sig: i for i, sig in enumerate(sorted(set(signature.values()), key=str))}
        refined = {q: ids[signature[q]] for q in dfa.states}
        if len(set(refined.values())) == len(set(block.values())):
            break
        block = refined
    classes: dict = {}
    for q in dfa.states:
        classes.setdefault(block[q], []).append(q)
    return [c for c in classes.values() if len(c) > 1]


def restricted_and_legacy(source: str):
    policy = check(parse(source))
    sigma = feasible_letters(policy, policy.formula_propositions)
    letters = (*sigma, frozenset({END}))
    new = compile_policy(policy, validate=False).dfa
    legacy = compile_policy(policy, route="legacy", validate=False).dfa
    return new, legacy, letters


EXAMPLES = sorted((ROOT / "examples").glob("*.policy"))
AGENTC = [ROOT / "examples" / "agentC" / n for n in ("retail.policy", "airline.policy")]


@pytest.mark.parametrize("seed", range(30))
def test_generated_policies_agree_with_legacy_over_sigma(seed):
    new, legacy, letters = restricted_and_legacy(generate(seed))
    assert new.alphabet == tuple(sorted(set(letters), key=sorted))
    assert equivalent_over(new, legacy, letters) == [], seed
    assert minimal_over(new, letters) == [], seed
    assert not check_deterministic(new) and not check_complete(new)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_examples_agree_with_legacy_over_sigma(path):
    new, legacy, letters = restricted_and_legacy(path.read_text())
    assert equivalent_over(new, legacy, letters) == [], path.name
    assert minimal_over(new, letters) == [], path.name


@pytest.mark.slow
@pytest.mark.parametrize("path", AGENTC, ids=lambda p: p.name)
def test_agentc_policies_agree_with_legacy_over_sigma(path):
    """The legacy product needs ~20 s per policy here; retail_strict never finishes on it."""
    new, legacy, letters = restricted_and_legacy(path.read_text())
    assert equivalent_over(new, legacy, letters) == [], path.name
    assert minimal_over(new, letters) == [], path.name
    assert len(new.states) < len(legacy.states)


def test_the_strict_retail_policy_compiles_small_and_fast():
    import time

    policy = check(parse((ROOT / "examples" / "agentC" / "retail_strict.policy").read_text()))
    start = time.time()
    dfa = compile_policy(policy).dfa                        # validation on
    assert time.time() - start < 30
    assert len(dfa.states) < 50


def test_the_alphabet_survives_an_artifact_round_trip(tmp_path):
    from src.artifact.build import build
    from src.artifact.bundle import load, save

    source = (ROOT / "examples" / "confirm_high_transfer.policy").read_text()
    artifact = build(source, explain=False)
    save(artifact, tmp_path / "a.json")
    again = load(tmp_path / "a.json")
    assert artifact.dfa.alphabet is not None
    assert again.dfa.alphabet == artifact.dfa.alphabet
    assert again.dfa == artifact.dfa
