"""M11c: string existentials eliminated by automata — exact, and never by Z3's string solver."""

from __future__ import annotations

import itertools

import pytest
import z3
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from src.core import regex_dfa as D
from src.core.regex import parse_regex
from src.core.tests.test_regex_dfa import regexes
from src.offlineProcessor.string_qe import eliminate, regex_term
from src.offlineProcessor.theory_z3 import Z3Context

CTX = Z3Context()
W, V = z3.String("w"), z3.String("v")
P, Q, S = z3.String("x@p"), z3.String("x@q"), z3.String("s@id")
POOL = ("", "a", "b", "ab", "ba", "aab", "c", "é")


def lowered(regex):
    return CTX.regex(regex)


def z3_holds(formula, timeout_ms: int = 5000) -> bool | None:
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(formula)
    verdict = solver.check()
    if verdict == z3.sat:
        return True
    return False if verdict == z3.unsat else None


# --- intersection, complement, counting ----------------------------------------------------


@given(a=regexes(), b=regexes(), texts=st.lists(st.text(alphabet="abc-é", max_size=6),
                                                min_size=1, max_size=6))
@settings(max_examples=150, deadline=None)
def test_intersection_and_complement_agree_with_z3(a, b, texts):
    za, zb = lowered(a), lowered(b)
    both = D.build_term(D.intersection((D.term(a), D.complement(D.term(b)))))
    for text in texts:
        verdict = z3.simplify(z3.InRe(z3.StringVal(text),
                                      z3.Intersect(za, z3.Complement(zb))))
        assert both.matches(text) == z3.is_true(verdict), text


FINITE = D.term(parse_regex("[ab]{0,4}"))
UNIVERSE = ["".join(p) for n in range(5) for p in itertools.product("ab", repeat=n)]


@given(regex=regexes())
@settings(max_examples=200, deadline=None)
def test_counting_and_enumeration_agree_with_brute_force(regex):
    """Within [ab]{0,4} the language is finite and can be listed by hand."""
    dfa = D.build_term(D.intersection((D.term(regex), FINITE)))
    expected = sorted((s for s in UNIVERSE if dfa.matches(s)), key=lambda s: (len(s), s))
    assert D.count_upto(dfa, 100) == len(expected)
    assert D.count_upto(dfa, 3) == min(3, len(expected))
    assert D.strings(dfa, len(expected)) == expected


def test_counting_infinite_and_wide_languages():
    assert D.count_upto(D.build(parse_regex("a*")), 7) == 7
    assert D.count_upto(D.build(parse_regex(".")), 10) == 10         # 0x30000 characters
    assert D.count_upto(D.build(parse_regex("a{0}")), 5) == 1
    assert D.count_upto(D.build_term(D.EMPTY), 5) == 0
    assert D.strings(D.build(parse_regex("[^a]")), 1) == ["\x00"]


def test_regexes_read_back_from_z3_mean_the_same():
    for pattern in ("usr/.*", "acct-[0-9]+", "[^a-c]{2,4}", "(ab)*|x?", "a{3}", "x{0}", "."):
        regex = parse_regex(pattern)
        back = D.build_term(regex_term(z3.simplify(lowered(regex))))
        for text in ("", "usr/a", "acct-1", "dd", "abab", "x", "aaa", "é", "acct-"):
            assert back.matches(text) == D.build(regex).matches(text), (pattern, text)


# --- elimination ---------------------------------------------------------------------------


def exists_by_z3(formula, variables, values: dict) -> bool | None:
    ground = z3.substitute(formula, *[(c, z3.StringVal(v)) for c, v in values.items()])
    return z3_holds(ground)


def evaluate(result, values: dict) -> bool:
    ground = z3.simplify(z3.substitute(result, *[(c, z3.StringVal(v))
                                                 for c, v in values.items()]))
    assert z3.is_true(ground) or z3.is_false(ground), ground
    return z3.is_true(ground)


def check(formula, variables, params=(P, Q, S)):
    formula = z3.simplify(formula)
    result = eliminate(formula, variables)
    assert result is not None, formula
    names = {v.decl().name() for v in variables}
    from src.offlineProcessor.table import free_constants
    assert not names & set(free_constants(result))
    present = set(free_constants(formula))
    params = [c for c in params if c.decl().name() in present] or list(params[:1])
    pool = POOL if len(params) < 3 else POOL[:5]
    compared = 0
    for combo in itertools.product(pool, repeat=len(params)):
        values = dict(zip(params, combo, strict=True))
        expected = exists_by_z3(formula, variables, values)
        if expected is None:
            continue
        assert evaluate(result, values) == expected, (formula, combo, result)
        compared += 1
    assert compared > 0
    return result


def atoms(variables, params):
    terms = st.sampled_from([*variables, *params, *(z3.StringVal(c) for c in ("", "a", "ab"))])
    var = st.sampled_from(variables)
    membership = st.tuples(var, regexes()).map(lambda t: z3.InRe(t[0], lowered(t[1])))
    equality = st.tuples(var, terms).map(lambda t: t[0] == t[1])
    prefix = st.tuples(var, st.sampled_from(["a", "ab", "usr/"])).map(
        lambda t: z3.PrefixOf(z3.StringVal(t[1]), t[0]))
    return st.one_of(membership, equality, prefix)


def formulas(variables, params=(P, Q, S)):
    base = atoms(variables, params)
    return st.recursive(
        st.one_of(base, base.map(z3.Not)),
        lambda inner: st.one_of(st.lists(inner, min_size=2, max_size=3).map(lambda f: z3.And(*f)),
                                st.lists(inner, min_size=2, max_size=3).map(lambda f: z3.Or(*f))),
        max_leaves=5)


@given(formula=formulas([W]))
@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_one_variable_agrees_with_z3_on_every_ground_parameter(formula):
    check(formula, [W])


@given(formula=formulas([W, V], (P, S)))
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_two_variables_agree_with_z3_on_every_ground_parameter(formula):
    check(formula, [W, V], params=(P, S))


AB = z3.Union(z3.Re("a"), z3.Re("b"))


@pytest.mark.parametrize("formula,expected", [
    # |L| = 2 and two terms excluded: true exactly when they do not cover {a, b}.
    (z3.And(z3.InRe(W, AB), W != P, W != Q), None),
    # k + 1 distinct strings in a k-string language: false (pigeonhole, 3 into 2).
    (z3.And(z3.InRe(W, AB), z3.InRe(V, AB), z3.InRe(z3.String("u"), AB),
            z3.Distinct(W, V, z3.String("u"))), False),
    # ... and k into k: true.
    (z3.And(z3.InRe(W, AB), z3.InRe(V, AB), W != V), True),
    (z3.And(z3.InRe(W, z3.Loop(z3.Re("a"), 3, 3)), W != z3.StringVal("aaa")), False),
    (z3.And(W == S, z3.InRe(W, AB)), None),                 # substituted: s@id ∈ {a, b}
    (z3.Or(W == z3.StringVal("a"), W == z3.StringVal("b")), True),
    (z3.Not(z3.PrefixOf(z3.StringVal("usr/"), W)), True),
])
def test_named_cases(formula, expected):
    variables = [W, V, z3.String("u")] if "u" in str(formula) else \
        [W, V] if "v" in str(formula) else [W]
    result = check(formula, variables)
    if expected is not None:
        assert z3.is_true(result) if expected else z3.is_false(result)


def test_what_it_cannot_read_is_left_to_z3():
    assert eliminate(z3.Concat(W, z3.StringVal("a")) == P, [W]) is None   # concatenation
    assert eliminate(z3.Length(W) > z3.Length(P), [W]) is None             # length vs length
    assert z3.is_true(eliminate(z3.Length(W) > 3, [W]))   # simplify's length atoms are read
    assert eliminate(z3.And(z3.Int("l") > 0, W == P), [z3.Int("l"), W]) is None
