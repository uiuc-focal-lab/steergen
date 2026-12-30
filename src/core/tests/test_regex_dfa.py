"""The regex DFA: the same language as Python's `re` and Z3, in linear time."""

from __future__ import annotations

import re
import time

import pytest
import z3
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from src.core.regex import (
    ReAny,
    ReChar,
    ReClass,
    ReConcat,
    ReEpsilon,
    ReRepeat,
    ReUnion,
    matches,
    parse_regex,
    to_python_pattern,
)
from src.core.regex_dfa import MAX_STATES, RegexDFA, RegexTooLarge, build, dfa_of
from src.offlineProcessor.theory_z3 import Z3Context

ALPHABET = "abc-é"


def regexes():
    """Random ASTs over a small alphabet, with every construct the parser can produce."""
    leaf = st.one_of(
        st.just(ReEpsilon()),
        st.sampled_from(ALPHABET).map(ReChar),
        st.just(ReAny()),
        st.tuples(st.lists(st.tuples(st.sampled_from("ab-"), st.sampled_from("bcé")),
                           min_size=1, max_size=2), st.booleans())
          .map(lambda t: ReClass(tuple((lo, hi) if lo <= hi else (hi, lo) for lo, hi in t[0]),
                                 t[1])),
    )

    def grow(inner):
        return st.one_of(
            st.lists(inner, min_size=2, max_size=3).map(lambda p: ReConcat(tuple(p))),
            st.lists(inner, min_size=2, max_size=3).map(lambda o: ReUnion(tuple(o))),
            st.tuples(inner, st.sampled_from([(0, None), (1, None), (0, 1), (2, 3), (0, 2),
                                              (3, None), (2, 2), (0, 0)]))
              .map(lambda t: ReRepeat(t[0], *t[1])),
        )

    return st.recursive(leaf, grow, max_leaves=6)


TEXTS = st.text(alphabet=ALPHABET + "x\n", max_size=7)


@given(regex=regexes(), texts=st.lists(TEXTS, min_size=1, max_size=8))
@settings(max_examples=300, deadline=None)
def test_the_dfa_agrees_with_python_re(regex, texts):
    try:
        pattern = re.compile(to_python_pattern(regex), re.DOTALL)
    except re.error:
        assume(False)            # e.g. a repeated empty group, which renders as a bare `*`
    dfa = build(regex)
    for text in texts:
        assert dfa.matches(text) == (pattern.fullmatch(text) is not None), \
            (to_python_pattern(regex), text)


@given(regex=regexes(), texts=st.lists(TEXTS, min_size=1, max_size=4))
@settings(max_examples=120, deadline=None)
def test_the_dfa_agrees_with_z3(regex, texts):
    """The one that matters for consistency: S4 matches with the DFA, the tables with Z3."""
    lowered = Z3Context().regex(regex)
    dfa = build(regex)
    for text in texts:
        verdict = z3.simplify(z3.InRe(z3.StringVal(text), lowered))
        assert z3.is_true(verdict) or z3.is_false(verdict)
        assert dfa.matches(text) == z3.is_true(verdict), (to_python_pattern(regex), text)


@pytest.mark.parametrize("pattern", ["(a|a)*b", "(a|aa)*b", "(a*)*b", "(a+)+b", "(.*a){8}b"])
def test_matching_is_linear_where_backtracking_is_exponential(pattern):
    regex = parse_regex(pattern)
    dfa = build(regex)
    started = time.perf_counter()
    assert not dfa.matches("a" * 100_000)
    assert time.perf_counter() - started < 0.5


def test_python_re_really_does_blow_up_on_that_input():
    """Why the DFA exists. 22 characters, not 100 000."""
    started = time.perf_counter()
    re.fullmatch("(?:a|a)*b", "a" * 22)
    assert time.perf_counter() - started > 0.02


def test_unicode_edges():
    assert matches(parse_regex("."), "😀")
    assert matches(parse_regex("[^a-z]"), "é") and not matches(parse_regex("[^a-z]"), "q")
    assert matches(parse_regex("[a-z]"), "z") and not matches(parse_regex("[a-z]"), "{")
    assert matches(parse_regex("a.c"), "a\nc")


def test_an_empty_group_repeated_is_the_empty_string():
    """`a()*` is `a`. Python's `re` matched it as `a*` before the renderer was fixed."""
    regex = parse_regex("a()*")
    assert matches(regex, "a") and not matches(regex, "aa")
    assert re.fullmatch(to_python_pattern(regex), "aa") is None


def test_a_zero_repeat_is_the_empty_string_in_z3_too():
    """z3py's `Loop(r, 0, 0)` means `r*`; the lowering must say ε instead."""
    lowered = Z3Context().regex(parse_regex("x{0}"))
    assert z3.is_true(z3.simplify(z3.InRe(z3.StringVal(""), lowered)))
    assert z3.is_false(z3.simplify(z3.InRe(z3.StringVal("x"), lowered)))


def test_the_empty_language_and_the_empty_string():
    assert matches(parse_regex("a{0}"), "") and not matches(parse_regex("a{0}"), "a")
    assert matches(parse_regex("(|a)"), "")


def test_a_dfa_round_trips_through_json_and_malformed_ones_are_refused():
    dfa = build(parse_regex("/accounts/[0-9]+/transfers"))
    back = RegexDFA.from_json(dfa.to_json())
    assert back == dfa and back.matches("/accounts/12/transfers")
    broken = dfa.to_json()
    broken["delta"][0] = broken["delta"][0][:-1]
    with pytest.raises(ValueError):
        RegexDFA.from_json(broken)


def test_an_exponential_pattern_is_refused_not_built():
    """`.*a.{k}` needs 2^(k+1) states; past MAX_STATES it is refused with a reason."""
    assert build(parse_regex(".*a.{10}")).size == 2048
    with pytest.raises(RegexTooLarge):
        build(parse_regex(".*a.{12}"))
    assert MAX_STATES == 4096


def test_the_type_checker_refuses_it_with_a_code():
    from src.core.diagnostics import DiagnosticError
    from src.parser.parse import parse
    from src.parser.typecheck import check
    source = """
policy Big {
  id : String
  register r : String
  event E[↓r]()
    well_formed r in re".*a.{12}"
  eventLabel E[↓r] matches E when true
  formula G(E[↓r] implies true)
}
"""
    with pytest.raises(DiagnosticError) as err:
        check(parse(source))
    assert "E_REGEX_TOO_LARGE" in err.value.codes


def test_dfas_are_built_once_per_pattern():
    regex = parse_regex("q[0-9]{3}")
    assert dfa_of(regex) is dfa_of(parse_regex("q[0-9]{3}"))
