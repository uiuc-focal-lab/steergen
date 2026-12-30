"""M3: the regular-expression sublanguage.

The dialect is deliberately narrower than Python's: only genuinely regular constructs are
accepted, so a pattern can compile to a DFA as well as to a Z3 regular expression. Where
the dialect does accept a pattern, it must mean what a reader of Python regexes expects,
which is what the agreement test pins.
"""

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from src.core.regex import (
    ReChar,
    ReClass,
    ReConcat,
    RegexSyntaxError,
    ReRepeat,
    matches,
    parse_regex,
    to_python_pattern,
)

PATTERNS = ["a+b*", "[0-9]+", "/a/[0-9]+", "a|bc", "x{2,3}", "[^0-9]+", "(ab)+", "a.c",
            r"a\.c", r"\d{2}", "(a|b)*c", "a{2,}", "(a*)*"]


@pytest.mark.parametrize("pattern", PATTERNS)
def test_accepted_patterns_parse(pattern):
    parse_regex(pattern)


def test_structure_is_what_it_looks_like():
    node = parse_regex("a[0-9]+")
    assert isinstance(node, ReConcat)
    assert node.parts[0] == ReChar("a")
    assert node.parts[1] == ReRepeat(ReClass((("0", "9"),), False), 1, None)


@pytest.mark.parametrize("pattern,reason", [
    (r"(?=a)", "lookaround"),
    (r"(?:a)", "group extension"),
    (r"(a)\1", "backreference"),
    ("^a", "anchor"),
    ("a$", "anchor"),
    (r"\ba", "word boundary"),
    ("a**", "stacked quantifier"),
    ("a*?", "lazy quantifier"),
    ("[a", "unclosed class"),
    ("(a", "unclosed group"),
    ("*a", "nothing to repeat"),
    ("[z-a]", "reversed range"),
])
def test_non_regular_or_unsupported_patterns_are_rejected(pattern, reason):
    with pytest.raises(RegexSyntaxError):
        parse_regex(pattern)


def test_stacked_quantifiers_are_rejected_by_python_too():
    """`a**` is a syntax error on both sides, so rejecting it keeps the oracle aligned."""
    with pytest.raises(re.error):
        re.compile("a**")
    with pytest.raises(RegexSyntaxError):
        parse_regex("a**")


@pytest.mark.parametrize("pattern,greedy", [("a*?", "a*"), ("a+?", "a+")])
def test_lazy_quantifiers_are_a_deliberate_narrowing(pattern, greedy):
    """Python accepts these; we do not.

    Laziness changes which match `re` reports, never which strings are matched, so a lazy
    quantifier is meaningless for membership and would only mislead a policy author.
    Rejecting it is a narrowing of Python's dialect, not a disagreement with it.
    """
    assert re.compile(pattern)  # Python is happy
    with pytest.raises(RegexSyntaxError):
        parse_regex(pattern)
    for text in ("", "a", "aa"):
        assert (re.fullmatch(pattern, text) is not None) == \
            (re.fullmatch(greedy, text) is not None)


@pytest.mark.parametrize("pattern", PATTERNS)
@given(text=st.text(alphabet="ab/.c0123456789", max_size=6))
@settings(max_examples=50, deadline=None)
def test_membership_agrees_with_python_re(pattern, text):
    assert matches(parse_regex(pattern), text) == \
        (re.fullmatch(pattern, text, re.DOTALL) is not None)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_rendering_round_trips_through_python(pattern):
    """Rendering must stay a valid Python pattern, since concrete matching uses it."""
    re.compile(to_python_pattern(parse_regex(pattern)))


def test_dot_matches_a_newline():
    """`.` in our dialect is any character, with no DOTALL flag to forget."""
    assert matches(parse_regex("a.c"), "a\nc")
