"""Grammar cross-checks: LALR builds, Earley agrees, precedence has the shape we claim.

These are the tests that caught (a) `?rule: a (op b)* -> alias` defeating Lark's inlining,
so every formula reported `f_implies` at the root, and (b) keyword terminals that also match
NAME (`Real`, `true`) producing two Earley parses. Only the Earley comparison found (b).
"""

from pathlib import Path

import pytest
from lark import Lark, Token
from lark.exceptions import UnexpectedInput

GRAMMAR = (Path(__file__).parents[1] / "grammar.lark").read_text()



def lalr(start):
    return Lark(GRAMMAR, start=start, parser="lalr", propagate_positions=True)


def earley(start):
    return Lark(GRAMMAR, start=start, parser="earley", ambiguity="explicit")


BINARY = {"f_implies": "implies", "f_or": "or", "f_and": "and", "f_until": "U",
          "f_since": "S", "t_or_": "or", "t_and_": "and"}
UNARY = {"f_not": "not", "f_next": "X", "f_prev": "Y", "f_ev": "F", "f_glob": "G",
         "f_once": "O", "t_neg": "not"}


def shape(t):
    """Fully parenthesised rendering, so a precedence test asserts structure not success."""
    if isinstance(t, Token):
        return str(t)
    if t.data == "prop_atom":
        return str(t.children[0])
    if t.data in BINARY and len(t.children) == 2:
        return f"({shape(t.children[0])} {BINARY[t.data]} {shape(t.children[1])})"
    if t.data in UNARY:
        return f"({UNARY[t.data]} {shape(t.children[0])})"
    if t.data in ("compare", "t_sum_", "t_prod_") and len(t.children) == 3:
        return f"({shape(t.children[0])} {t.children[1]} {shape(t.children[2])})"
    if t.data in ("f_true", "f_false", "f_end"):
        return t.data[2:]
    if t.data in ("ref", "literal"):
        return str(t.children[0])
    return t.data + "(" + ",".join(shape(c) for c in t.children) + ")"


def test_lalr_builds_without_conflicts():
    lalr("policy")


def test_example_policy_parses(example_source):
    lalr("policy").parse(example_source)


def test_example_policy_is_unambiguous(example_source):
    assert "_ambig" not in earley("policy").parse(example_source).pretty()


TEMPORAL = [
    ("G A[] implies F B[]", "((G A) implies (F B))"),
    ("not X A[] and B[]", "((not (X A)) and B)"),
    ("A[] U B[] U C[]", "(A U (B U C))"),
    ("A[] and B[] or C[]", "((A and B) or C)"),
    ("A[] implies B[] implies C[]", "(A implies (B implies C))"),
    ("F A[] U B[]", "((F A) U B)"),
]

THEORY = [
    ("a or b and c", "(a or (b and c))"),
    ("x + 2 * n >= limit", "((x + (2 * n)) >= limit)"),
    ("a - b - c", "((a - b) - c)"),
    ("not x == 1", "(not (x == 1))"),          # `not` binds looser than comparison
    ("(a + b) > 0", "((a + b) > 0)"),
    ("(a > 0) and b", "((a > 0) and b)"),
]


@pytest.mark.parametrize("src,expected", TEMPORAL)
def test_temporal_precedence(src, expected):
    assert shape(lalr("formula").parse(src)) == expected


@pytest.mark.parametrize("src,expected", THEORY)
def test_theory_precedence(src, expected):
    assert shape(lalr("texpr").parse(src)) == expected


@pytest.mark.parametrize("start,src", [("formula", s) for s, _ in TEMPORAL]
                                      + [("texpr", s) for s, _ in THEORY])
def test_lalr_and_earley_agree(start, src):
    """The cross-check that found the NAME/keyword lexing ambiguity."""
    assert "_ambig" not in earley(start).parse(src).pretty()


@pytest.mark.parametrize("src", [
    "ch in [Wire, ACH]",
    "ch not in [Wire]",
    'p in re"/tmp/.*"',
    "x != 3",
    "x <= y",
])
def test_relations_and_membership_parse(src):
    lalr("texpr").parse(src)


@pytest.mark.parametrize("src", [
    "a < b < c",     # chaining must not silently succeed
    "a = b",         # single '=' is not equality
])
def test_rejected(src):
    with pytest.raises(UnexpectedInput):
        lalr("texpr").parse(src)
