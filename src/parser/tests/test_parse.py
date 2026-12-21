"""M1: parsing, spans, diagnostics, and the pretty-printer round trip."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from src.core.diagnostics import (
    E_PARSE,
    E_USE_DOUBLE_EQUALS,
    DiagnosticError,
)
from src.parser import ast as A
from src.parser import pretty
from src.parser.parse import parse, parse_expression, parse_formula

# --- declarations ----------------------------------------------------------------


def test_every_declaration_kind_parses(example_source):
    policy = parse(example_source, "example.pol")
    assert policy.name == "ConfirmHighTransfer"
    assert len(policy.of_type(A.SortDecl)) == 2
    assert len(policy.of_type(A.RegisterDecl)) == 2
    assert len(policy.of_type(A.EventDecl)) == 2
    assert len(policy.of_type(A.EventLabelDecl)) == 3


def test_goal_declaration_parses():
    policy = parse(
        'policy P { id : String event E[]() well_formed true '
        'eventLabel L[] matches E when true '
        'goal Soon(k : Int) formula F L[] formula true }'
    )
    goals = policy.of_type(A.GoalDecl)
    assert len(goals) == 1 and goals[0].name == "Soon"
    assert goals[0].params[0].sort_name == "Int"


def test_enum_and_alias_sorts_are_distinguished():
    policy = parse("policy P { id : String sort M = Real sort C = { A, B } formula true }")
    alias, enum = policy.of_type(A.SortDecl)
    assert alias.alias_of == "Real" and alias.members == ()
    assert enum.members == ("A", "B") and enum.alias_of is None


def _local_pairs(policy):
    return [(d.name, d.sort_name) for d in policy.of_type(A.EventDecl)[0].locals]


def test_local_keyword_is_optional_and_normalised():
    """The spans differ (the keyword is longer); nothing else may."""
    with_kw = parse("policy P { id : String event E[](local x : Int) well_formed true "
                    "formula true }")
    without = parse("policy P { id : String event E[](x : Int) well_formed true formula true }")
    assert _local_pairs(with_kw) == _local_pairs(without) == [("x", "Int")]


def _port_pairs(policy):
    return [(p.mode, p.register) for p in policy.of_type(A.EventDecl)[0].ports]


@pytest.mark.parametrize("ascii_form,unicode_form,mode", [
    ("bind r", "↓r", A.BIND),
    ("use r", "↑r", A.USE),
])
def test_ascii_port_aliases_normalise_to_the_same_ast(ascii_form, unicode_form, mode):
    """Only the spans may differ: `bind r` is longer than the arrow it abbreviates."""
    template = ("policy P {{ id : String register r : Int event E[{}]() well_formed true "
                "formula true }}")
    assert _port_pairs(parse(template.format(ascii_form))) == [(mode, "r")]
    assert _port_pairs(parse(template.format(unicode_form))) == [(mode, "r")]


# --- spans -----------------------------------------------------------------------


def test_spans_are_recorded_with_the_right_filename_and_line(example_source):
    policy = parse(example_source, "example.pol")
    register = policy.of_type(A.RegisterDecl)[0]
    assert register.span.filename == "example.pol"
    assert register.span.line == 7  # `register amount : Money` (after `id : String`)
    assert register.span.column == 3


def test_port_spans_point_at_the_port():
    policy = parse("policy P { id : String register r : Int event E[↓r]() well_formed true "
                   "formula true }")
    port = policy.of_type(A.EventDecl)[0].ports[0]
    source = ("policy P { id : String register r : Int event E[\u2193r]() well_formed true "
              "formula true }")
    assert port.span.line == 1
    assert source[port.span.column - 1] == "\u2193"


# --- diagnostics -------------------------------------------------------------------


def test_single_equals_is_diagnosed_specifically():
    with pytest.raises(DiagnosticError) as excinfo:
        parse("policy P { id : String event E[]() well_formed a = b formula true }")
    assert excinfo.value.codes == (E_USE_DOUBLE_EQUALS,)
    assert "==" in excinfo.value.diagnostics[0].notes[0]


@pytest.mark.parametrize("source", [
    "policy P { id : String formula }",                       # missing formula body
    "policy P { id : String register r Int formula true }",   # missing colon
    "policy P { id : String event E[]( well_formed true formula true }",  # unclosed paren
    "policy { formula true }",                    # missing name
])
def test_malformed_input_is_a_located_parse_error(source):
    with pytest.raises(DiagnosticError) as excinfo:
        parse(source)
    assert excinfo.value.codes == (E_PARSE,)
    assert excinfo.value.diagnostics[0].span.line >= 1


def test_diagnostic_renders_with_position():
    with pytest.raises(DiagnosticError) as excinfo:
        parse("policy P { id : String\n  register r Int\n  formula true\n}", "p.pol")
    rendered = excinfo.value.diagnostics[0].render()
    assert rendered.startswith("p.pol:2:")


def test_parsing_does_no_semantic_work():
    """Unknown names and sorts are the type checker's business, not the parser's."""
    parse("policy P { id : String register r : NoSuchSort event E[↓r]() "
          "well_formed nonexistent > 1 formula Unknown[] }")


# --- theory expressions -------------------------------------------------------------


@pytest.mark.parametrize("source,node", [
    ("x <= 1", A.SCompare),
    ("x in [A, B]", A.SMember),
    ('x in re"a+"', A.SMember),
    ("x not in [A]", A.SMember),
    ("not x", A.SNot),
    ("x and y", A.SAnd),
    ("x or y", A.SOr),
    ("x + 1", A.SArith),
    ("-x", A.SSign),
    ("x", A.SRef),
    ("1", A.SInt),
    ("1.5", A.SDecimal),
    ('"s"', A.SString),
])
def test_expression_productions(source, node):
    assert isinstance(parse_expression(source), node)


@pytest.mark.parametrize("op", ["<=", ">=", "==", "!=", "<", ">"])
def test_every_relation_parses(op):
    expr = parse_expression(f"x {op} y")
    assert isinstance(expr, A.SCompare) and expr.op == op


def test_negated_membership_sets_the_flag():
    assert parse_expression("x not in [A]").negated is True
    assert parse_expression("x in [A]").negated is False


def test_regex_literal_keeps_its_escapes():
    expr = parse_expression(r'p in re"/a\d+/"')
    assert expr.collection.pattern == r"/a\d+/"


def test_string_literal_is_unescaped():
    assert parse_expression(r'"a\"b\n"').value == 'a"b\n'


# --- round trip ---------------------------------------------------------------------


def test_pretty_round_trips_the_example(example_source):
    once = pretty.policy(parse(example_source))
    assert pretty.policy(parse(once)) == once


ATOMS = st.sampled_from(["x", "y", "1", "2"])


@st.composite
def terms(draw, depth=2):
    """Arithmetic only: comparisons do not chain, so a term never holds one."""
    if depth == 0:
        return draw(ATOMS)
    if draw(st.booleans()):
        return draw(ATOMS)
    op = draw(st.sampled_from(["+", "-", "*"]))
    left, right = draw(terms(depth - 1)), draw(terms(depth - 1))
    return f"({left} {op} {right})"


@st.composite
def expressions(draw, depth=3):
    """A Bool-sorted expression: comparisons combined with not/and/or."""
    if depth == 0:
        op = draw(st.sampled_from(["<", "<=", "==", "!=", ">", ">="]))
        return f"{draw(terms())} {op} {draw(terms())}"
    kind = draw(st.sampled_from(["cmp", "and", "or", "not"]))
    if kind == "cmp":
        op = draw(st.sampled_from(["<", "<=", "==", "!=", ">", ">="]))
        return f"{draw(terms())} {op} {draw(terms())}"
    if kind == "not":
        return f"not ({draw(expressions(depth - 1))})"
    return f"({draw(expressions(depth - 1))}) {kind} ({draw(expressions(depth - 1))})"


@given(expressions())
@settings(max_examples=150, deadline=None)
def test_expression_round_trip(source):
    """pretty is fully parenthesised, so re-parsing must be a fixed point."""
    once = pretty.expr(parse_expression(source))
    assert pretty.expr(parse_expression(once)) == once


FORMULA_ATOMS = st.sampled_from(["A[]", "B[]", "true", "false", "End"])


@st.composite
def formulas(draw, depth=3):
    if depth == 0:
        return draw(FORMULA_ATOMS)
    kind = draw(st.sampled_from(["unary", "binary", "atom"]))
    if kind == "atom":
        return draw(FORMULA_ATOMS)
    if kind == "unary":
        op = draw(st.sampled_from(["not", "X", "Y", "F", "G", "O"]))
        return f"{op} ({draw(formulas(depth - 1))})"
    op = draw(st.sampled_from(["and", "or", "implies", "U", "S"]))
    return f"({draw(formulas(depth - 1))}) {op} ({draw(formulas(depth - 1))})"


@given(formulas())
@settings(max_examples=150, deadline=None)
def test_formula_round_trip(source):
    once = pretty.formula(parse_formula(source))
    assert pretty.formula(parse_formula(once)) == once
