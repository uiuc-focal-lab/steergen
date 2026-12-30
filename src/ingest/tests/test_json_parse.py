"""The JSON layer: strict grammar, offset-preserving repairs, spans."""

from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from lark.exceptions import UnexpectedInput

from src.core.diagnostics import (
    E_DUPLICATE_KEY,
    E_JSON_DEPTH,
    E_JSON_SYNTAX,
    W_JSON_COMMENT,
    W_JSON_FENCE,
    W_JSON_PY_LITERAL,
    W_JSON_TRAILING_COMMA,
    DiagnosticError,
)
from src.ingest.json_parse import (
    MAX_DEPTH,
    JArray,
    JBool,
    JNull,
    JNumber,
    JObject,
    JString,
    lark_parser,
    parse,
    repair,
    unescape,
)


def codes(exc: DiagnosticError) -> tuple[str, ...]:
    return exc.codes


# --- the grammar itself ----------------------------------------------------------


def test_lalr_and_earley_agree_and_earley_is_unambiguous():
    """The §3.2 cross-check, applied to the second grammar in the repo."""
    earley = lark_parser("earley")
    for text in ['{}', '[]', '{"a": 1}', '"s"', '1', 'true', 'null',
                 '{"a": [1, 2.5, -3e4, {"b": null}]}']:
        lalr_tree = lark_parser("lalr").parse(text)
        earley_tree = earley.parse(text)
        assert "_ambig" not in str(earley_tree), text
        assert str(lalr_tree) == str(earley_tree), text


@pytest.mark.parametrize("text", [
    '{"a": 1,}',      # trailing comma
    "{'a': 1}",       # single quotes
    '{a: 1}',         # unquoted key
    '{"a": 01}',      # leading zero
    '{"a": .5}',      # bare fraction
    '{"a": +1}',      # explicit plus
    '{"a": NaN}',     # not JSON
    '// c\n{}',       # comment
    '{"a": 1}{"b": 2}',
])
def test_grammar_is_strict_json(text):
    """The grammar itself accepts no dialect; laxity is the repair pass's job alone."""
    with pytest.raises(UnexpectedInput):
        lark_parser("lalr").parse(text)


# --- repairs ---------------------------------------------------------------------


def test_repair_preserves_every_offset():
    """Spans must point into what the model wrote, so repairs may not move characters."""
    raw = 'prefix\n```json\n{"a": 1, /* note */ }\n```\ntrailing'
    out = repair(raw)
    assert len(out.text) == len(raw)
    assert out.text.count("\n") == raw.count("\n")


def test_repair_handles_the_usual_model_output():
    raw = ('Sure!\n```json\n{\n  // pick one\n  "a": True,\n  "b": [1, 2,],\n}\n```\nDone.')
    value, repairs = parse(raw)
    assert {d.code for d in repairs} == {
        W_JSON_FENCE, W_JSON_COMMENT, W_JSON_PY_LITERAL, W_JSON_TRAILING_COMMA}
    assert value.get("a") == JBool(True, value.get("a").span)
    assert isinstance(value.get("b"), JArray)


def test_repairs_are_reported_not_swallowed():
    """A silently tolerated dialect is one the generator never stops emitting."""
    _, repairs = parse('{"a": 1,}')
    assert [d.code for d in repairs] == [W_JSON_TRAILING_COMMA]
    assert repairs[0].span.line == 1


def test_repairs_can_be_switched_off():
    with pytest.raises(DiagnosticError) as exc:
        parse('{"a": 1,}', allow_repairs=False)
    assert codes(exc.value) == (E_JSON_SYNTAX,)


def test_repair_is_string_aware():
    """A comma, a slash pair or a Python word inside a string literal is data."""
    value, repairs = parse('{"a": "x // y", "b": "True", "c": "1,"}')
    assert repairs == ()
    assert value.get("a").value == "x // y"
    assert value.get("b").value == "True"
    assert value.get("c").value == "1,"


def test_prose_without_a_fence_is_an_error_not_a_guess():
    """Hunting for a brace inside prose is how a monitor reads half an event."""
    with pytest.raises(DiagnosticError) as exc:
        parse('Sure, here is the event: {"id": "a"}')
    assert codes(exc.value) == (E_JSON_SYNTAX,)


def test_single_quotes_are_not_repaired():
    """Rewriting quote characters interacts with escapes; it is left to the model."""
    with pytest.raises(DiagnosticError):
        parse("{'a': 1}")


# --- structure and spans ---------------------------------------------------------


def test_spans_point_at_the_original_text():
    raw = '{\n  "amount": 5000.25\n}'
    value, _ = parse(raw)
    assert value.key_span("amount").line == 2
    assert value.key_span("amount").column == 3
    assert value.get("amount").span.column == 13


def test_spans_survive_repairs():
    raw = '```json\n{\n  "amount": 5000.25,\n}\n```'
    value, _ = parse(raw)
    assert value.key_span("amount").line == 3
    assert value.key_span("amount").column == 3


def test_duplicate_keys_are_rejected():
    """json.loads keeps the last; readers disagree, so a duplicate is a different event."""
    with pytest.raises(DiagnosticError) as exc:
        parse('{"a": 1, "a": 2}')
    assert codes(exc.value) == (E_DUPLICATE_KEY,)


def test_numbers_keep_their_literal_text():
    """Decimal(text) is exact; float(text) is not, and register equality is exact."""
    value, _ = parse('{"a": 0.1, "b": 12345678901234567890.5}')
    assert value.get("a") == JNumber("0.1", value.get("a").span)
    assert value.get("b").text == "12345678901234567890.5"


def test_depth_is_bounded():
    deep = "[" * (MAX_DEPTH + 5) + "]" * (MAX_DEPTH + 5)
    with pytest.raises(DiagnosticError) as exc:
        parse(deep)
    assert codes(exc.value) == (E_JSON_DEPTH,)


def test_empty_containers():
    value, _ = parse('{"a": {}, "b": []}')
    assert value.get("a") == JObject((), value.get("a").span)
    assert value.get("b") == JArray((), value.get("b").span)


def test_null_is_a_value_at_this_layer():
    value, _ = parse('{"a": null}')
    assert isinstance(value.get("a"), JNull)


def test_missing_key_is_none_not_an_error():
    value, _ = parse('{"a": 1}')
    assert value.get("zzz") is None
    assert value.keys == ("a",)


# --- escapes ---------------------------------------------------------------------


@pytest.mark.parametrize("literal,expected", [
    (r'"plain"', "plain"),
    (r'"a\"b"', 'a"b'),
    (r'"a\\b"', "a\\b"),
    (r'"a\/b"', "a/b"),
    (r'"\b\f\n\r\t"', "\b\f\n\r\t"),
    (r'"é"', "é"),
    (r'"😀"', "\U0001f600"),   # surrogate pair
])
def test_unescape_matches_json_module(literal, expected):
    assert unescape(literal) == expected
    assert unescape(literal) == json.loads(literal)


# --- differential against the stdlib ---------------------------------------------

_json_values = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(min_value=-10**6, max_value=10**6),
              st.text(max_size=8)),
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(min_size=1, max_size=6), children, max_size=4)),
    max_leaves=12)


@given(_json_values)
def test_agrees_with_the_stdlib_on_well_formed_json(value):
    """Where `json` is right we must match it; we differ only where we chose to."""
    text = json.dumps(value)
    parsed, repairs = parse(text)
    assert repairs == ()
    assert _to_python(parsed) == value


def _to_python(node):
    if isinstance(node, JObject):
        return {k.value: _to_python(v) for k, v in node.entries}
    if isinstance(node, JArray):
        return [_to_python(i) for i in node.items]
    if isinstance(node, JString):
        return node.value
    if isinstance(node, JBool):
        return node.value
    if isinstance(node, JNull):
        return None
    return int(node.text) if "." not in node.text and "e" not in node.text.lower() \
        else float(node.text)
