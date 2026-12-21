"""Schema-directed decoding: JSON tree -> typed `RawEvent`."""

from __future__ import annotations

from decimal import Decimal

import pytest

from src.core.diagnostics import (
    E_MISSING_FIELD,
    E_NOT_AN_OBJECT,
    E_NULL_VALUE,
    E_NUMBER_FORMAT,
    E_SORT_MISMATCH,
    E_UNKNOWN_ACTION,
    E_UNKNOWN_ENUM_MEMBER,
    E_UNKNOWN_FIELD,
    DiagnosticError,
)
from src.core.events import RawEvent
from src.ingest import decode_event, decode_events
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

POLICY_SRC = """
policy Wire {
  id : String
  sort Channel = { Wire, ACH, Internal }

  register amount : Real
  register path   : String
  register count  : Int
  register live   : Bool

  event Transfer[↓amount, ↓path](local limit : Real, local ch : Channel)
    well_formed amount > 0
  eventLabel Transfer[↓amount, ↓path] matches Transfer when true

  event Tally[↓count, ↓live]()
    well_formed true
  eventLabel Tally[↓count, ↓live] matches Tally when true

  formula G(Transfer[↓amount, ↓path] implies F Tally[↓count, ↓live])
}
"""


@pytest.fixture(scope="module")
def policy():
    return check(parse_policy(POLICY_SRC))


def ok(policy, text) -> RawEvent:
    return decode_event(text, policy)


def codes_of(policy, text) -> tuple[str, ...]:
    with pytest.raises(DiagnosticError) as exc:
        decode_event(text, policy)
    return exc.value.codes


TRANSFER = ('{"id": "t1", "action": "Transfer", '
            '"payload": {"amount": 100.5, "path": "/a/1"}, '
            '"locals": {"limit": 10, "ch": "Wire"}}')


# --- the happy path ---------------------------------------------------------------


def test_decodes_an_event(policy):
    event = ok(policy, TRANSFER)
    assert event.slice_id == "t1"
    assert event.action == "Transfer"
    assert event.payload == {"amount": Decimal("100.5"), "path": "/a/1"}
    assert event.locals == {"limit": Decimal("10"), "ch": "Wire"}


def test_a_raw_event_is_immutable(policy):
    event = ok(policy, TRANSFER)
    with pytest.raises(TypeError):
        event.payload["amount"] = 1
    with pytest.raises(AttributeError):
        event.action = "Tally"


def test_ports_name_the_payload_fields(policy):
    """v1 rule (plan §3.1, open question 6): a port `↓r` reads the field named `r`."""
    assert set(ok(policy, TRANSFER).payload) == {"amount", "path"}


def test_a_top_level_array_decodes_to_several_events(policy):
    text = f"[{TRANSFER}, {TRANSFER}]"
    decoded = decode_events(text, policy)
    assert len(decoded.events) == 2


def test_locals_may_be_omitted_when_none_are_declared(policy):
    event = ok(policy, '{"id": "t", "action": "Tally", '
                       '"payload": {"count": 3, "live": true}}')
    assert event.locals == {}
    assert event.payload == {"count": 3, "live": True}


def test_repairs_reach_the_caller(policy):
    decoded = decode_events(f"```json\n{TRANSFER}\n```", policy)
    assert len(decoded.events) == 1
    assert [d.code for d in decoded.repairs] == ["W_JSON_FENCE"]


# --- sorts decide, not JSON shape -------------------------------------------------


def test_an_integer_literal_becomes_Real_for_a_Real_register(policy):
    """JSON has one number type; the declared sort decides, not how the model wrote it."""
    event = ok(policy, '{"id": "t", "action": "Transfer", '
                       '"payload": {"amount": 100, "path": "/a"}, '
                       '"locals": {"limit": 10, "ch": "ACH"}}')
    assert event.payload["amount"] == Decimal(100)
    assert isinstance(event.payload["amount"], Decimal)


def test_Real_is_exact_and_never_goes_through_float(policy):
    """0.1 + 0.2 != 0.3 in binary floating point, and register equality is exact."""
    event = ok(policy, '{"id": "t", "action": "Transfer", '
                       '"payload": {"amount": 0.1, "path": "/a"}, '
                       '"locals": {"limit": 0.2, "ch": "ACH"}}')
    assert event.payload["amount"] + event.locals["limit"] == Decimal("0.3")


def test_Int_accepts_an_integral_literal_however_it_is_written(policy):
    """JSON Schema calls 3.0 an integer, and the emitted schema is a contract we gave the
    generator, so the decoder must not be stricter than it."""
    for written in ("3", "3.0", "3e0", "30e-1"):
        event = ok(policy, '{"id": "t", "action": "Tally", '
                           f'"payload": {{"count": {written}, "live": true}}}}')
        assert event.payload["count"] == 3
        assert isinstance(event.payload["count"], int)


def test_Int_rejects_a_non_integral_value(policy):
    assert codes_of(policy, '{"id": "t", "action": "Tally", '
                            '"payload": {"count": 3.5, "live": true}}') == (E_NUMBER_FORMAT,)


def test_Bool_is_a_json_boolean_not_a_number_or_string(policy):
    for written in ('1', '"true"'):
        assert codes_of(policy, '{"id": "t", "action": "Tally", '
                                f'"payload": {{"count": 1, "live": {written}}}}}'
                        ) == (E_SORT_MISMATCH,)


def test_an_enum_constant_is_a_string_checked_against_its_members(policy):
    assert codes_of(policy, '{"id": "t", "action": "Transfer", '
                            '"payload": {"amount": 1, "path": "/a"}, '
                            '"locals": {"limit": 1, "ch": "Swift"}}'
                    ) == (E_UNKNOWN_ENUM_MEMBER,)


def test_a_string_register_does_not_accept_a_number(policy):
    assert codes_of(policy, '{"id": "t", "action": "Transfer", '
                            '"payload": {"amount": 1, "path": 7}, '
                            '"locals": {"limit": 1, "ch": "Wire"}}') == (E_SORT_MISMATCH,)


# --- failures ---------------------------------------------------------------------


def test_an_unknown_action_is_named_with_a_suggestion(policy):
    with pytest.raises(DiagnosticError) as exc:
        decode_event('{"id": "t", "action": "Transfr", "payload": {}}', policy)
    assert exc.value.codes == (E_UNKNOWN_ACTION,)
    assert "did you mean 'Transfer'?" in exc.value.diagnostics[0].notes


def test_an_unknown_field_is_an_error_not_ignored(policy):
    """A silently dropped field is a silently different event."""
    assert E_UNKNOWN_FIELD in codes_of(
        policy, '{"id": "t", "action": "Tally", '
                '"payload": {"count": 1, "live": true, "extra": 9}}')


def test_an_unknown_envelope_field_is_an_error(policy):
    assert E_UNKNOWN_FIELD in codes_of(
        policy, '{"id": "t", "action": "Tally", "reason": "because", '
                '"payload": {"count": 1, "live": true}}')


def test_a_missing_payload_field_is_an_error(policy):
    assert E_MISSING_FIELD in codes_of(
        policy, '{"id": "t", "action": "Tally", "payload": {"count": 1}}')


def test_null_is_not_a_value_of_any_sort(policy):
    assert codes_of(policy, '{"id": "t", "action": "Tally", '
                            '"payload": {"count": null, "live": true}}') == (E_NULL_VALUE,)


def test_missing_envelope_fields_are_named(policy):
    assert set(codes_of(policy, '{"payload": {}}')) == {E_MISSING_FIELD}


def test_a_bare_scalar_is_not_an_event(policy):
    assert codes_of(policy, '42') == (E_NOT_AN_OBJECT,)


def test_every_field_problem_is_reported_in_one_pass(policy):
    """One round trip per wrong field is one round trip too many."""
    codes = codes_of(policy, '{"id": "t", "action": "Transfer", '
                             '"payload": {"amount": "lots", "pathh": "/a"}, '
                             '"locals": {"limit": null, "ch": "Swift"}}')
    assert set(codes) == {E_UNKNOWN_FIELD, E_SORT_MISMATCH, E_MISSING_FIELD,
                          E_NULL_VALUE, E_UNKNOWN_ENUM_MEMBER}


def test_diagnostics_carry_a_span_into_the_models_own_text(policy):
    """This is the whole reason the layer has a grammar instead of calling json.loads."""
    text = ('{\n  "id": "t",\n  "action": "Tally",\n'
            '  "payload": {"count": 1, "live": "yes"}\n}')
    with pytest.raises(DiagnosticError) as exc:
        decode_event(text, policy)
    span = exc.value.diagnostics[0].span
    assert span.line == 4
    assert text.splitlines()[span.line - 1][span.column - 1:].startswith('"yes"')
