"""The emitted wire contract, and the one property that makes it worth emitting."""

from __future__ import annotations

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.core.diagnostics import DiagnosticError
from src.core.sorts import BOOL, INT, REAL, STRING, Sort
from src.ingest import decode_event
from src.ingest.schema import (
    SCHEMA_URI,
    contracts,
    json_schema,
    local_fields,
    payload_fields,
    sort_schema,
    task_block,
)
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

jsonschema = pytest.importorskip("jsonschema")

POLICY_SRC = """
policy Wire {
  id : String
  sort Channel = { Wire, ACH, Internal }

  register amount : Real
  register path   : String
  register count  : Int
  register live   : Bool

  event Transfer[↓amount, ↓path](local limit : Real, local ch : Channel)
    well_formed amount > 0 and ch in [Wire, ACH]
  eventLabel Transfer[↓amount, ↓path] matches Transfer when true
  eventLabel BigTransfer[↓amount] matches Transfer when amount > limit

  event Tally[↓count, ↓live]()
    well_formed true
  eventLabel Tally[↓count, ↓live] matches Tally when true

  formula G(Transfer[↓amount, ↓path] implies F Tally[↓count, ↓live])
}
"""


@pytest.fixture(scope="module")
def policy():
    return check(parse_policy(POLICY_SRC))


def validates(schema, instance) -> bool:
    try:
        jsonschema.validate(instance, schema)
        return True
    except jsonschema.ValidationError:
        return False


def decodes(policy, instance) -> bool:
    try:
        decode_event(json.dumps(instance), policy)
        return True
    except DiagnosticError:
        return False


# --- the load-bearing property ----------------------------------------------------
#
# Random JSON almost never forms a valid event, so a strategy of arbitrary objects makes
# this property vacuously true (measured: 3000 examples, 0 acceptances). Generate *valid*
# events and mutate them instead, so both branches are actually exercised.

_WRONG_VALUES = [None, "text", True, 1.5, [], {}, "Swift"]


def _value_for(sort):
    if sort == BOOL:
        return st.booleans()
    if sort == INT:
        return st.integers(min_value=-50, max_value=50)
    if sort == REAL:
        return st.floats(min_value=-50, max_value=50, allow_nan=False,
                         allow_infinity=False)
    if sort == STRING:
        return st.sampled_from(["/a/1", "", "x y"])
    return st.sampled_from(list(sort.members))


@st.composite
def _valid_events(draw, policy):
    action = draw(st.sampled_from([*sorted(policy.event_table), "End"]))
    instance = {"id": draw(st.sampled_from(["t1", "slice-2"])), "action": action}
    for holder, fields in (("payload", payload_fields(policy, action)),
                           ("locals", local_fields(policy, action))):
        if fields or draw(st.booleans()):
            instance[holder] = {name: draw(_value_for(sort))
                                for name, sort in fields.items()}
    return instance


@st.composite
def _mutated_events(draw, policy):
    instance = draw(_valid_events(policy))
    holder = draw(st.sampled_from(["", "payload", "locals"]))
    target = instance if holder == "" else instance.get(holder)
    if not isinstance(target, dict) or not target:
        target = instance
    key = draw(st.sampled_from(sorted(target)))
    how = draw(st.sampled_from(["drop", "add", "retype", "reaction"]))
    if how == "drop":
        target.pop(key)
    elif how == "add":
        target[draw(st.sampled_from(["extra", "amount", "note"]))] = 1
    elif how == "retype":
        target[key] = draw(st.sampled_from(_WRONG_VALUES))
    else:
        instance["action"] = draw(st.sampled_from(["Transfer", "Tally", "End", "Nope"]))
    return instance


@settings(max_examples=300, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.data())
def test_a_valid_event_is_accepted_by_both(policy, data):
    """Non-vacuity: the generator's correct output must actually get through."""
    instance = data.draw(_valid_events(policy))
    assert validates(json_schema(policy), instance)
    assert decodes(policy, instance)


@settings(max_examples=600, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.data())
def test_the_schema_accepts_exactly_what_the_decoder_accepts(policy, data):
    """A contract the checker disagrees with sets the generator up to be rejected for
    following instructions. This is the property that makes emitting a schema worthwhile."""
    instance = data.draw(_mutated_events(policy))
    assert validates(json_schema(policy), instance) == decodes(policy, instance)


@pytest.mark.parametrize("instance", [
    {"id": "t", "action": "Tally", "payload": {"count": 3, "live": True}},
    {"id": "t", "action": "Tally", "payload": {"count": 3.0, "live": True}},
    {"id": "t", "action": "Transfer", "payload": {"amount": 1, "path": "/a"},
     "locals": {"limit": 0.5, "ch": "ACH"}},
])
def test_agreement_on_hand_picked_accepted_instances(policy, instance):
    assert validates(json_schema(policy), instance)
    assert decodes(policy, instance)


@pytest.mark.parametrize("instance", [
    {"id": "t", "action": "Tally", "payload": {"count": 3.5, "live": True}},   # not integral
    {"id": "t", "action": "Tally", "payload": {"count": 3}},                   # missing live
    {"id": "t", "action": "Tally", "payload": {"count": 3, "live": None}},     # null
    {"id": "t", "action": "Tally", "payload": {"count": 3, "live": True, "x": 1}},
    {"id": "t", "action": "Transfer", "payload": {"amount": 1, "path": "/a"},
     "locals": {"limit": 1, "ch": "Swift"}},                                   # bad enum
    {"id": "t", "action": "Nope", "payload": {}},                              # no such event
    {"action": "Tally", "payload": {"count": 1, "live": True}},                # no id
])
def test_agreement_on_hand_picked_rejected_instances(policy, instance):
    assert not validates(json_schema(policy), instance)
    assert not decodes(policy, instance)


# --- shape ------------------------------------------------------------------------


def test_sorts_map_to_json_types():
    assert sort_schema(BOOL) == {"type": "boolean"}
    assert sort_schema(INT) == {"type": "integer"}
    assert sort_schema(REAL) == {"type": "number"}
    assert sort_schema(STRING) == {"type": "string"}
    assert sort_schema(Sort("E", ("a", "b"))) == {"type": "string", "enum": ["a", "b"]}


def test_a_per_event_schema_pins_the_action(policy):
    schema = json_schema(policy, "Tally")
    assert schema["$schema"] == SCHEMA_URI
    assert schema["properties"]["action"] == {"const": "Tally"}
    assert schema["properties"]["payload"]["required"] == ["count", "live"]


def test_an_event_without_locals_need_not_send_them(policy):
    assert "locals" not in json_schema(policy, "Tally")["required"]
    assert "locals" in json_schema(policy, "Transfer")["required"]


def test_unknown_fields_are_closed_off_everywhere(policy):
    schema = json_schema(policy, "Transfer")
    assert schema["additionalProperties"] is False
    assert schema["properties"]["payload"]["additionalProperties"] is False
    assert schema["properties"]["locals"]["additionalProperties"] is False


def test_the_whole_policy_schema_is_a_choice_of_events(policy):
    schema = json_schema(policy)
    assert [b["properties"]["action"]["const"] for b in schema["oneOf"]] == \
        ["Tally", "Transfer", "End"]


def test_every_declared_event_is_covered(policy):
    assert {c.action for c in contracts(policy)} == set(policy.event_table)


# --- the task block ---------------------------------------------------------------


def test_the_task_block_states_what_the_schema_cannot(policy):
    """Well-formedness is arithmetic over several fields; JSON Schema cannot say it, so the
    prose must, in full and in policy syntax."""
    text = task_block(policy, source=POLICY_SRC)
    assert "amount > 0 and ch in [Wire, ACH]" in text
    assert "counts as `BigTransfer` when `amount > limit`" in text
    assert "policy Wire {" in text


def test_the_task_block_embeds_usable_schemas(policy):
    text = task_block(policy, ("Tally",))
    blocks = [b for b in text.split("```json") if b.strip()]
    payload = json.loads(blocks[-1].split("```")[0])
    assert payload["properties"]["action"] == {"const": "Tally"}
    assert validates(payload, {"id": "t", "action": "Tally",
                               "payload": {"count": 1, "live": False}})


def test_the_task_block_can_be_narrowed_to_the_events_a_task_allows(policy):
    text = task_block(policy, ("Tally",))
    assert "### Tally" in text
    assert "### Transfer" not in text


def test_the_envelope_rules_match_the_decoder(policy):
    text = task_block(policy, ())
    for field in ("'id'", "'action'", "'payload'", "'locals'"):
        assert field in text
