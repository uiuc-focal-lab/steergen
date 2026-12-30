"""The wire contract, derived from the policy and handed to the generator.

A task carries two things: the policy definition, and — per event it may emit — the JSON
shape of that event. The generator is then expected to produce a parsable object following
that shape, and `decode` is expected to accept it.

That expectation is only worth anything if the schema emitted here and the decoder in
`decode.py` accept **exactly** the same objects. They are written to one rule:

    json_schema(policy, action) accepts an object  <->  decode_event accepts it

and a differential test enumerates instances to keep it true. A contract the checker
disagrees with is worse than no contract: it sets the generator up to be rejected for
following instructions.

What is deliberately *not* in the JSON Schema: well-formedness. `amount > 0` is linear
arithmetic over several fields and JSON Schema cannot express it. Encoding only the fragment
that happens to fit — a regex on a single string field becomes `pattern`, the rest does not —
would make "the schema accepts it" mean different things for different policies. Well-formed
conditions are stated in the prose block instead, in policy syntax, where they are complete.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ..core.events import END_ACTION
from ..core.policy import PLAIN_SLICE_KEY, is_hidden
from ..core.ports import EXTEND
from ..core.sorts import BOOL, INT, REAL, STRING, Sort
from ..core.theory_pretty import render
from .decode import ENVELOPE, PolicyView

SCHEMA_URI = "https://json-schema.org/draft/2020-12/schema"


def sort_schema(sort: Sort) -> dict[str, Any]:
    """One declared sort -> its JSON Schema type.

    `Real` is `number`: JSON has one numeric type and the decoder reads the literal text as
    an exact `Decimal`. `Int` is `integer`, which in JSON Schema includes `5.0`; the decoder
    agrees.
    """
    if sort == BOOL:
        return {"type": "boolean"}
    if sort == INT:
        return {"type": "integer"}
    if sort == REAL:
        return {"type": "number"}
    if sort == STRING:
        return {"type": "string"}
    if sort.is_enum:
        return {"type": "string", "enum": list(sort.members)}
    raise ValueError(f"no JSON encoding for sort {sort}")


def _fields_schema(fields: dict[str, Sort]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,   # mirrors E_UNKNOWN_FIELD
        "required": sorted(fields),
        "properties": {name: sort_schema(sort) for name, sort in sorted(fields.items())},
    }


def id_schema(policy: PolicyView) -> dict[str, Any]:
    """The slice id: a string, or for a declared tuple id (`id : (...)`) an array with one
    item per component, in order."""
    key = getattr(policy, "slice_key", PLAIN_SLICE_KEY)
    if not key.is_tuple:
        return {**sort_schema(key.fields[0][1]),
                "description": "the slice this event belongs to"}
    return {"type": "array", "prefixItems": [sort_schema(sort) for _, sort in key.fields],
            "items": False, "minItems": len(key.fields), "maxItems": len(key.fields),
            "description": "the slice this event belongs to: id : " + key.describe()}


def payload_fields(policy: PolicyView, action: str) -> dict[str, Sort]:
    """The persistent fields a port reads: key `r` for a port `↓r`/`↑r` (open question 6),
    and key `L` for `+L` (M14)."""
    if action == END_ACTION:
        return {}
    sorts = policy.port_sorts
    schema = policy.event_table[action]
    return {port.register: sorts[port.register] for port in schema.signature.ports
            if port.register in sorts}


def local_fields(policy: PolicyView, action: str) -> dict[str, Sort]:
    if action == END_ACTION:
        return {}
    return dict(policy.event_table[action].locals)


def event_schema(policy: PolicyView, action: str, *, root: bool = True) -> dict[str, Any]:
    """The JSON Schema for one declared event."""
    payload, locals_ = payload_fields(policy, action), local_fields(policy, action)
    properties = {
        "id": id_schema(policy),
        "action": {"const": action},
        "payload": _fields_schema(payload),
        "locals": _fields_schema(locals_),
    }
    # A holder with no fields may be omitted, exactly as the decoder allows.
    required = ["id", "action"] + [
        name for name, fields in (("payload", payload), ("locals", locals_)) if fields]
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": properties,
    }
    if root:
        schema = {"$schema": SCHEMA_URI, "title": f"{action} event", **schema}
    return schema


def json_schema(policy: PolicyView, action: str | None = None) -> dict[str, Any]:
    """The schema for one event, or for any event the policy declares."""
    if action is not None:
        return event_schema(policy, action)
    # Every declared event, plus the local End that any slice may emit to finish itself.
    actions = [*sorted(policy.event_table), END_ACTION]
    return {
        "$schema": SCHEMA_URI,
        "title": "policy event",
        "oneOf": [event_schema(policy, a, root=False) for a in actions],
    }


# --- the text a task carries -------------------------------------------------------


@dataclass(frozen=True)
class EventContract:
    action: str
    payload: dict[str, Sort]
    locals: dict[str, Sort]
    well_formed: str          # policy syntax, complete
    labels: tuple[tuple[str, str], ...]   # (label name, condition in policy syntax)
    schema: dict[str, Any]


def contracts(policy: PolicyView,
              actions: tuple[str, ...] | None = None) -> tuple[EventContract, ...]:
    chosen = tuple(sorted(policy.event_table)) if actions is None else actions
    out = []
    for action in chosen:
        schema = policy.event_table[action]
        labels = tuple((label.name, render(label.when))
                       for label in getattr(policy, "labels_of", lambda _: ())(action)
                       if not is_hidden(label.name))
        out.append(EventContract(
            action=action,
            payload=payload_fields(policy, action),
            locals=local_fields(policy, action),
            well_formed=render(schema.well_formed),
            labels=labels,
            schema=event_schema(policy, action),
        ))
    return tuple(out)


_ENVELOPE_RULES = f"""Emit one JSON object per event, and nothing else — no prose around it,
no code fence, no comments, no trailing commas. The envelope has exactly these fields:
{', '.join(repr(f) for f in ENVELOPE)}. "payload" carries the stored fields the policy reads;
"locals" carries values used only to decide whether the event is allowed. A field that is not
listed for the action is rejected, not ignored, and there is no null: omit the whole event
instead.

Conditions may read `id`, the id of the event's own sequence.

To finish one sequence, emit {{"id": "<that id>", "action": "{END_ACTION}"}}. It is accepted
only when that sequence has nothing left outstanding. The id may then be used again: its next
event starts a new sequence from scratch, with nothing stored from the one that ended."""


def task_block(policy: PolicyView, actions: tuple[str, ...] | None = None, *,
               source: str | None = None, include_schema: bool = True) -> str:
    """The wire contract as text, for a task prompt.

    `source` is the policy definition to show alongside; pass the original text so the
    generator sees what the author wrote.
    """
    parts: list[str] = []
    if source is not None:
        parts.append("## Policy\n\n```\n" + source.strip() + "\n```")
    parts.append("## Event format\n\n" + _ENVELOPE_RULES)

    for contract in contracts(policy, actions):
        lines = [f"### {contract.action}", ""]
        lines.append(_fields_prose("payload", contract.payload))
        lines.append(_fields_prose("locals", contract.locals))
        lines += _list_prose(policy, contract.action)
        if contract.well_formed != "true":
            lines.append(f"- allowed only when: `{contract.well_formed}`")
        for name, when in contract.labels:
            suffix = "" if when == "true" else f" when `{when}`"
            lines.append(f"- counts as `{name}`{suffix}")
        if include_schema:
            lines += ["", "```json", json.dumps(contract.schema, indent=2), "```"]
        parts.append("\n".join(lines))

    return "\n\n".join(parts) + "\n"


def _list_prose(policy: PolicyView, action: str) -> list[str]:
    """One line per `+L` port of `action` (M14); none for a policy without lists."""
    lists = getattr(policy, "list_table", {})
    if not lists:
        return []
    out = []
    for port in policy.event_table[action].signature.ports:
        if port.mode == EXTEND:
            _, capacity = lists[port.register]
            if policy.is_set(port.register):
                out.append(f"- adds `payload.{port.register}` to the set `{port.register}`, "
                           f"kept for the rest of this sequence: at most {capacity} distinct "
                           "values, and a new value once it is full is rejected")
                continue
            out.append(f"- adds `payload.{port.register}` to the list `{port.register}`, kept "
                       f"for the rest of this sequence: at most {capacity} values, each "
                       "event adding one (a repeated value too), and an event adding to a "
                       "full list is rejected")
    return out


def _fields_prose(label: str, fields: dict[str, Sort]) -> str:
    if not fields:
        return f"- `{label}`: none"
    shown = ", ".join(f"`{name}` : {_sort_prose(sort)}" for name, sort in fields.items())
    return f"- `{label}`: {shown}"


def _sort_prose(sort: Sort) -> str:
    if sort.is_enum:
        return f"{sort} (one of {', '.join(sort.members)})"
    return str(sort)
