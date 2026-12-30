"""A JSON tree -> a typed `RawEvent`, directed by the policy's own schemas.

The decode is *schema-directed*, not structural: what a field means is decided by the sort
the policy declared for it, never by how the model happened to write it. `5000` is an `Int`
or a `Real` depending on the register, `"Wire"` is an enum constant or a plain string
depending on the port, and neither is guessed from the JSON.

Every failure is a diagnostic with a span into the model's own output, and the pass collects
all of them before raising. That is deliberate: the caller's next move is usually to hand the
list back to the generator, and a model that is told about one wrong field at a time takes
one round trip per field.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Protocol

from ..core.diagnostics import (
    E_MISSING_FIELD,
    E_NOT_AN_OBJECT,
    E_NULL_VALUE,
    E_NUMBER_FORMAT,
    E_SORT_MISMATCH,
    E_UNKNOWN_ACTION,
    E_UNKNOWN_ENUM_MEMBER,
    E_UNKNOWN_FIELD,
    Diagnostic,
    DiagnosticCollector,
    DiagnosticError,
    Span,
)
from ..core.events import END_ACTION, RawEvent, SliceId, Value
from ..core.policy import PLAIN_SLICE_KEY
from ..core.sorts import BOOL, INT, REAL, STRING, Sort
from .json_parse import JArray, JBool, JNull, JNumber, JObject, JString, JValue, parse


class _Schema(Protocol):
    """What decoding needs of an event declaration: its name and its port registers."""

    name: str

    @property
    def signature(self): ...


class PolicyView(Protocol):
    """The slice of a policy that decoding reads.

    A structural type, not `CheckedPolicy`, so `ingest` stays on the runtime side of the
    artifact boundary (§6.4): the compiled artifact will carry a schema table satisfying
    this, and nothing here has to import the policy compiler to run.
    """

    @property
    def event_table(self) -> dict[str, _Schema]: ...

    @property
    def register_sorts(self) -> dict[str, Sort]: ...

    @property
    def port_sorts(self) -> dict[str, Sort]: ...

#: The envelope the generator is expected to emit. `payload` and `locals` default to empty.
ENVELOPE = ("id", "action", "payload", "locals")
_REQUIRED = ("id", "action")


@dataclass(frozen=True)
class Decoded:
    events: tuple[RawEvent, ...]
    repairs: tuple[Diagnostic, ...]


def decode_event(text: str, policy: PolicyView, *, filename: str = "<llm>",
                 allow_repairs: bool = True) -> RawEvent:
    """Decode exactly one event. Raises `DiagnosticError` listing every problem found."""
    decoded = decode_events(text, policy, filename=filename, allow_repairs=allow_repairs)
    if len(decoded.events) != 1:
        raise DiagnosticError((Diagnostic(
            E_NOT_AN_OBJECT, f"expected one event, found {len(decoded.events)}",
            Span.unknown(filename)),))
    return decoded.events[0]


def decode_events(text: str, policy: PolicyView, *, filename: str = "<llm>",
                  allow_repairs: bool = True) -> Decoded:
    """Decode one event object, or a top-level array of them."""
    tree, repairs = parse(text, filename=filename, allow_repairs=allow_repairs)
    diag = DiagnosticCollector()
    if isinstance(tree, JArray):
        nodes = tree.items
    elif isinstance(tree, JObject):
        nodes = (tree,)
    else:
        raise DiagnosticError((Diagnostic(
            E_NOT_AN_OBJECT, "an event must be a JSON object", tree.span,
            ('expected {"id": ..., "action": ..., "payload": {...}, "locals": {...}}',)),))

    events = []
    for node in nodes:
        event = _decode_one(node, policy, diag, filename)
        if event is not None:
            events.append(event)
    diag.raise_if_any()
    return Decoded(tuple(events), repairs)


def _decode_one(node: JValue, policy: PolicyView, diag: DiagnosticCollector,
                filename: str) -> RawEvent | None:
    if not isinstance(node, JObject):
        diag.add(E_NOT_AN_OBJECT, "an event must be a JSON object", node.span)
        return None

    for field in _REQUIRED:
        if node.get(field) is None:
            diag.add(E_MISSING_FIELD, f"event is missing {field!r}", node.span,
                     f"the envelope is {{{', '.join(repr(f) for f in ENVELOPE)}}}")
    _reject_unknown(node, ENVELOPE, "envelope", diag)

    slice_id = _slice_id(node.get("id"), policy, diag)
    action = _plain_string(node.get("action"), "action", diag)
    if slice_id is None or action is None:
        return None

    if action == END_ACTION:
        # A local End: same envelope, no fields. Decoded like an event with no ports and no
        # locals, so an End that carries a payload is rejected exactly as any stray field is.
        payload_sorts, local_sorts = {}, {}
    else:
        schema = policy.event_table.get(action)
        if schema is None:
            diag.add(E_UNKNOWN_ACTION, f"no event named {action!r} is declared",
                     node.key_span("action"),
                     *_suggest(action, sorted([*policy.event_table, END_ACTION])))
            return None
        payload_sorts, local_sorts = _payload_sorts(schema, policy), dict(schema.locals)

    payload = _decode_fields(node, "payload", payload_sorts, diag, filename)
    locals_ = _decode_fields(node, "locals", local_sorts, diag, filename)
    if payload is None or locals_ is None:
        return None
    return RawEvent(slice_id, action, payload, locals_, node.span,
                    _field_spans(node, payload, locals_))


def _field_spans(node: JObject, payload: dict[str, Value],
                 locals_: dict[str, Value]) -> dict[str, Span]:
    """Remember where each field was written, so a later stage can still point at it."""
    spans: dict[str, Span] = {}
    for holder, fields in (("payload", payload), ("locals", locals_)):
        container = node.get(holder)
        if not isinstance(container, JObject):
            continue
        for name in fields:
            value = container.get(name)
            if value is not None:
                spans[f"{holder}.{name}"] = value.span
    return spans


def _payload_sorts(schema: _Schema, policy: PolicyView) -> dict[str, Sort]:
    """A port `↓r`/`↑r` reads the persistent-payload field named `r` (plan §3.1, OQ6), and
    `+L` the field named `L`, of the list's element sort (M14)."""
    sorts = policy.port_sorts
    return {port.register: sorts[port.register] for port in schema.signature.ports
            if port.register in sorts}


def _decode_fields(node: JObject, field: str, expected: dict[str, Sort],
                   diag: DiagnosticCollector, filename: str) -> dict[str, Value] | None:
    holder = node.get(field)
    if holder is None:
        holder = JObject((), node.span)
    if not isinstance(holder, JObject):
        diag.add(E_NOT_AN_OBJECT, f"{field!r} must be a JSON object", holder.span)
        return None

    _reject_unknown(holder, tuple(expected), field, diag)
    out: dict[str, Value] = {}
    for name, sort in expected.items():
        value_node = holder.get(name)
        if value_node is None:
            diag.add(E_MISSING_FIELD, f"{field}.{name} is required and was not given",
                     holder.span, f"it is declared as {name} : {sort}")
            continue
        value = _coerce(value_node, sort, f"{field}.{name}", diag)
        if value is not None:
            out[name] = value
    return out


def _reject_unknown(node: JObject, known: tuple[str, ...], where: str,
                    diag: DiagnosticCollector) -> None:
    """An unexpected field is an error, never ignored: a dropped field is a different event."""
    for key, _ in node.entries:
        if key.value not in known:
            diag.add(E_UNKNOWN_FIELD, f"{where} has no field {key.value!r}", key.span,
                     *_suggest(key.value, sorted(known)))


def _suggest(name: str, options: list[str], *, list_all: bool = True) -> tuple[str, ...]:
    close = difflib.get_close_matches(name, options, n=1, cutoff=0.6)
    if close:
        return (f"did you mean {close[0]!r}?",)
    if list_all and options:
        return (f"declared: {', '.join(options)}",)
    return ()


def _slice_id(node: JValue | None, policy: PolicyView,
              diag: DiagnosticCollector) -> SliceId | None:
    """The `id` field, as the policy declares it: a plain string unless `id : ...` says
    otherwise; a JSON array, one item per component, for a tuple id."""
    key = getattr(policy, "slice_key", PLAIN_SLICE_KEY)
    if key == PLAIN_SLICE_KEY:
        return _plain_string(node, "id", diag)
    if node is None:
        return None
    if not key.is_tuple:
        value = _coerce(node, key.fields[0][1], "id", diag)
        return None if value is None else value
    if not isinstance(node, JArray) or len(node.items) != len(key.fields):
        diag.add(E_SORT_MISMATCH, f"'id' must be an array of {len(key.fields)} values",
                 node.span, f"the policy declares id : {key.describe()}")
        return None
    values = [_coerce(item, sort, f"id[{i}]", diag)
              for i, (item, (_, sort)) in enumerate(zip(node.items, key.fields, strict=True))]
    return None if any(v is None for v in values) else tuple(values)


def _plain_string(node: JValue | None, field: str,
                  diag: DiagnosticCollector) -> str | None:
    if node is None:
        return None
    if not isinstance(node, JString):
        diag.add(E_SORT_MISMATCH, f"{field!r} must be a string", node.span)
        return None
    return node.value


def _coerce(node: JValue, sort: Sort, where: str,
            diag: DiagnosticCollector) -> Value | None:
    if isinstance(node, JNull):
        diag.add(E_NULL_VALUE, f"{where} is null; every sort is total, so there is no null",
                 node.span, f"give a {sort} or omit the whole event")
        return None

    if sort == BOOL:
        if isinstance(node, JBool):
            return node.value
        return _mismatch(node, sort, where, diag, extra="write true or false, unquoted")

    if sort == INT:
        if not isinstance(node, JNumber):
            return _mismatch(node, sort, where, diag)
        # Integral iff the *value* is, matching JSON Schema's "integer" (5.0 and 5e0 are
        # integers there). The emitted schema is a contract the generator was given, so the
        # decoder must not be stricter than it: 5.0 is accepted, 5.5 is not.
        number = Decimal(node.text)
        if number != number.to_integral_value():
            diag.add(E_NUMBER_FORMAT, f"{where} must be an integer, found {node.text!r}",
                     node.span, f"{where} is declared Int; give a whole number")
            return None
        return int(number)

    if sort == REAL:
        if not isinstance(node, JNumber):
            return _mismatch(node, sort, where, diag)
        try:
            return Decimal(node.text)  # exact: the literal text, never through float
        except InvalidOperation:
            diag.add(E_NUMBER_FORMAT, f"{where} is not a usable number: {node.text!r}",
                     node.span)
            return None

    if sort == STRING:
        if isinstance(node, JString):
            return node.value
        return _mismatch(node, sort, where, diag)

    if sort.is_enum:
        if not isinstance(node, JString):
            return _mismatch(node, sort, where, diag,
                             extra=f"one of: {', '.join(sort.members)}")
        if node.value not in sort.members:
            diag.add(E_UNKNOWN_ENUM_MEMBER,
                     f"{where} is not a member of {sort}: {node.value!r}", node.span,
                     f"declared members: {', '.join(sort.members)}",
                     *_suggest(node.value, list(sort.members), list_all=False))
            return None
        return node.value

    return _mismatch(node, sort, where, diag)


def _mismatch(node: JValue, sort: Sort, where: str, diag: DiagnosticCollector,
              extra: str = "") -> None:
    diag.add(E_SORT_MISMATCH, f"{where} must be a {sort}, found {_kind(node)}", node.span,
             *( (extra,) if extra else () ))
    return None


def _kind(node: JValue) -> str:
    return {JString: "a string", JNumber: "a number", JBool: "a boolean",
            JNull: "null", JArray: "an array", JObject: "an object"}[type(node)]
