"""Raw events — the concrete input to the monitor (spec §4.1).

A `RawEvent` is the only thing the online monitor ever consumes. It is already typed: every
payload and local value has been checked against the declaring policy's sorts, so
`CONCRETE_STEP` never has to ask what kind of thing it is holding. Producing one from
untrusted model output is `ingest`'s job, not this module's.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType

from .diagnostics import Span

#: The reserved action that ends one slice (a *local* End). It carries no payload and no
#: locals, is accepted only where the slice may legally terminate, and finishes that
#: sequence: the id's next event starts a new one.
END_ACTION = "End"

#: What a payload or local value may be, once decoded. `Real` is `Decimal` and never
#: `float`: register comparisons are exact, and binary floating point is not.
Value = bool | int | Decimal | str

#: A slice id: a string, or a tuple of values when the policy declares `id : (...)`. It is
#: the sequence's key, so it is compared and hashed as a whole.
SliceId = str | tuple[Value, ...]


def plain_value(value: Value) -> Value:
    """JSON-safe: integral decimals become ints, other decimals exact strings."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else str(value)
    return value


def show_value(value: Value) -> str:
    """A value as the generator wrote it: strings quoted, numbers plain (`5000`, not
    `Decimal('5000')`)."""
    if isinstance(value, Decimal):
        return str(plain_value(value))
    return repr(value) if isinstance(value, str) else str(value)


def _freeze(mapping: Mapping[str, Value]) -> Mapping[str, Value]:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class RawEvent:
    """`e = <id, raw_action, persistent_payload, local_payload>` (spec §4.1).

    `payload` holds the persistent fields that ports read; `locals` holds the
    schema-declared local values, which are never stored in a register.
    """

    slice_id: SliceId
    action: str
    payload: Mapping[str, Value]
    locals: Mapping[str, Value]
    span: Span = Span.unknown()
    #: Where each field was written, keyed `"payload.amount"` / `"locals.ch"`. This is what
    #: lets a *semantic* rejection — a write-once conflict, a false `well_formed` — point at
    #: the character the generator actually produced, several stages downstream of parsing.
    field_spans: Mapping[str, Span] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", _freeze(self.payload))
        object.__setattr__(self, "locals", _freeze(self.locals))
        object.__setattr__(self, "field_spans", MappingProxyType(dict(self.field_spans)))

    def where(self, name: str) -> Span:
        """The span of a payload or local field, by bare name; the event's own if unknown."""
        for key in (f"payload.{name}", f"locals.{name}", name):
            if key in self.field_spans:
                return self.field_spans[key]
        return self.span

    def value_of(self, name: str) -> Value | None:
        if name in self.payload:
            return self.payload[name]
        return self.locals.get(name)

    def __str__(self) -> str:
        def show(m: Mapping[str, Value]) -> str:
            return ", ".join(f"{k}={v!r}" for k, v in sorted(m.items()))

        parts = [f"{self.action}[{show(self.payload)}]"]
        if self.locals:
            parts.append(f"({show(self.locals)})")
        return f"{self.slice_id}: " + " ".join(parts)
