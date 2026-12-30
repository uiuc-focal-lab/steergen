"""Per-slice monitor configuration: `C = (q, B, nu)` (spec §4.1).

`B` and `nu` are never stored separately — `B` is exactly the key set of the store. Two
fields that must agree is one field that can disagree, and the write-once invariant is the
whole point of this package.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from ..core.events import SliceId, Value
from ..core.policy import slot

StateId = int


class WriteOnceViolation(ValueError):
    """Rebinding a bound register to a different value. Never raised past `concrete_step`."""


class ListFull(ValueError):
    """`+L` on a list already at capacity (M14; F3: every append takes a slot)."""


@dataclass(frozen=True)
class RegisterStore:
    """An immutable write-once valuation. `bind` returns a new store; nothing mutates."""

    values: Mapping[str, Value] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))

    @property
    def bound(self) -> frozenset[str]:
        """`B`, the mask of registers already written."""
        return frozenset(self.values)

    def __contains__(self, register: str) -> bool:
        return register in self.values

    def __getitem__(self, register: str) -> Value:
        return self.values[register]

    def get(self, register: str) -> Value | None:
        return self.values.get(register)

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self.values))

    def bind(self, register: str, value: Value) -> RegisterStore:
        """Write `register`. Rebinding the same value is a no-op; a different one is an error."""
        if register in self.values:
            if self.values[register] != value:
                raise WriteOnceViolation(register)
            return self
        return RegisterStore({**self.values, register: value})

    # -- list persistent variables (M14) ------------------------------------------------
    #
    # A list of capacity k is k write-once slots `L#0 ... L#(k-1)`, filled in order, kept in
    # the same valuation as the registers. So a store with lists is still a write-once
    # store, its bound set is still the mask, and a list-free store is exactly as before.

    def list_values(self, name: str) -> tuple[Value, ...]:
        """The elements of list `name`, in the order they were added."""
        out = []
        while slot(name, len(out)) in self.values:
            out.append(self.values[slot(name, len(out))])
        return tuple(out)

    def extend(self, name: str, value: Value, capacity: int,
               is_set: bool = False) -> RegisterStore:
        """`+name` offering `value`: the next slot is bound, even if `value` is already in
        the list (F3: a list appends duplicates, as the paper says). A `set` is unchanged
        when it already holds `value`."""
        current = self.list_values(name)
        if is_set and value in current:
            return self
        if len(current) >= capacity:
            raise ListFull(name)
        return self.bind(slot(name, len(current)), value)

    def bind_all(self, updates: Mapping[str, Value]) -> RegisterStore:
        store = self
        for register, value in updates.items():
            store = store.bind(register, value)
        return store

    def __str__(self) -> str:
        if not self.values:
            return "{}"
        return "{" + ", ".join(f"{r}={self.values[r]!r}" for r in self) + "}"


@dataclass(frozen=True)
class SliceState:
    """`(q, B, nu)` for one slice id. The initial state is `(q0, {}, {})`."""

    q: StateId
    store: RegisterStore = field(default_factory=RegisterStore)
    #: The slice's id, fixed from its first event. Not a register: it has no port, no mask
    #: bit and no unbound state, but conditions read it as `id`.
    slice_id: SliceId = ""

    @property
    def bound(self) -> frozenset[str]:
        return self.store.bound

    def at(self, q: StateId, store: RegisterStore) -> SliceState:
        return replace(self, q=q, store=store)

    def __str__(self) -> str:
        return f"(q{self.q}, {self.store})"


@dataclass(frozen=True)
class SliceTable:
    """One configuration per active id (spec §7.5): slices are independent by construction."""

    initial: StateId
    states: Mapping[str, SliceState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "states", MappingProxyType(dict(self.states)))

    def close(self, slice_id: SliceId) -> SliceTable:
        """Forget a slice after its local End. Its word `u . End` is complete and legal, so
        nothing about it is kept: the id's next event starts a new sequence at `(q0, {}, {})`,
        and global End does not ask about the finished one."""
        states = {k: v for k, v in self.states.items() if k != slice_id}
        return SliceTable(self.initial, states)

    def of(self, slice_id: SliceId) -> SliceState:
        if slice_id in self.states:
            return self.states[slice_id]
        return SliceState(self.initial, slice_id=slice_id)

    def with_slice(self, slice_id: SliceId, state: SliceState) -> SliceTable:
        return SliceTable(self.initial, {**self.states, slice_id: state})

    @property
    def active(self) -> tuple[str, ...]:
        return tuple(sorted(self.states))
