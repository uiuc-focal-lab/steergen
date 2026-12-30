"""What the runtime knows about a policy: its schemas, labels and registers.

The type checker produces these declarations (`parser.typecheck.CheckedPolicy` holds them
alongside the source-level formula), and the artifact stores them. They live in `core` so
that a monitor loaded from an artifact reads them without importing the parser (§6.4).

`PolicyView` is the runtime's policy: everything `CheckedPolicy` offers that stepping,
decoding and explaining read, and nothing that needs the parser — the temporal formula is
kept only as its label set `AP_Phi` and as text.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from . import theory_ast as T
from .diagnostics import Span
from .ports import Port
from .sorts import BOOL, INT, REAL, STRING, Sort

#: Hidden labels (`@A`, M9c.2) mark an action for objectives about it. The formula never
#: reads one, and nothing shows one to the generator.
HIDDEN_PREFIX = "@"


def is_hidden(label: str) -> bool:
    return label.startswith(HIDDEN_PREFIX)


@dataclass(frozen=True)
class PortSignature:
    ports: tuple[Port, ...]

    @property
    def key(self) -> frozenset[tuple[str, str]]:
        return frozenset((p.mode, p.register) for p in self.ports)

    def __eq__(self, other) -> bool:
        return isinstance(other, PortSignature) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __str__(self) -> str:
        return "[" + ", ".join(str(p) for p in self.ports) + "]"


@dataclass(frozen=True)
class EventSchema:
    name: str
    signature: PortSignature
    locals: tuple[tuple[str, Sort], ...]
    well_formed: T.Formula
    span: Span

    @property
    def local_sorts(self) -> dict[str, Sort]:
        return dict(self.locals)


@dataclass(frozen=True)
class EventLabel:
    """A semantic label an event may carry.

    Only labels appear in the temporal formula, so the alphabet the automaton sees is
    exactly the declared label names. An event that should be visible to the formula with
    no side condition still needs its own label, declared `when true`.
    """

    name: str
    signature: PortSignature
    matches: str
    when: T.Formula
    span: Span


#: A list persistent variable (M14): name, element sort, capacity.
ListDecl = tuple[str, Sort, int]

#: The name under which a theory formula reads the id of its event's slice.
SLICE_ID = "id"


@dataclass(frozen=True)
class SliceKey:
    """The declared shape of the slice id (`id : S` or `id : (n0 : S0, n1 : S1, ...)`).

    A plain id is one value of sort `S`, read as `id`. A tuple id is the sequence's key
    *and* its facts: component `i` is read as `id[i]`. Either way the id is fixed by the
    sequence's first event, so it is a parameter of every table entry, never a register: it
    has no port, no bit in the register mask, and an explanation can never vary it.

    Every policy declares one; `id : String` is the plain id, `PLAIN_SLICE_KEY`, which is
    also what an artifact written before ids were declared reads as.
    """

    #: (component name or "", sort), one per component; one entry for a plain id.
    fields: tuple[tuple[str, Sort], ...] = (("", STRING),)
    is_tuple: bool = False

    def vars(self) -> tuple[T.Var, ...]:
        """The theory variables a formula reads the id through."""
        if not self.is_tuple:
            return (T.Var(SLICE_ID, self.fields[0][1], T.SLICE),)
        return tuple(T.Var(component_name(i), sort, T.SLICE)
                     for i, (_, sort) in enumerate(self.fields))

    def problem(self, slice_id: object) -> str | None:
        """Why `slice_id` is not an id of this shape, or None if it is."""
        if not self.is_tuple:
            return None if conforms(slice_id, self.fields[0][1]) else \
                f"the slice id {slice_id!r} is not a {self.fields[0][1]}"
        if not isinstance(slice_id, tuple) or len(slice_id) != len(self.fields):
            return (f"the slice id {slice_id!r} is not a tuple of {len(self.fields)} values "
                    f"({self.describe()})")
        for i, (value, (name, sort)) in enumerate(zip(slice_id, self.fields, strict=True)):
            if not conforms(value, sort):
                shown = f"id[{i}]" + (f" ({name})" if name else "")
                return f"{shown} is {value!r}, which is not a {sort}"
        return None

    def describe(self) -> str:
        if not self.is_tuple:
            return str(self.fields[0][1])
        return "(" + ", ".join(f"{name} : {sort}" if name else str(sort)
                               for name, sort in self.fields) + ")"


#: `id : String`: the plain id, and the id of an artifact from before ids were declared.
PLAIN_SLICE_KEY = SliceKey()


def component_name(index: int) -> str:
    """The variable name of tuple component `index` (`id[i]` in the source)."""
    return f"{SLICE_ID}.{index}"


def component_index(name: str) -> int | None:
    """`id.<i>` -> i; the plain `id` -> None."""
    prefix = SLICE_ID + "."
    return int(name[len(prefix):]) if name.startswith(prefix) else None


def slice_value(slice_id: object, name: str) -> object:
    """The value variable `name` (`id` or `id.<i>`) reads from a slice id."""
    index = component_index(name)
    if index is None:
        return slice_id
    return slice_id[index]  # type: ignore[index]


def conforms(value: object, sort: Sort) -> bool:
    """Is `value` a runtime value of `sort`? (bool is not an Int; an Int is a Real.)"""
    if sort == BOOL:
        return isinstance(value, bool)
    if sort == INT:
        return isinstance(value, int) and not isinstance(value, bool)
    if sort == REAL:
        return isinstance(value, (int, Decimal)) and not isinstance(value, bool)
    if sort == STRING:
        return isinstance(value, str)
    return isinstance(value, str) and value in sort.members


def slot(name: str, index: int) -> str:
    """The register that holds element `index` of list `name`. A list of capacity k is k
    write-once slots filled in order; `#` cannot occur in a declared name, so a slot never
    clashes with a register."""
    return f"{name}#{index}"


def uses_lists(policy) -> bool:
    """The channel decision (M14): does this policy declare a list persistent variable?

    False sends every stage down the path steergen had before lists existed, untouched."""
    return bool(getattr(policy, "lists", ()))


class _Declarations:
    """The lookups both policy classes share. Needs `events`, `labels`, `registers`, `lists`."""

    events: tuple[EventSchema, ...]
    labels: tuple[EventLabel, ...]
    registers: tuple[tuple[str, Sort], ...]
    lists: tuple[ListDecl, ...]

    @property
    def register_sorts(self) -> dict[str, Sort]:
        return dict(self.registers)

    def is_set(self, name: str) -> bool:
        """F3: was list `name` declared with `set` (an append skips a value it holds)?"""
        return name in getattr(self, "sets", frozenset())

    @property
    def list_table(self) -> dict[str, tuple[Sort, int]]:
        """List name -> (element sort, capacity). Empty for a policy without lists."""
        return {name: (sort, capacity) for name, sort, capacity in self.lists}

    @property
    def port_sorts(self) -> dict[str, Sort]:
        """The sort of the payload field each port reads: `r` for `↓r`/`↑r`, and `L` (the
        list's element sort) for `+L`."""
        return {**self.register_sorts,
                **{name: sort for name, sort, _ in self.lists}}

    @property
    def propositions(self) -> frozenset[str]:
        """Every declared label name. Objectives may read any of them."""
        return frozenset(label.name for label in self.labels)

    @property
    def event_table(self) -> dict[str, EventSchema]:
        return {e.name: e for e in self.events}

    @property
    def label_table(self) -> dict[str, EventLabel]:
        return {label.name: label for label in self.labels}

    def labels_of(self, event: str) -> tuple[EventLabel, ...]:
        return tuple(label for label in self.labels if label.matches == event)

    # -- F6: who moves --------------------------------------------------------------

    @property
    def response_table(self) -> dict[str, tuple[str, ...]]:
        """Agent event -> the environment events one of which always answers it."""
        return dict(getattr(self, "responses", ()))

    @property
    def environment_events(self) -> frozenset[str]:
        """The events the environment chooses: every result named by a `response`."""
        return frozenset(r for _, rs in getattr(self, "responses", ()) for r in rs)

    def answers(self, result: str) -> tuple[str, ...]:
        """The agent events `result` answers; empty for an agent event."""
        return tuple(call for call, results in getattr(self, "responses", ())
                     if result in results)


@dataclass(frozen=True)
class PolicyView(_Declarations):
    """A checked policy as the runtime needs it, with no source-level formula."""

    name: str
    sorts: tuple[tuple[str, Sort], ...]
    registers: tuple[tuple[str, Sort], ...]
    events: tuple[EventSchema, ...]
    labels: tuple[EventLabel, ...]
    #: `AP_Phi`, the labels the formula reads (the policy automaton's alphabet).
    formula_propositions: frozenset[str]
    #: The temporal formula in policy syntax, for display only.
    formula_text: str = ""
    #: List persistent variables (M14); empty unless the policy declares one.
    lists: tuple[ListDecl, ...] = ()
    #: The slice id's declared shape (`id : ...`).
    slice_key: SliceKey = PLAIN_SLICE_KEY
    #: The lists declared with `set` (F3): `+L` skips a value they already hold.
    sets: frozenset[str] = frozenset()
    #: F6: (agent event, the environment events that answer it).
    responses: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @classmethod
    def of(cls, policy) -> PolicyView:
        """The view of a `CheckedPolicy` (or of another view, unchanged)."""
        if isinstance(policy, PolicyView):
            return policy
        from ..parser.pretty import formula as show
        return cls(policy.name, policy.sorts, policy.registers, policy.events,
                   policy.labels, policy.formula_propositions, show(policy.formula),
                   policy.lists, policy.slice_key, getattr(policy, "sets", frozenset()),
                   getattr(policy, "responses", ()))
