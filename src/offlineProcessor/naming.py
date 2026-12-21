"""Variable names shared by the step relation, the CoReach table and the artifact.

They are part of the artifact format: a table written by one compiler version is read by
matching these names, so they live in a module with no compile-side imports.
"""

from __future__ import annotations

from ..core import theory_ast as T
from ..core.policy import PLAIN_SLICE_KEY, SLICE_ID, slice_value
from ..core.sorts import STRING, Sort

#: Every slice variable's name starts with this: `s@id`, or `s@id.<i>` for a tuple id.
SLICE_PREFIX = "s@" + SLICE_ID


def x_var(register: str, sort: Sort) -> T.Var:
    """The value already stored in `register` — a parameter of every CoReach entry."""
    return T.Var(f"x@{register}", sort, T.PARAM)


def y_var(register: str, sort: Sort) -> T.Var:
    """The value an event is about to bind into `register`."""
    return T.Var(f"y@{register}", sort, T.REGISTER)


def slice_var(var: T.Var | None = None) -> T.Var:
    """The slice id (`id`), or one component of a tuple id (`id[i]`, named `id.<i>`). A
    parameter of every entry, like `x@r`, but never part of a mask: it is known from the
    slice's first event, so there is no "unbound" state to track."""
    if var is None:
        return T.Var(SLICE_PREFIX, STRING, T.SLICE)
    return T.Var("s@" + var.name, var.sort, T.SLICE)


def is_slice_name(name: str) -> bool:
    return name == SLICE_PREFIX or name.startswith(SLICE_PREFIX + ".")


def slice_sorts(policy) -> dict[str, Sort]:
    """The slice variables of a policy's tables, by name: one for a plain id, one per
    component for a tuple id."""
    key = getattr(policy, "slice_key", PLAIN_SLICE_KEY)
    return {slice_var(v).name: v.sort for v in key.vars()}


def slice_values(sorts: dict[str, Sort], slice_id) -> list[tuple[str, Sort, object]]:
    """(variable, sort, value) for each slice variable an id gives a value to. A tuple id's
    components need a tuple; anything else (the "" a query without an id passes) leaves
    them free."""
    out = []
    for name, sort in sorts.items():
        var = name[len("s@"):]
        if var != SLICE_ID and not isinstance(slice_id, tuple):
            continue
        out.append((name, sort, slice_value(slice_id, var)))
    return out


def local_var(schema: str, name: str, sort: Sort) -> T.Var:
    return T.Var(f"l@{schema}@{name}", sort, T.LOCAL)
