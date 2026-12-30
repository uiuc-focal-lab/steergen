"""M9c.6 — which stored values rule out every completion (an UNSAT core, not minimised).

S5 rejected because `CoReach[q', B'](nu')` is unsatisfiable. Each value the entry reads is
asserted separately and tracked:

    x@r = nu'(r)       for every register r the entry mentions
    s@id = id          if the entry reads the slice id (s@id.<i> = id[i] per component of a
                       tuple id)

and Z3's unsat core names a subset of them that is already contradictory. **It is not
minimised yet**: Z3 cores can contain values that are not needed (`minimal=False` says so);
deletion-based minimisation is planned, and packing (§11.1) would confine it further.

Each value is marked by where it came from — bound by the rejected event (it could still be
chosen differently) or stored earlier (fixed for good). An empty core means the entry is false
whatever the values: the state itself is the problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import z3

from ..core import theory_ast as T
from ..core.events import Value
from ..offlineProcessor.naming import slice_values, x_var
from ..offlineProcessor.table import CoReachTable, free_constants
from ..onlineProcessor.slice_state import SliceState

THIS_EVENT, STORED_EARLIER = "set by this event", "stored earlier"
CORE, NO_VALUES, NOT_BLOCKED, UNKNOWN = "CORE", "NO_VALUES", "NOT_BLOCKED", "UNKNOWN"
ID = "id"


@dataclass(frozen=True)
class BlockingValue:
    register: str               # a register name, or "id" / "id[i]" for the slice id
    value: Value
    origin: str


@dataclass(frozen=True)
class CoreResult:
    status: str
    values: tuple[BlockingValue, ...] = ()
    minimal: bool = False


def blocking_values(table: CoReachTable, before: SliceState, after: SliceState,
                    timeout_ms: int | None = None) -> CoreResult:
    entry = table.template(after.q, after.bound)
    registers, reads_id = table.mentions(after.q, after.bound)
    solver = z3.Solver()
    solver.set("unsat_core", True)
    if timeout_ms is not None:
        solver.set("timeout", timeout_ms)
    solver.add(entry)
    tracked: dict[str, BlockingValue] = {}
    for register in sorted(registers):
        sort = table.sorts[register]
        value = after.store[register]
        name = f"track@{register}"
        solver.assert_and_track(
            table.ctx.var(x_var(register, sort)) == table.ctx.const(T.Const(value, sort)),
            z3.Bool(name))
        origin = STORED_EARLIER if register in before.store else THIS_EVENT
        tracked[name] = BlockingValue(register, value, origin)
    if reads_id:
        read = free_constants(entry)
        for var, sort, value in slice_values(table.slice_sorts, after.slice_id):
            if var not in read:
                continue
            name = f"track@{var}"
            solver.assert_and_track(
                table.ctx.var(T.Var(var, sort, T.SLICE)) == table.ctx.const(T.Const(value, sort)),
                z3.Bool(name))
            shown = var[len("s@"):]
            shown = ID if shown == ID else f"{ID}[{shown.split('.', 1)[1]}]"
            tracked[name] = BlockingValue(shown, value, STORED_EARLIER)
    verdict = solver.check()
    if verdict == z3.sat:
        return CoreResult(NOT_BLOCKED)
    if verdict != z3.unsat:
        return CoreResult(UNKNOWN)
    core = sorted(str(p) for p in solver.unsat_core())
    if not core:
        return CoreResult(NO_VALUES, minimal=True)
    values = tuple(tracked[name] for name in core)
    # One value is a minimal core exactly when the entry holds for *some* values; that is
    # one cheap query. Larger cores wait for deletion-based minimisation.
    minimal = len(values) == 1 and _satisfiable(entry, timeout_ms)
    return CoreResult(CORE, values, minimal)


def _satisfiable(entry, timeout_ms: int | None) -> bool:
    solver = z3.Solver()
    if timeout_ms is not None:
        solver.set("timeout", timeout_ms)
    solver.add(entry)
    return solver.check() == z3.sat

