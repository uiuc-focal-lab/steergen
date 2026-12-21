"""The CoReach table as the monitor sees it: entries, register sorts, a query.

This is the runtime half of M8, split from the construction in `coreach.py` so that a table
loaded from disk serves S5 with nothing but Z3 and `core` imported — no parser, no automaton
compiler, no Spot (§6.4). A test imports it in a fresh process and checks exactly that.

`QueryMemo` is O0 (plan §6.5): the answer to a query is a pure function of the table, `q`,
the stored values and the slice id, so a repeated question is answered from memory. Keys
keep only what the entry actually mentions — a register the entry no longer reads, or an id
it never reads, is dropped — so equivalent questions share one answer, across slices too.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field

import z3

from ..core import theory_ast as T
from ..core.events import Value
from ..core.sorts import STRING, Sort
from .naming import SLICE_PREFIX, is_slice_name, slice_values, x_var
from .theory_z3 import Z3Context

Mask = frozenset[str]

X_PREFIX = "x@"
#: The plain slice id's variable (kept for callers that name it).
SLICE_NAME = SLICE_PREFIX


def free_constants(expr) -> dict[str, z3.ExprRef]:
    """Every uninterpreted constant in an expression — its variables — by name, in the order
    of a depth-first walk (`z3walk.constant_nodes`, the walk this was written as)."""
    from .z3walk import constant_nodes
    return {node.decl().name(): node for node in constant_nodes(expr)}


def check(expr, *, timeout_ms: int | None = None) -> tuple[str, z3.ModelRef | None]:
    """`("SAT", model) | ("UNSAT", None) | ("UNKNOWN", None)`. Free variables are existential."""
    solver = z3.Solver()
    if timeout_ms is not None:
        solver.set("timeout", timeout_ms)
    solver.add(expr)
    verdict = solver.check()
    if verdict == z3.sat:
        return "SAT", solver.model()
    if verdict == z3.unsat:
        return "UNSAT", None
    return "UNKNOWN", None


@dataclass
class CoReachStats:
    #: Masks tabulated (the reachable ones, F1), and how many the full lattice has.
    masks: int = 0
    masks_total: int = 0
    rounds: int = 0
    early_stops: int = 0
    pruned_upward: int = 0
    seconds: float = 0.0
    #: M11: what quantifier elimination did (`reduce.Reduction`); None when not asked.
    reduction: object = None


@dataclass
class CoReachTable:
    """`|Q|` entries per mask reachable from the empty store (F1; `2^r` masks at most), each
    a Z3 predicate over `x_B`.

    Self-contained on purpose: answering a query needs the entries, the register sorts and
    nothing else, so a table loaded from disk (`cache.py`) serves the monitor without the
    parser, the automaton compiler or Spot.
    """

    sorts: dict[str, Sort]
    states: tuple[int, ...]
    entries: dict[tuple[int, Mask], z3.BoolRef]
    terminal: frozenset[int]
    stats: CoReachStats = field(default_factory=CoReachStats)
    ctx: Z3Context = field(default_factory=Z3Context, repr=False)
    #: Policy state -> table state where a query enters. `None` for the plain table, whose
    #: states *are* the policy's; an objective table (§7.1) is over the product, and a
    #: query from policy state `q` enters at `(q, m0)`.
    entry: Mapping[int, int] | None = None
    objective: str = "Trivial"
    #: The slice variables an entry may read: `s@id`, or `s@id.<i>` per component of a
    #: tuple id. Parameters like `x@r`, substituted from the slice id at query time.
    slice_sorts: dict[str, Sort] = field(default_factory=lambda: {SLICE_NAME: STRING})
    #: F6: "coop" (`coreach.py`: every event cooperative) or "game" (`game_coreach.py`: the
    #: entries are the agent's winning region `A`, results chosen by an adversary).
    semantics: str = "coop"
    #: F6, game tables of the plain question only: call -> its `E[c]` table, read right
    #: after the agent's call `c`. None otherwise.
    environment: dict | None = None

    @property
    def registers(self) -> tuple[str, ...]:
        return tuple(sorted(self.sorts))

    def enter(self, q: int) -> int:
        return q if self.entry is None else self.entry[q]

    def served(self) -> dict[tuple[int, Mask], z3.BoolRef]:
        """The entries a query can read: all of them for the plain table; for an objective
        table only those at an entry state `(q, m0)`. The rest were needed to *build* the
        entries served, never to answer a query, so the artifact does not store them."""
        if self.entry is None:
            return self.entries
        entered = set(self.entry.values())
        return {key: e for key, e in self.entries.items() if key[0] in entered}

    def template(self, q: int, mask: Mask) -> z3.BoolRef:
        """The entry a query from *policy* state `q` reads.

        The table holds only the masks reachable from the empty store (F1); a store with
        another mask cannot arise from accepted events, so asking for one is a caller bug."""
        key = (self.enter(q), frozenset(mask))
        if key not in self.entries:
            raise KeyError(f"no CoReach entry for state {q} and registers "
                           f"{sorted(mask)}: no accepted event sequence binds exactly these")
        return self.entries[key]

    def mentions(self, q: int, mask: Mask) -> tuple[frozenset[str], bool]:
        """The registers and whether the slice id the entry for `(q, mask)` still reads."""
        names = free_constants(self.template(q, mask))
        registers = frozenset(n[len(X_PREFIX):] for n in names if n.startswith(X_PREFIX))
        return registers, any(is_slice_name(n) for n in names)

    def instantiate(self, expr, store: Mapping[str, Value], slice_id: object = ""):
        pairs = [(self.ctx.var(x_var(r, self.sorts[r])),
                  self.ctx.const(T.Const(v, self.sorts[r])))
                 for r, v in sorted(store.items())]
        pairs += [(self.ctx.var(T.Var(name, sort, T.SLICE)), self.ctx.const(T.Const(v, sort)))
                  for name, sort, v in slice_values(self.slice_sorts, slice_id)]
        return z3.substitute(expr, *pairs)

    def query(self, q: int, store: Mapping[str, Value], slice_id: str = "", *,
              timeout_ms: int | None = None) -> str:
        """The §7.2 online query: substitute the stored values and the slice id, then ask
        for satisfiability. Every entry has `s@id` as a parameter, bound or not."""
        return self.decide(q, store, slice_id, timeout_ms=timeout_ms)[0]

    def decide(self, q: int, store: Mapping[str, Value], slice_id: str = "", *,
               timeout_ms: int | None = None) -> tuple[str, bool]:
        """`query`, and whether it needed the solver. A quantifier-free entry (M11)
        simplifies to a constant once its values are in, so it never does."""
        expr = z3.simplify(
            self.instantiate(self.template(q, frozenset(store)), store, slice_id))
        if z3.is_true(expr):
            return "SAT", False
        if z3.is_false(expr):
            return "UNSAT", False
        status, _ = check(expr, timeout_ms=timeout_ms)
        return status, True


@dataclass
class MemoStats:
    hits: int = 0
    misses: int = 0
    #: Misses whose instantiated entry was not already `true`/`false`: real solver calls.
    solver_calls: int = 0
    #: `UNKNOWN` answers, never stored.
    unknown: int = 0
    evictions: int = 0


class QueryMemo:
    """O0: `table.query` behind a bounded LRU memo. Same signature, same answers.

    Only `SAT` and `UNSAT` are stored. `UNKNOWN` is a resource limit, not a fact about the
    policy; caching it would turn one slow query into a permanent refusal.
    """

    def __init__(self, table: CoReachTable, capacity: int = 4096) -> None:
        if capacity < 1:
            raise ValueError("a memo needs room for at least one answer")
        self.table = table
        self.capacity = capacity
        self.stats = MemoStats()
        self._answers: OrderedDict[tuple, str] = OrderedDict()
        self._mentions: dict[tuple[int, Mask], tuple[frozenset[str], bool]] = {}

    def key(self, q: int, store: Mapping[str, Value], slice_id: str) -> tuple:
        mask = frozenset(store)
        if (q, mask) not in self._mentions:
            self._mentions[(q, mask)] = self.table.mentions(q, mask)
        registers, reads_id = self._mentions[(q, mask)]
        values = tuple(sorted((r, store[r]) for r in registers))
        # `mask` stays in the key even when the entry reads none of its values: which entry
        # answers depends on it.
        return q, mask, values, (slice_id if reads_id else None)

    def query(self, q: int, store: Mapping[str, Value], slice_id: str = "", *,
              timeout_ms: int | None = None) -> str:
        key = self.key(q, store, slice_id)
        if key in self._answers:
            self.stats.hits += 1
            self._answers.move_to_end(key)
            return self._answers[key]
        self.stats.misses += 1
        status, solved = self.table.decide(q, store, slice_id, timeout_ms=timeout_ms)
        self.stats.solver_calls += solved
        if status == "UNKNOWN":
            self.stats.unknown += 1
            return status
        self._answers[key] = status
        if len(self._answers) > self.capacity:
            self._answers.popitem(last=False)
            self.stats.evictions += 1
        return status

    def __len__(self) -> int:
        return len(self._answers)


@dataclass(frozen=True)
class CoReachExtendability:
    """S5, exact. `check` returns True, False, or None for a solver that gave up."""

    table: CoReachTable
    timeout_ms: int | None = None
    exact: bool = True
    #: O0. `None` asks the table every time; the answers are the same either way.
    memo: QueryMemo | None = None

    def check(self, state) -> bool | None:
        source = self.memo if self.memo is not None else self.table
        status = source.query(state.q, state.store.values, state.slice_id,
                              timeout_ms=self.timeout_ms)
        return {"SAT": True, "UNSAT": False}.get(status)

    def viable(self, state) -> bool:
        return bool(self.check(state))


@dataclass
class GameExtendability:
    """F6, S5 with the game tables: strict, with the cooperative check as a fallback.

    - An environment event (a tool result or the user's facts) has already happened: it is
      checked cooperatively, exactly as without the game.
    - An agent call `c` is accepted when the agent still wins after it: `E[c]` at the new
      state when results answer `c`, `A` otherwise.
    - Otherwise it is refused only if a winning move existed before it (`A` at the state
      before; ending counts). When none does — no strategy wins against every answer — the
      cooperative check decides, so the agent is never stuck where the paper's guard would
      let it go on (best effort).

    `reason` says which rule decided the last `check_step`: "game", "fallback" or "result".
    """

    game: CoReachTable
    coop: CoReachExtendability
    environment_events: frozenset[str]
    timeout_ms: int | None = None
    exact: bool = True
    reason: str | None = None

    @property
    def table(self) -> CoReachTable:
        return self.coop.table

    def _ask(self, table: CoReachTable, state) -> bool | None:
        status = table.query(state.q, state.store.values, state.slice_id,
                             timeout_ms=self.timeout_ms)
        return {"SAT": True, "UNSAT": False}.get(status)

    def check(self, state) -> bool | None:
        return self.coop.check(state)

    def viable(self, state) -> bool:
        return bool(self.check(state))

    def wins(self, state) -> bool | None:
        """The agent, to move at `state`, can force a compliant completion."""
        return self._ask(self.game, state)

    def check_step(self, before, action: str, successor) -> bool | None:
        if action in self.environment_events:
            self.reason = "result"
            return self.coop.check(successor)
        environment = self.game.environment or {}
        after = self._ask(environment.get(action, self.game), successor)
        if after is not False:
            self.reason = "game"
            return after
        winning = self.wins(before)
        if winning is None:
            return None
        if winning:
            self.reason = "game"
            return False
        self.reason = "fallback"
        return self.coop.check(successor)
