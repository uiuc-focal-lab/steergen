"""M7 — the bounded oracle (spec §6.2). A test instrument, never run by the monitor.

It answers the same question as M8's `CoReach` — from `(q, B, nu)`, is there a finite
sequence of well-formed events after which the run may legally end? — by the dumbest
method that is still guaranteed to terminate, so that M8's cleverness has something
independent to be wrong against.

**Why a bound suffices.** Along any continuation the data-free part of the configuration is
`(q, B)`; `B` only grows and stored values never change. If a continuation visits the same
`(q, B)` twice, the configuration is identical both times and the loop between can be cut.
So if any witness exists, one exists that never repeats `(q, B)`, and there are at most
`|Q| * 2^(r - |B|)` of those reachable from here:

    K(B) = |Q| * 2^(r - |B|) - 1

Shortening this bound by even one step would make the oracle wrongly answer "no" on exactly
the long cases where M8 bugs hide; `test_the_bound_is_tight` exhibits a policy that needs it.

Two oracles, deliberately different:

- `ExplicitOracle` searches concrete configurations by breadth-first search, generating
  candidate events from finite value domains and stepping them with M5b's `concrete_step`.
  It shares **no code** with M6 or M8, and is exact whenever every sort is finite (`Bool`,
  enums); over `Int`/`Real`/`String` it is an under-approximation (a `SAT` is real, an
  `UNSAT` may not be).
- `SymbolicOracle` unrolls M6's step relation to depth `K(B)` with no layering and asks Z3
  once. It is exact over every sort and shares M6 with M8, so it checks the *layering*, while
  `ExplicitOracle` checks M6 itself.

Both return witnesses, and a witness is only believed after it replays through
`concrete_step` to a state where the run may end.

**Objectives (M9b).** `ExplicitOracle(objective=...)` decides an objective from its
`reference` semantics — plain Python over label sets — while stepping the *policy* DFA, so it
never sees the product automaton that M8 is run on. With an objective, the search is
exhaustive over `(configuration, progress)` rather than depth-bounded: both are finite here,
so marking them visited is sound and no bound needs to be trusted. `SymbolicOracle` needs no
change: given the product's step relation it unrolls to the product's `K(B)`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations, product

import z3

from ..core import theory_ast as T
from ..core.events import RawEvent, Value
from ..core.ports import BIND
from ..core.sorts import BOOL, Sort
from ..onlineProcessor.concrete_step import StepContext, concrete_step
from ..onlineProcessor.slice_state import RegisterStore, SliceState
from .step_relation import Mask, StepRelation
from .symbolic import Z3Steps, check

WITNESS_ID = "witness"


def bound(states: int, registers: int, bound_now: int) -> int:
    """`K(B) = |Q| * 2^(r - |B|) - 1`: the bound over the full lattice of supersets of `B`.
    `SymbolicOracle.bound` counts only the masks events can actually move `B` to."""
    return states * 2 ** (registers - bound_now) - 1


@dataclass(frozen=True)
class OracleResult:
    status: str                                 # "SAT" | "UNSAT" | "UNKNOWN"
    witness: tuple[RawEvent, ...] | None = None
    depth: int = 0

    @property
    def is_sat(self) -> bool:
        return self.status == "SAT"


def replays_to_end(start: SliceState, witness: Sequence[RawEvent], ctx: StepContext) -> bool:
    """Believe a witness only if the concrete semantics agrees with it."""
    state = start
    for event in witness:
        result = concrete_step(state, event, ctx)
        if not result.accepted:
            return False
        state = result.state
    return state.q in ctx.dfa.terminal_states()


# --- explicit ---------------------------------------------------------------------------


class ExplicitOracle:
    """Breadth-first search over concrete configurations. Independent of M6 and M8."""

    def __init__(self, policy, dfa, domains: Mapping[str, Sequence[Value]] | None = None,
                 *, objective=None):
        self.policy = policy
        self.ctx = StepContext(policy, dfa)
        self.domains = dict(domains or {})
        self.terminal = dfa.terminal_states()
        self.sorts = dict(policy.register_sorts)
        #: `Reference` semantics of an objective (M9b), or None for plain extendability.
        self.reference = None if objective is None else objective.reference

    def domain(self, sort: Sort) -> Sequence[Value]:
        if sort == BOOL:
            return (False, True)
        if sort.is_enum:
            return sort.members
        if sort.name in self.domains:
            return tuple(self.domains[sort.name])
        raise ValueError(f"the explicit oracle needs a finite domain for {sort}")

    @property
    def exact(self) -> bool:
        """Exact iff no sort was approximated by a finite sample."""
        sorts = set(self.sorts.values())
        for schema in self.policy.events:
            sorts |= {s for _, s in schema.locals}
        return all(s == BOOL or s.is_enum for s in sorts)

    def events(self, state: SliceState) -> Iterator[RawEvent]:
        """Every candidate event from `state` whose values come from the domains."""
        for schema in sorted(self.policy.events, key=lambda s: s.name):
            choices: list[tuple[str, str, Sequence[Value]]] = []
            feasible = True
            for port in schema.signature.ports:
                register = port.register
                if register in state.store:
                    choices.append(("payload", register, (state.store[register],)))
                elif port.mode == BIND:
                    choices.append(("payload", register, self.domain(self.sorts[register])))
                else:
                    feasible = False
            if not feasible:
                continue
            for name, sort in schema.locals:
                choices.append(("locals", name, self.domain(sort)))
            for values in product(*(c[2] for c in choices)):
                payload = {n: v for (h, n, _), v in zip(choices, values, strict=True)
                           if h == "payload"}
                locals_ = {n: v for (h, n, _), v in zip(choices, values, strict=True)
                           if h == "locals"}
                yield RawEvent(state.slice_id or WITNESS_ID, schema.name, payload, locals_)

    def check(self, state: SliceState, depth: int | None = None) -> OracleResult:
        if self.reference is not None:
            return self._check_objective(state, depth)
        limit = bound(len(self.ctx.dfa.states), len(self.sorts), len(state.bound)) \
            if depth is None else depth
        start_key = _key(state)
        frontier = deque([(state, ())])
        seen = {start_key}
        while frontier:
            current, path = frontier.popleft()
            if current.q in self.terminal:
                return OracleResult("SAT", path, len(path))
            if len(path) >= limit:
                continue
            for event in self.events(current):
                result = concrete_step(current, event, self.ctx)
                if not result.accepted:
                    continue
                # Concrete configurations are finite here, so marking them visited is sound.
                # (The "never mark visited" rule of §6.3 is about *symbolic* states, where one
                # (q, B) stands for many valuations.)
                key = _key(result.state)
                if key not in seen:
                    seen.add(key)
                    frontier.append((result.state, (*path, event)))
        return OracleResult("UNSAT" if self.exact else "UNKNOWN")

    def _check_objective(self, state: SliceState, depth: int | None) -> OracleResult:
        reference = self.reference
        start = (state, reference.start())
        frontier = deque([(start, ())])
        seen = {(_key(state), start[1])}
        while frontier:
            (current, progress), path = frontier.popleft()
            if current.q in self.terminal and reference.done(progress):
                return OracleResult("SAT", path, len(path))
            if depth is not None and len(path) >= depth:
                continue
            for event in self.events(current):
                result = concrete_step(current, event, self.ctx)
                if not result.accepted:
                    continue
                advanced = reference.advance_event(progress, event.action, result.labels)
                key = (_key(result.state), advanced)
                if key not in seen:
                    seen.add(key)
                    frontier.append(((result.state, advanced), (*path, event)))
        return OracleResult("UNSAT" if self.exact else "UNKNOWN")

    def reachable(self, depth: int = 3, slice_id: str = WITNESS_ID) -> list[SliceState]:
        """Concrete configurations reachable from the initial one, for differential tests."""
        start = SliceState(self.ctx.dfa.initial, slice_id=slice_id)
        out, seen, frontier = [start], {_key(start)}, deque([(start, 0)])
        while frontier:
            current, d = frontier.popleft()
            if d >= depth:
                continue
            for event in self.events(current):
                result = concrete_step(current, event, self.ctx)
                if result.accepted and _key(result.state) not in seen:
                    seen.add(_key(result.state))
                    out.append(result.state)
                    frontier.append((result.state, d + 1))
        return out


def configurations(oracle: ExplicitOracle,
                   slice_ids: Sequence[str] = (WITNESS_ID,), *,
                   reachable_only: bool = True) -> list[SliceState]:
    """Every `(q, B, nu)` with `nu` drawn from the domains, over every mask the table holds.

    The table holds the masks reachable from the empty store (`StepRelation.reachable`,
    F1); `reachable_only=False` gives every mask, for a table built with the same flag or a
    check that never reads a table. Neither the state `q` nor the values are restricted:
    an entry is a formula over every valuation, so a differential that only visited
    reachable configurations would leave most of the table unchecked.
    """
    sorts = oracle.sorts
    registers = tuple(sorted(sorts))
    keep = _table_masks(oracle, reachable_only)
    out = []
    for q in sorted(oracle.ctx.dfa.states):
        for size in range(len(registers) + 1):
            for mask in combinations(registers, size):
                if keep is not None and frozenset(mask) not in keep:
                    continue
                for values in product(*(oracle.domain(sorts[r]) for r in mask)):
                    store = RegisterStore(dict(zip(mask, values, strict=True)))
                    out.extend(SliceState(q, store, sid) for sid in slice_ids)
    return out


def _table_masks(oracle: ExplicitOracle, reachable_only: bool) -> frozenset[Mask] | None:
    """The masks a table built with `reachable_only` holds, or None for all of them."""
    if not reachable_only:
        return None
    from .channel import relation_for
    return relation_for(oracle.policy, oracle.ctx.dfa).reachable


def _key(state: SliceState):
    return state.q, tuple(sorted(state.store.values.items()))


# --- symbolic ---------------------------------------------------------------------------


class SymbolicOracle:
    """`Reach_k[q,B]` by plain unrolling of M6's step relation — no layers, no rounds.

        Reach_0[q,B]   = Terminal(q)
        Reach_k[q,B]   = Terminal(q)
                         or OR_{q'}      H_B[q,q']@k      and Reach_{k-1}[q',B]
                         or OR_{B',q'}   U_{B,B'}[q,q']@k and Reach_{k-1}[q',B'](x_B, y)
    """

    def __init__(self, relation: StepRelation, *, timeout_ms: int | None = None):
        self.relation = relation
        self.steps = Z3Steps(relation)
        self.terminal = relation.dfa.terminal_states()
        self.timeout_ms = timeout_ms
        self._memo: dict[tuple[int, int, Mask], z3.BoolRef] = {}
        self.ctx = StepContext(relation.policy, relation.dfa)

    def bound(self, mask: Mask) -> int:
        """`K(B) = |Q| * |masks reachable from B| - 1`. A shortest witness never repeats a
        configuration `(q, B')`, and its masks are the ones events move `B` to (F1). Never
        more than the full-lattice `bound`."""
        return len(self.relation.dfa.states) * len(self.relation.reachable_from(mask)) - 1

    def reach(self, depth: int, q: int, mask: Mask):
        key = (depth, q, mask)
        if key in self._memo:
            return self._memo[key]
        disjuncts = [z3.BoolVal(q in self.terminal)]
        if depth > 0:
            tag = f"d{depth}"
            for target in self.relation.targets(q):
                h = self.steps.step(mask, mask, q, target, tag)
                if not z3.is_false(h):
                    disjuncts.append(z3.And(h, self.reach(depth - 1, target, mask)))
                for after in self.relation.upward(mask):
                    u = self.steps.step(mask, after, q, target, tag)
                    if not z3.is_false(u):
                        onward = self.steps.lift(self.reach(depth - 1, target, after),
                                                 mask, after)
                        disjuncts.append(z3.And(u, onward))
        expr = z3.simplify(z3.Or(*disjuncts))
        self._memo[key] = expr
        return expr

    def check(self, state: SliceState, depth: int | None = None, *,
              with_witness: bool = True) -> OracleResult:
        depth = self.bound(state.bound) if depth is None else depth
        query = self.steps.instantiate(self.reach(depth, state.q, state.bound),
                                       state.store.values, state.slice_id)
        status, _ = check(query, timeout_ms=self.timeout_ms)
        if status != "SAT" or not with_witness:
            return OracleResult(status, depth=depth)
        return OracleResult("SAT", self.witness(state, depth), depth)

    def witness(self, state: SliceState, depth: int) -> tuple[RawEvent, ...] | None:
        """Decode an actual event sequence, one step at a time, checking each concretely."""
        if state.q in self.terminal:
            return ()
        if depth == 0:
            return None
        relation = self.relation
        for after in (state.bound, *relation.upward(state.bound)):
            for target in relation.targets(state.q):
                guard = relation.guards(state.q)[target]
                onward = self.steps.lift(self.reach(depth - 1, target, after),
                                         state.bound, after)
                for step in relation.schema_steps(state.bound, after):
                    enabled = self.steps.freshen(
                        self.steps.ctx.formula(step.enabled(guard)), step.locals, "w")
                    query = self.steps.instantiate(z3.And(enabled, onward),
                                                   state.store.values, state.slice_id)
                    status, model = check(query, timeout_ms=self.timeout_ms)
                    if status != "SAT":
                        continue
                    event = self._decode(step, model, state)
                    result = concrete_step(state, event, self.ctx)
                    if not (result.accepted and result.state.q == target):
                        continue
                    rest = self.witness(result.state, depth - 1)
                    if rest is not None:
                        return (event, *rest)
        return None

    def _decode(self, step, model, state: SliceState) -> RawEvent:
        ctx = self.steps.ctx
        payload: dict[str, Value] = {}
        for register, var in step.ports:
            if register in state.store:
                payload[register] = state.store[register]
            else:
                payload[register] = _canon(ctx.decode(model, var), var.sort)
        locals_ = {}
        for var in step.locals:
            name = var.name.split("@", 2)[2]
            fresh = T.Var(f"{var.name}#w", var.sort, var.kind)
            locals_[name] = _canon(ctx.decode(model, fresh), var.sort)
        return RawEvent(state.slice_id or WITNESS_ID, step.schema, payload, locals_)


def _canon(value: Value, sort: Sort) -> Value:
    if isinstance(value, Decimal):
        return value.normalize() if value == value.to_integral_value() else value
    return value


def initial_state(dfa) -> SliceState:
    return SliceState(dfa.initial, RegisterStore())
