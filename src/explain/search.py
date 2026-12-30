"""The symbolic search the explanations are built on: moves, prefixes, and decoding.

A *move* is one `(action, letter)` from a policy state: the schema, the letter it produces
over `AP_Phi`, the edge that letter takes, and the mask after it. Its formula is the event's
well-formedness and ports plus the exact letter condition, so a model of it is an event that
really produces that letter and really takes that edge.

A *prefix* is a sequence of moves kept symbolic: each move's locals are freshened by depth,
and a register bound along the prefix is read through the `y@r` it was bound to (`lift`).
A prefix is only extended when `prefix ∧ Table[q', B']` is satisfiable for the table that
says what must still be possible — plain extendability for one step, `WithinK` for a path —
so every node the search keeps leads to an answer and it never backtracks out of a dead end.
Keeping the prefix symbolic, rather than fixing values move by move, is what makes the search
complete over action sequences: a value chosen early can never rule out a later sequence.

**Lists (M14).** The relation comes from `channel.relation_for`, so a list policy gets the
slot registers and prefix-filled masks. A `+L` event on a list has one move (F3: it fills the
next slot); on a `set` it has a move per successor mask — the value already present (mask
unchanged) or fresh (it fills the next slot) — each carrying its own condition, so the
solver keeps whichever the values allow. The offered value is a
variable of the event, like a local: freshened per depth, and decoded into the payload.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

import z3

from ..core import theory_ast as T
from ..core.events import RawEvent, Value
from ..offlineProcessor.baseline import WITNESS_ID, _canon
from ..offlineProcessor.channel import relation_for
from ..offlineProcessor.letters import ActionLetters, Letter
from ..offlineProcessor.step_relation import Mask, SchemaStep, StepRelation
from ..offlineProcessor.symbolic import Z3Steps
from ..offlineProcessor.table import CoReachTable, check
from ..onlineProcessor.concrete_step import StepContext, concrete_step
from ..onlineProcessor.slice_state import SliceState


@dataclass
class Budget:
    """Time and solver calls an explanation may spend. `UNKNOWN`s are counted, not hidden."""

    deadline: float | None = None
    timeout_ms: int | None = None
    solver_calls: int = 0
    unknown: int = 0
    #: Satisfiable prefixes that led to no path. The pruning tables make this 0; a test
    #: holds the search to it, since a looser table would still give correct answers.
    dead_ends: int = 0

    @classmethod
    def of(cls, budget_ms: int | None, timeout_ms: int | None) -> Budget:
        deadline = None if budget_ms is None else time.monotonic() + budget_ms / 1000
        return cls(deadline, timeout_ms)

    def exhausted(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline

    def timeout(self) -> int | None:
        if self.deadline is None:
            return self.timeout_ms
        left = max(1, int((self.deadline - time.monotonic()) * 1000))
        return left if self.timeout_ms is None else min(left, self.timeout_ms)


def offered(step: SchemaStep) -> tuple[T.Var, ...]:
    """The values `step`'s `+L` ports offer: chosen by the event, so freshened like locals."""
    return tuple(var for _, var in step.ports if var.kind == T.LOCAL)


@dataclass(frozen=True)
class Move:
    action: str
    letter: Letter
    step: SchemaStep
    source: int
    target: int

    @property
    def before(self) -> Mask:
        return self.step.before

    @property
    def after(self) -> Mask:
        return self.step.after


@dataclass(frozen=True)
class Found:
    """A concrete event sequence the search decoded, replayed through `concrete_step`."""

    moves: tuple[Move, ...]
    events: tuple[RawEvent, ...]
    #: Every declared label each event carries (hidden `@` labels included), and its edge.
    labels: tuple[frozenset[str], ...]
    edges: tuple[tuple[int, int], ...]
    final: SliceState

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(e.action for e in self.events)


@dataclass
class Stepper:
    """Moves and one-step queries for one policy (with its hidden labels) and automaton."""

    policy: object
    dfa: object
    letters: ActionLetters
    relation: StepRelation = field(init=False)
    steps: Z3Steps = field(init=False)
    #: Steps concretely over *every* declared label, so what is reported is the full letter.
    full: StepContext = field(init=False)

    def __post_init__(self) -> None:
        self.relation = relation_for(self.policy, self.dfa)
        self.steps = Z3Steps(self.relation)
        self.full = StepContext(self.policy, self.dfa)
        self._moves: dict[tuple[int, Mask], tuple[Move, ...]] = {}
        #: Keep as many of the explained event's values as can hold, giving them up one at a
        #: time (`Explainer.detail`); off, they are given up all at once.
        self.keep_most = False

    def moves(self, q: int, mask: Mask) -> tuple[Move, ...]:
        key = (q, frozenset(mask))
        if key not in self._moves:
            out = []
            for schema in sorted(self.policy.events, key=lambda s: s.name):
                for after in self.relation.successors(schema, frozenset(mask)):
                    step = self.relation.schema_step(schema, frozenset(mask), after)
                    if step is None:
                        continue
                    for letter in self.letters.of(schema.name):
                        target = self.letters.edge(self.dfa, q, letter)
                        out.append(Move(schema.name, letter, step, q, target))
            self._moves[key] = tuple(out)
        return self._moves[key]

    # -- formulas ------------------------------------------------------------------------

    def move_formula(self, move: Move, tag: str, base: Mask):
        """The move as a Z3 formula, locals freshened by `tag`, read from mask `base`."""
        own = {name for name in move.step.labels if name in self.letters.relevant}
        parts = [move.step.relation]
        for name in sorted(own):
            formula = move.step.labels[name]
            parts.append(formula if name in move.letter else T.Not(formula))
        expr = self.steps.ctx.formula(T.conjoin(*parts))
        expr = self.steps.freshen(expr, (*move.step.locals, *offered(move.step)), tag)
        return self.steps.lift(expr, base, move.before)

    def onward(self, table: CoReachTable, q: int, after: Mask, base: Mask):
        """`table` entered at policy state `q` with mask `after`, read from mask `base`."""
        return self.steps.lift(table.template(q, after), base, after)

    def pins(self, move: Move, tag: str, state: SliceState,
             prefer: Mapping[str, Value] | None, target: RawEvent | None) -> list:
        """Equalities that keep a move's values to the refused event's: each register it
        binds and the slice does not hold yet, to the value `prefer` gives it; and, for the
        move that is the refused event (`target`), its locals and offered values too."""
        ctx = self.steps.ctx
        out = []

        def pin(var: T.Var, value) -> None:
            try:
                out.append(ctx.formula(T.Cmp("==", var, T.Const(value, var.sort))))
            except Exception:                    # a value the theory cannot hold: no pin
                pass

        for register, var in move.step.ports:
            if var.kind == T.LOCAL:
                if target is not None and register in target.payload:
                    pin(T.Var(f"{var.name}#{tag}", var.sort, var.kind), target.payload[register])
            elif register not in state.store and prefer and register in prefer:
                pin(self.relation.y(register), prefer[register])
        if target is not None:
            for var in move.step.locals:
                name = var.name.split("@", 2)[2]
                if name in target.locals:
                    pin(T.Var(f"{var.name}#{tag}", var.sort, var.kind), target.locals[name])
        return out

    def solve(self, conjuncts, state: SliceState, budget: Budget):
        query = self.steps.instantiate(z3.And(*conjuncts), state.store.values,
                                       state.slice_id)
        if z3.is_false(query):
            return "UNSAT", None
        budget.solver_calls += 1
        status, model = check(query, timeout_ms=budget.timeout())
        if status == "UNKNOWN":
            budget.unknown += 1
        return status, model

    # -- decoding ------------------------------------------------------------------------

    def decode(self, moves: tuple[Move, ...], tags: tuple[str, ...], model,
               state: SliceState) -> Found | None:
        """Turn a model into events and replay them; None if the replay disagrees."""
        ctx = self.steps.ctx
        events, labels, edges = [], [], []
        current = state
        for move, tag in zip(moves, tags, strict=True):
            payload: dict[str, Value] = {}
            for register, var in move.step.ports:
                if var.kind == T.LOCAL:              # a `+L` port's offered value
                    fresh = T.Var(f"{var.name}#{tag}", var.sort, var.kind)
                    payload[register] = _canon(ctx.decode(model, fresh), var.sort)
                elif register in state.store:
                    payload[register] = state.store[register]
                else:
                    var = self.relation.y(register)
                    payload[register] = _canon(ctx.decode(model, var), var.sort)
            locals_ = {}
            for var in move.step.locals:
                name = var.name.split("@", 2)[2]
                fresh = T.Var(f"{var.name}#{tag}", var.sort, var.kind)
                locals_[name] = _canon(ctx.decode(model, fresh), var.sort)
            event = RawEvent(state.slice_id or WITNESS_ID, move.action, payload, locals_)
            result = concrete_step(current, event, self.full)
            if not result.accepted or result.state.q != move.target:
                return None
            events.append(event)
            labels.append(result.labels)
            edges.append((current.q, result.state.q))
            current = result.state
        return Found(moves, tuple(events), tuple(labels), tuple(edges), current)

    # -- the search ----------------------------------------------------------------------

    def search(self, state: SliceState, depth: int,
               onward: Callable[[Move, int], CoReachTable | None],
               goal: Callable[[Move], bool], budget: Budget, *,
               prefer: Mapping[str, Value] | None = None, target: RawEvent | None = None,
               strict: bool = False) -> Iterator[Found]:
        """Depth-first over symbolic prefixes of at most `depth` moves.

        `onward(move, remaining)` names the table that must hold after `move` when
        `remaining` more moves are allowed (None prunes the move), or gives the condition
        itself (`exact.Condition`, already read from `state`'s mask). A move satisfying `goal`
        ends a path. Yields every path found, in move order, until the caller stops.

        `prefer` (register -> value) and `target` (the refused event, matched by the goal
        move) keep the values to the event being explained (`pins`): tried first, and given
        up for a move only when they cannot hold there (with `keep_most`, one at a time
        before all of them, so that as many as can hold are kept) — unless `strict`, when
        such a move is not taken at all (a path then ends in exactly `target`).
        """
        base = state.bound

        def solve(prefix, formula, condition, move, tag):
            extra = self.pins(move, tag, state, prefer, target if goal(move) else None)
            status, model = self.solve([*prefix, formula, condition, *extra], state, budget)
            if status == "SAT" or not extra or strict:
                return status, model
            if self.keep_most and len(extra) > 1:     # give up one value, keep the others
                for i in range(len(extra)):
                    status, model = self.solve(
                        [*prefix, formula, condition, *extra[:i], *extra[i + 1:]], state,
                        budget)
                    if status == "SAT":
                        return status, model
            return self.solve([*prefix, formula, condition], state, budget)

        def extend(q: int, mask: Mask, prefix, moves, tags, level: int):
            if budget.exhausted():
                return
            remaining = depth - level - 1
            for move in self.moves(q, mask):
                table = onward(move, remaining)
                if table is None:
                    continue
                tag = f"e{level}"
                formula = self.move_formula(move, tag, base)
                condition = (table.expr if hasattr(table, "expr")     # `exact.Condition`
                             else self.onward(table, move.target, move.after, base))
                status, model = solve(prefix, formula, condition, move, tag)
                if status != "SAT":
                    continue
                path, path_tags = (*moves, move), (*tags, tag)
                if goal(move):
                    found = self.decode(path, path_tags, model, state)
                    if found is None:
                        budget.dead_ends += 1
                    else:
                        yield found
                elif remaining > 0:
                    produced = False
                    for found in extend(move.target, move.after, [*prefix, formula],
                                        path, path_tags, level + 1):
                        produced = True
                        yield found
                    if not produced and not budget.exhausted():
                        budget.dead_ends += 1
                else:
                    budget.dead_ends += 1

        yield from extend(state.q, state.bound, [], (), (), 0)
