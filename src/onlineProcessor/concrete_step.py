"""`CONCRETE_STEP` — stages S3 and S4 of §6.1, in the order spec §4.3 mandates.

This is the *definition* of the system's semantics: the symbolic step relation (M6) and the
layered `CoReach` (M8) are both judged against it, so it gets no cleverness at all.

The order of the stages is load-bearing. Registers are updated (S3a) before `well_formed`
and the label conditions are evaluated (S3b, S4), because both read the **post-update**
valuation `nu'` — spec §4.3's `Match_A(e, B, nu, B', nu')`. A `↓amount` port on a first
binding therefore sees the incoming payload value inside its own `well_formed`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..core import theory_ast as T
from ..core.diagnostics import Diagnostic, Span
from ..core.evaluate import EvaluationError, eval_formula
from ..core.events import RawEvent, Value, show_value
from ..core.policy import PLAIN_SLICE_KEY, slice_value
from ..core.ports import BIND, EXTEND
from ..core.theory_pretty import render
from .result import Accepted, Decision, Rejection, StepResult
from .slice_state import ListFull, RegisterStore, SliceState, WriteOnceViolation

END = "End"

# Error codes for the stages this module owns.
E_UNKNOWN_ACTION = "E_UNKNOWN_ACTION"
E_REBIND_CONFLICT = "E_REBIND_CONFLICT"
E_UNBOUND_USE = "E_UNBOUND_USE"
E_NOT_WELL_FORMED = "E_NOT_WELL_FORMED"
E_END_IS_NOT_AN_EVENT = "E_END_IS_NOT_AN_EVENT"
E_LIST_FULL = "E_LIST_FULL"
E_SLICE_ID = "E_SLICE_ID"


@dataclass(frozen=True)
class StepContext:
    """Everything a step needs: the schemas, the labels and the automaton.

    `evaluated` is the set of labels S4 computes; None means every declared label, which is
    what the oracles use so they cannot share a pruning mistake. A label left out of a letter
    reads as *false*, so the set must cover every label the automaton reads — checked here,
    because getting it wrong is silent (M9c.0).
    """

    policy: object       # CheckedPolicy, or an artifact's PolicyView
    dfa: object          # SymbolicDFA
    evaluated: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if self.evaluated is None:
            return
        missing = self.dfa.read_propositions() - self.evaluated - {END}
        if missing:
            raise ValueError(
                f"the automaton reads {', '.join(sorted(missing))}, which S4 would not "
                "evaluate; a label never computed would silently read as false")

    def with_labels(self, labels: frozenset[str]) -> StepContext:
        """The same context, also evaluating `labels` (e.g. an objective's)."""
        if self.evaluated is None:
            return self
        return replace(self, evaluated=self.evaluated | labels)


def environment(formula: T.Formula, event: RawEvent,
                store: RegisterStore) -> dict[T.Var, Value]:
    """Bind a checked formula's free variables from an event and the post-update store.

    `eval_formula` is keyed by typed `T.Var`, not by field name, and this is the only place
    that decides what a register denotes: a register variable reads `nu'`, so it is the
    *post-update* value, and a local reads the event's local payload.

    There is deliberately **no fallback to the raw payload** for a register. Reading the
    payload would give the same answer today — S3a has already forced every port value to
    agree with the store — but it would make the store non-authoritative, so swapping `nu'`
    for `nu` here would stop changing behaviour and the ordering this function exists to
    enforce would no longer be testable. The store is the only source.
    """
    env: dict[T.Var, Value] = {}
    for var in T.free_vars(formula):
        if var.kind == T.SLICE:
            env[var] = slice_value(event.slice_id, var.name)
        elif var.kind == T.LIST:
            env[var] = store.list_values(var.name)     # post-update, like a register
        elif var.kind == T.REGISTER:
            # S3a guarantees this: the type checker restricts register names in these
            # formulas to the declaration's port list, and every port is bound or checked.
            env[var] = store[var.name]
        elif var.name in event.locals:
            env[var] = event.locals[var.name]
    return env


def conjuncts(formula: T.Formula) -> tuple[T.Formula, ...]:
    """Flatten a top-level conjunction, so a failure names the clause that failed."""
    if isinstance(formula, T.And):
        return tuple(c for operand in formula.operands for c in conjuncts(operand))
    return (formula,)


def concrete_step(state: SliceState, event: RawEvent, ctx: StepContext) -> StepResult:
    """`(q, B, nu)` + a typed event -> the committed successor, or a localized rejection."""
    if state.slice_id and event.slice_id != state.slice_id:
        # `id` is read from the event here and from the state offline; letting them differ
        # would make the concrete and symbolic semantics disagree silently.
        raise ValueError(f"event for slice {event.slice_id!r} stepped on slice "
                         f"{state.slice_id!r}")
    key = getattr(ctx.policy, "slice_key", PLAIN_SLICE_KEY)
    # `id : String` keeps the behaviour the plain id always had: no check here.
    problem = None if key == PLAIN_SLICE_KEY else key.problem(event.slice_id)
    if problem is not None:
        # Checked before anything else: every formula and every table entry reads the id
        # with the sorts the policy declared for it.
        return _reject(Decision.REJECT_SHAPE, E_SLICE_ID, problem, event.span,
                       f"the policy declares id : {key.describe()}")
    schema = getattr(ctx.policy, "event_table", {}).get(event.action)
    if event.action == END:
        return _reject(Decision.REJECT_SHAPE, E_END_IS_NOT_AN_EVENT,
                       "End is not an event", event.span,
                       "terminate the run instead of emitting an End action")
    if schema is None:
        return _reject(Decision.REJECT_SHAPE, E_UNKNOWN_ACTION,
                       f"no event named {event.action!r} is declared", event.span)

    # -- S3a: register bind / use (spec §4.2) ------------------------------------
    store = state.store
    for port in schema.signature.ports:
        name = port.register
        offered = event.payload.get(name)
        if port.mode not in (BIND, EXTEND) and name not in state.store:
            # a read of a register nothing has bound: refused whatever the payload offers
            # (a caller may not even know a value yet)
            binders = [s.name for s in getattr(ctx.policy, "events", ())
                       if any(p.mode == BIND and p.register == name for p in s.signature.ports)]
            return _reject(
                Decision.REJECT_BINDING, E_UNBOUND_USE,
                f"{port} reads {name}, which nothing has bound in this slice yet",
                event.where(name),
                f"an event binding {name} must come first: "
                + ", ".join(f"{b}({name})" for b in binders) if binders else
                f"an event binding {name} (a ↓{name} port) must come first")
        if offered is None:
            return _reject(Decision.REJECT_SHAPE, E_UNKNOWN_ACTION,
                           f"payload has no field {name!r} for port {port}", event.span)
        if port.mode == EXTEND:                  # M14; no list-free policy has this port
            _, capacity = ctx.policy.list_table[name]
            try:
                store = store.extend(name, offered, capacity, ctx.policy.is_set(name))
            except ListFull:
                held = ", ".join(show_value(v) for v in store.list_values(name))
                return _reject(
                    Decision.REJECT_BINDING, E_LIST_FULL,
                    f"{name} already holds {capacity} values ({held}) in this slice, and "
                    f"this event adds {show_value(offered)}", event.where(name),
                    (f"a sequence keeps at most {capacity} distinct {name} values: reuse one "
                     "of them, or start a new sequence") if ctx.policy.is_set(name) else
                    (f"a sequence keeps at most {capacity} {name} values, and every event "
                     f"that adds to {name} takes one; start a new sequence"))
        elif port.mode == BIND:
            try:
                store = store.bind(name, offered)
            except WriteOnceViolation:
                return _reject(
                    Decision.REJECT_BINDING, E_REBIND_CONFLICT,
                    f"{name} is already bound to {show_value(state.store[name])} in this "
                    f"slice, and this event offers {show_value(offered)}", event.where(name),
                    f"registers are write-once: use {show_value(state.store[name])} for "
                    f"{name}, or start a new slice id")
        elif state.store[name] != offered:
            return _reject(
                Decision.REJECT_BINDING, E_REBIND_CONFLICT,
                f"{port} reads {name}, which holds {show_value(state.store[name])}, "
                f"but this event offers {show_value(offered)}", event.where(name),
                f"pass {show_value(state.store[name])} for {name}")

    # -- S3b: local well-formedness (spec §4.3 step 3) ---------------------------
    failed = _failing_conjuncts(schema.well_formed, event, store)
    if failed:
        return Rejection(
            Decision.REJECT_LOCAL,
            tuple(Diagnostic(E_NOT_WELL_FORMED,
                             f"{event.action} requires `{text}`, which is false here",
                             event.span if span is None else span,
                             (f"with {values}",) if values else ())
                  for text, span, values in failed),
            repairs=tuple(f"make `{text}` true" for text, _, _ in failed))

    # -- S4: exact labels, then the automaton step (spec §4.3 steps 4-5) ---------
    labels = _labels(ctx, event, store)
    successor = ctx.dfa.step(state.q, labels)
    if successor is None:                      # a complete DFA never does this
        raise AssertionError(
            f"the automaton has no transition from q{state.q} on {sorted(labels)}; "
            "validate() should have rejected an incomplete automaton at compile time")
    return Accepted(state.at(successor, store), frozenset(labels))


def _labels(ctx: StepContext, event: RawEvent, store: RegisterStore) -> frozenset[str]:
    """`Lambda = { A in AP | Match_A(e, B, nu, B', nu') }` — exact, never approximated.

    Exact over `ctx.evaluated`: a label outside it is not computed, which `StepContext`
    only allows when no automaton stepped with this letter reads it.
    """
    fired = set()
    for label in getattr(ctx.policy, "labels", ()):
        if label.matches != event.action:
            continue
        if ctx.evaluated is not None and label.name not in ctx.evaluated:
            continue
        if _holds(label.when, event, store):
            fired.add(label.name)
    return frozenset(fired)


def _holds(formula: T.Formula, event: RawEvent, store: RegisterStore) -> bool:
    try:
        return bool(eval_formula(formula, environment(formula, event, store)))
    except EvaluationError:
        return False


def _failing_conjuncts(formula: T.Formula, event: RawEvent, store: RegisterStore
                       ) -> tuple[tuple[str, Span | None, str], ...]:
    out = []
    for clause in conjuncts(formula):
        env = environment(clause, event, store)
        try:
            holds = bool(eval_formula(clause, env))
        except EvaluationError:
            holds = False
        if not holds:
            out.append((render(clause), _locus(clause, event), _values(env)))
    return tuple(out)


def _locus(clause: T.Formula, event: RawEvent) -> Span | None:
    """Point at the field the clause is about, when it is about exactly one."""
    names = sorted({var.name for var in T.free_vars(clause)})
    spans = [event.where(name) for name in names if event.where(name) != event.span]
    return spans[0] if len(spans) == 1 else None


def _values(env: Mapping[T.Var, Value]) -> str:
    return ", ".join(f"{var.name}={show_value(value)}" for var, value in
                     sorted(env.items(), key=lambda item: item[0].name))


def _reject(decision: Decision, code: str, message: str, span: Span,
            *repairs: str) -> Rejection:
    return Rejection(decision, (Diagnostic(code, message, span),), repairs)


def replay(events: tuple[RawEvent, ...], ctx: StepContext,
           initial: SliceState) -> StepResult:
    """Reconstruct a slice by replaying its committed prefix (spec §7.1)."""
    state = initial
    for event in events:
        result = concrete_step(state, event, ctx)
        if not result.accepted:
            return result
        state = result.state
    return Accepted(state)
