"""The staged monitor of §6.1: a model's string in, a decision with feedback out.

```text
string ─S1─> JSON ─S2─> RawEvent ─S3─> (B', nu') ─S4─> q' ─S5─> commit
         syntax    shape        binding +      labels,    extendability
                                well-formed    delta,
                                               structural
```

Each stage either hands the next one its input or stops with a localized rejection, and
nothing is committed until the last one passes. The stages are ordered by cost *and* by what
they can explain: S1 and S2 point at a character in the reply, S3 at a declaration, S4 and S5
at automaton facts. A malformed event never reaches the solver.

Objectives (plan §7, M9b) are further `CoReach` tables over the policy x objective product.
They answer questions about a slice — "can `A` still happen?", "how soon must it?" — and can
be *required* of a candidate, which then passes S5 only if a completion also meets the goal.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Protocol

from ..core.diagnostics import Diagnostic, DiagnosticError, Span
from ..core.events import END_ACTION, RawEvent, SliceId, show_value
from ..ingest import decode_event
from .concrete_step import E_UNBOUND_USE, StepContext, concrete_step
from .result import Accepted, Decision, Rejection, StepResult
from .slice_state import SliceState, SliceTable, StateId

E_NOT_TERMINAL = "E_NOT_TERMINAL"
E_NO_COMPLETION = "E_NO_COMPLETION"
E_SOLVER_UNKNOWN = "E_SOLVER_UNKNOWN"
E_OBJECTIVE_UNREACHABLE = "E_OBJECTIVE_UNREACHABLE"
E_UNKNOWN_OBJECTIVE = "E_UNKNOWN_OBJECTIVE"

#: S1 owns the JSON layer's codes; everything else the decoder reports is S2.
_SYNTAX_CODES = frozenset({"E_JSON_SYNTAX", "E_JSON_DEPTH", "E_DUPLICATE_KEY"})


class Extendability(Protocol):
    """S5. `exact` is false for an over-approximation, which may only be used to *accept*.

    `check` answers True (a compliant completion exists), False (none does), or None (the
    solver gave up) — and None is never read as either.
    """

    exact: bool

    def check(self, state: SliceState) -> bool | None: ...


@dataclass(frozen=True)
class Deadline:
    """The smallest `k <= k_max` with `WithinK(A, k)` satisfiable.

    `k is None` means no registered `k` works — with `unknown` false that is a real "not
    within k_max". `unknown` true means the solver gave up on some smaller `k`, so the answer
    is not the smallest one and must not be reported as a deadline.
    """

    label: str
    k: int | None
    unknown: bool = False


@dataclass(frozen=True)
class StructuralExtendability:
    """S4's free check standing in for S5 until `CoReach` exists (M8).

    Backward reachability of a terminal state, ignoring data. One-sided: a `False` here is a
    real rejection, since no data can create a path the graph does not have. A `True` is not
    yet a guarantee — `CoReach` may still find the stored values incompatible — so a monitor
    built on this alone reports `exact = False` rather than pretending.
    """

    viable_states: frozenset[StateId]
    exact: bool = False

    def check(self, state: SliceState) -> bool | None:
        return state.q in self.viable_states

    def viable(self, state: SliceState) -> bool:
        return state.q in self.viable_states


@dataclass
class Monitor:
    """One policy, many slices. `check_candidate` commits only on `ACCEPT` (spec §7.3)."""

    ctx: StepContext
    extendability: Extendability
    table: SliceTable
    #: S4: states from which the automaton graph reaches a legal ending at all. A state
    #: outside it is a dead end whatever the data, so it is rejected before any solver call.
    structural: frozenset[StateId] | None = None
    #: Rejections never touch this; it advances only through an accepted candidate.
    history: list[RawEvent] = field(default_factory=list)
    #: Objective id -> exact extendability over that objective's product table.
    objectives: dict[str, Extendability] = field(default_factory=dict)
    #: M9c: explains temporal rejections (`Rejection.feedback`) and tells S3 repairs for the
    #: slice (`explain.repairs`); None leaves them bare.
    explainer: object | None = None

    @property
    def exact(self) -> bool:
        return self.extendability.exact

    def state_of(self, slice_id: SliceId) -> SliceState:
        return self.table.of(slice_id)

    # -- the pipeline ---------------------------------------------------------

    def check_candidate(self, text: str, *, filename: str = "<llm>",
                        require: object | None = None, commit: bool = True) -> StepResult:
        """S1 through S5 over one model reply. Commits on accept, never otherwise.

        `require` names a registered objective (or is one): the candidate is then accepted
        only if some completion also satisfies it, counted from after this event.
        `commit=False` decides without committing even an accepted candidate.
        """
        decoded = self._decode(text, filename)
        if isinstance(decoded, Rejection):
            return decoded
        return self.check_event(decoded, require=require, commit=commit)

    def would_accept(self, event: RawEvent, *, require: object | None = None) -> StepResult:
        """The full decision for `event`, committing nothing even if it is accepted."""
        return self.check_event(event, require=require, commit=False)

    def check_event(self, event: RawEvent, *, require: object | None = None,
                    commit: bool = True) -> StepResult:
        """S3 onward, for an event that is already typed."""
        goal = None
        if require is not None:
            goal = self.objectives.get(objective_id(require))
            if goal is None:
                raise KeyError(self._unknown_objective(require))
        if event.action == END_ACTION:
            return self.end_slice(event) if commit else self._end_verdict(event)
        before = self.table
        stepped = concrete_step(self.state_of(event.slice_id), event, self.ctx)
        if not stepped.accepted:
            assert self.table is before        # rejection may not mutate
            return self._repaired(stepped, event)

        successor: SliceState = stepped.state
        # S4: free. No path in the graph means no completion, whatever the data.
        if self.structural is not None and successor.q not in self.structural:
            return self._explained(_temporal(
                event, successor,
                "no sequence of actions can reach a legal ending from here", "S4"),
                event, successor)
        # S5: the data-aware question, answered by the offline CoReach table. With game
        # tables (F6) the decision also reads the state before and the action.
        check_step = getattr(self.extendability, "check_step", None)
        verdict = (self.extendability.check(successor) if check_step is None else
                   check_step(self.state_of(event.slice_id), event.action, successor))
        assert self.table is before
        if verdict is None:
            return _unknown(event)
        if verdict is False:
            why = ("the values already stored rule out every completion"
                   if getattr(self.extendability, "reason", None) != "game" else
                   "some answer to it would rule out every completion, and another move "
                   "keeps one guaranteed whatever the answers")
            return self._explained(_temporal(event, successor, why, "S5"), event, successor)
        if goal is not None:
            reached = goal.check(successor)
            assert self.table is before
            if reached is None:
                return _unknown(event)
            if reached is False:
                name = objective_id(require)
                return Rejection(
                    Decision.REJECT_TEMPORAL,
                    (Diagnostic(E_OBJECTIVE_UNREACHABLE,
                                f"after {event.action}, a compliant completion exists but "
                                f"none satisfies {name}{_stored(successor)}",
                                event.span),),
                    repairs=(f"choose an action after which {name} can still be met",),
                    stage="S5")

        if commit:
            self.table = self.table.with_slice(event.slice_id, successor)
            self.history.append(event)
        return stepped

    def _repaired(self, rejection: Rejection, event: RawEvent) -> Rejection:
        """An S3 rejection's repairs told for its slice (`explain.repairs`), when the monitor
        explains. Reads the committed state; never changes it."""
        if self.explainer is None:
            return rejection
        from ..explain.repairs import refine
        state = self.state_of(event.slice_id)
        refined = refine(self.explainer.policy, state, event, rejection,
                         detail=getattr(self.explainer, "detail", False))
        if E_UNBOUND_USE in refined.codes and getattr(self.explainer, "explain_unbound", False):
            register = _unbound_register(self.explainer.policy, state, event)
            if register is not None:
                # Where the call can still go: the paper's fixed-depth answer, for S3a.
                before = self.table
                refined = replace(refined,
                                  feedback=self.explainer.unbound(state, event, register))
                assert self.table is before
        return refined

    def _explained(self, rejection: Rejection, event: RawEvent,
                   successor: SliceState) -> Rejection:
        """Attach M9c feedback. Reads the committed state; never changes it."""
        if self.explainer is None:
            return rejection
        before = self.table
        feedback = self.explainer.explain(str(rejection.decision), rejection.stage,
                                          self.state_of(event.slice_id), event, successor)
        assert self.table is before
        return replace(rejection, feedback=feedback)

    def _end_verdict(self, event: RawEvent) -> StepResult:
        """A local End's decision without closing the slice."""
        table, history = self.table, len(self.history)
        result = self.end_slice(event)
        self.table = table
        del self.history[history:]
        return result

    def end_slice(self, event: RawEvent) -> StepResult:
        """Local End: terminate one sequence, only where it may legally terminate.

        The same test as global End, applied to one slice: `Terminal(q)`, never `CoReach` —
        once End is emitted there is no suffix left to rely on. Since policies never relate
        different ids (spec §2.1), ending a slice early gives it exactly the word `u . End`
        it would have had under a global End, so no other slice is affected.

        The id may be reused: its next event starts a new sequence from the initial state
        with no registers bound, exactly as a never-seen id would.
        """
        state = self.state_of(event.slice_id)
        if state.q not in self.ctx.dfa.terminal_states():
            rejection = Rejection(
                Decision.REJECT_END,
                (Diagnostic(E_NOT_TERMINAL,
                            f"sequence {event.slice_id!r} cannot end here: it still owes an "
                            f"action{_stored(state)}", event.span),),
                repairs=("finish what this sequence started before ending it",),
                stage="End")
            if self.explainer is not None and hasattr(self.explainer, "ending"):
                # The shortest ways to finish, then End (the paper's refused `eog`).
                rejection = replace(rejection, feedback=self.explainer.ending(state))
            return rejection
        self.table = self.table.close(event.slice_id)
        self.history.append(event)
        return Accepted(state, frozenset({END_ACTION}))

    def check_end(self) -> StepResult:
        """Global `End`: every slice still open must terminate *here* (spec §7.4).

        Sequences finished by a local End already terminated and are not asked again; an
        id reused after its End is asked about its new sequence only.

        `Terminal(q)` per slice, never `CoReach` — co-reachability may rely on a suffix that
        no longer exists once `End` has been emitted.
        """
        terminal = self.ctx.dfa.terminal_states()
        offenders = [(sid, st) for sid, st in sorted(self.table.states.items())
                     if st.q not in terminal]
        if offenders:
            return Rejection(
                Decision.REJECT_END,
                tuple(Diagnostic(E_NOT_TERMINAL,
                                 f"sequence {sid!r} cannot end here: it still owes an "
                                 f"action{_stored(st)}",
                                 Span.unknown()) for sid, st in offenders),
                repairs=("each open slice still owes an action before the run can close",))
        return Accepted(self.table)

    # -- objectives (M9b) ----------------------------------------------------

    def add_objective(self, name: str, extendability: Extendability,
                      labels: frozenset[str] = frozenset()) -> None:
        """Register an objective's table; S4 then also evaluates the labels it reads."""
        self.objectives[name] = extendability
        self.ctx = self.ctx.with_labels(frozenset(labels))

    def possible(self, slice_id: SliceId, objective: object) -> bool | None:
        """Does some compliant completion of this slice satisfy the objective?

        Asked of the slice as committed: the objective starts after its last event. None
        means the solver gave up, and is neither yes nor no.
        """
        name = objective_id(objective)
        if name not in self.objectives:
            raise KeyError(self._unknown_objective(objective))
        return self.objectives[name].check(self.state_of(slice_id))

    def deadline(self, slice_id: SliceId, label: str, k_max: int) -> Deadline:
        """The smallest `k <= k_max` such that label `label` can occur within `k` events.

        Scans upward, which is exact because `WithinK(A, k)` is monotone in `k`. Every
        `WithinK(label, k)` for `k <= k_max` must be registered.
        """
        unknown = False
        for k in range(k_max + 1):
            answer = self.possible(slice_id, f"WithinK({label},{k})")
            if answer is None:
                unknown = True
            elif answer:
                return Deadline(label, k, unknown)
        return Deadline(label, None, unknown)

    def _unknown_objective(self, objective: object) -> str:
        known = ", ".join(sorted(self.objectives)) or "none"
        return (f"{E_UNKNOWN_OBJECTIVE}: {objective_id(objective)!r} is not registered "
                f"with this monitor (registered: {known})")

    def memo_stats(self) -> dict[str, object]:
        """O0 counters per table: `Trivial` for S5, then each objective by id."""
        out = {}
        for name, ext in [("Trivial", self.extendability), *sorted(self.objectives.items())]:
            memo = getattr(ext, "memo", None)
            if memo is not None:
                out[name] = memo.stats
        return out

    # -- S1 / S2 --------------------------------------------------------------

    def _decode(self, text: str, filename: str) -> RawEvent | Rejection:
        try:
            return decode_event(text, self.ctx.policy, filename=filename)
        except DiagnosticError as exc:
            syntax = any(d.code in _SYNTAX_CODES for d in exc.diagnostics)
            decision = Decision.REJECT_SYNTAX if syntax else Decision.REJECT_SHAPE
            # The decoder's notes already carry the repair and are rendered with the
            # diagnostic, so lifting them into `repairs` would only print them twice.
            return Rejection(decision, exc.diagnostics)


def objective_id(objective: object) -> str:
    """Objectives are registered by id; accept either the id or the objective itself."""
    return objective if isinstance(objective, str) else objective.id


def _unknown(event: RawEvent) -> Rejection:
    return Rejection(
        Decision.UNKNOWN_SOLVER,
        (Diagnostic(E_SOLVER_UNKNOWN,
                    "the solver could not decide whether a completion exists",
                    event.span),),
        repairs=("this is a resource limit, not a policy violation; retry, or "
                 "raise the solver timeout",))


def _stored(state: SliceState) -> str:
    """The slice's stored values, for a message. Never the automaton state: the generator
    knows the values it sent, and the state number is the monitor's business."""
    if not state.store.values:
        return ""
    values = ", ".join(f"{name}={show_value(value)}"
                       for name, value in sorted(state.store.values.items()))
    return f" (stored values: {values})"


def _temporal(event: RawEvent, state: SliceState, why: str, stage: str) -> Rejection:
    return Rejection(
        Decision.REJECT_TEMPORAL,
        (Diagnostic(E_NO_COMPLETION, f"after {event.action}, {why}{_stored(state)}",
                    event.span),),
        repairs=("choose a different action, or different values for the registers this "
                 "action would bind: registers are write-once and cannot be changed later",),
        stage=stage)


def build(policy, compiled, *, extendability: Extendability | None = None,
          exact: bool = True, timeout_ms: int | None = 5000, memo: bool = True,
          memo_capacity: int = 4096, objectives: tuple = (), explain: bool = False,
          explain_k_max: int = 5, explain_paths: int = 5,
          explain_budget_ms: int | None = None) -> Monitor:
    """A monitor over a checked policy and its compiled automaton.

    `exact=True` (the default) computes the offline `CoReach` table, so S5 is exact.
    `exact=False` keeps only the structural check — cheaper to build, one-sided, and it says
    so through `monitor.exact`.

    `memo` puts O0 in front of every table; answers are identical with it off. Each entry
    of `objectives` (`Eventually`, `WithinK`, ...) gets its own product table (M9b).

    `explain=True` attaches M9c feedback to every temporal rejection: the blocking values,
    what the state owes, one-step alternatives, and where the rejected action can still go
    (within `explain_k_max` events, at most `explain_paths` paths). It needs the exact table.
    """
    from ..automata.analysis import can_reach_terminal

    dfa = compiled.dfa
    structural = can_reach_terminal(dfa)

    def exact_over(table) -> Extendability:
        from ..offlineProcessor.table import CoReachExtendability, QueryMemo
        return CoReachExtendability(table, timeout_ms,
                                    memo=QueryMemo(table, memo_capacity) if memo else None)

    if extendability is None:
        if exact:
            from ..offlineProcessor.channel import coreach_for
            extendability = exact_over(coreach_for(policy, dfa))
        else:
            extendability = StructuralExtendability(structural)
    # S4 evaluates only the labels something reads: the formula's, then each objective's.
    read = getattr(policy, "formula_propositions", None)
    ctx = StepContext(policy, dfa, evaluated=read)
    monitor = Monitor(ctx, extendability, SliceTable(dfa.initial),
                      structural=structural)
    if objectives:
        from ..offlineProcessor.objective import compute_objective
        for objective in objectives:
            monitor.add_objective(objective.id,
                                  exact_over(compute_objective(policy, dfa, objective)),
                                  objective.labels)
    if explain:
        table = getattr(extendability, "table", None)
        if table is None:
            raise ValueError("explanations need the exact CoReach table (exact=True)")
        from ..explain import Explainer
        monitor.explainer = Explainer(policy, dfa, table, k_max=explain_k_max,
                                      max_paths=explain_paths, timeout_ms=timeout_ms,
                                      budget_ms=explain_budget_ms)
    return monitor


def _unbound_register(policy, state: SliceState, event: RawEvent) -> str | None:
    """The first register `event` reads (a ↑ port) that the slice has not stored yet."""
    from ..core.ports import BIND, EXTEND
    schema = policy.event_table.get(event.action)
    if schema is None:
        return None
    return next((p.register for p in schema.signature.ports
                 if p.mode not in (BIND, EXTEND) and p.register not in state.store), None)
