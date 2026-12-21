"""M9c.7 — the one value a temporal rejection explains itself with.

`Feedback` is data, not text: `render_llm.to_json` and `render_llm.to_prose` render the same
value, so the harness may pass it as a tool result or as prose and the facts are identical.

`Explainer` computes it after a rejection, off the acceptance path, under a budget. A piece
the budget or the solver could not finish is listed in `omitted` and left out — never
guessed.

Its offline pieces — the policy with its hidden labels, the letters map, the objective
tables about each action (`Eventually(@A)`, `WithinK(@A, 1..k_max)`) and the structural
obligations — come from one of two places:

* **an artifact** (`src.artifact`, M10): all of them are passed in and nothing is derived.
  A table the artifact does not hold is an error (`MissingTableError`), never built, so an
  explanation never needs the automaton compiler.
* **nothing**: they are derived here, and tables are built on first use (`prepare()` builds
  them all). This is what `artifact.build` calls to fill an artifact.

Besides explaining a rejection, it answers two questions about a slice that has not been
rejected: `guidance` (what may be done now, what is still owed) and `outlook` (how soon can
action `A` happen), so a harness can steer before the model proposes anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar
from dataclasses import dataclass, replace

from ..core.events import RawEvent
from ..offlineProcessor.channel import action_letters_for, with_hidden_labels_for
from ..offlineProcessor.letters import ActionLetters, action_objective, action_objective_id
from ..offlineProcessor.table import CoReachTable
from ..onlineProcessor.concrete_step import concrete_step
from ..onlineProcessor.slice_state import SliceState
from .cascade import UNKNOWN as CASCADE_UNKNOWN
from .cascade import Outcome, cascade
from .core_extract import UNKNOWN as CORE_UNKNOWN
from .core_extract import CoreResult, blocking_values
from .counterfactual import Alternative, alternatives
from .obligations import LetterGraph, Obligations, StoredObligations
from .paths import visible
from .search import Budget, Stepper


@dataclass(frozen=True)
class EndFeedback:
    """A refused `End`: the shortest ways to finish the sequence, each a list of events
    after which `End` is accepted (`depth` events; None when none is found within `k_max`).
    Every path was replayed concretely before it is shown. `owed` is what the state still
    requires (structural, data ignored)."""

    slice_id: object
    depth: int | None
    paths: tuple
    k_max: int
    owed: Obligations | None
    omitted: tuple[str, ...] = ()


@dataclass(frozen=True)
class BindingFeedback:
    """A call refused at S3a because it reads `register` before anything stored it: where the
    call can still go. `exact` are the shortest sequences ending in the refused call itself,
    values and all (the agent makes the same call again afterwards); otherwise `outcome` is
    the fixed-depth answer for its action (`cascade`), its paths keeping the refused call's
    values where they can hold. Every path shown was replayed concretely."""

    #: The S3a repair ("an event binding r must come first") stays; this one adds to it.
    keeps_repairs: ClassVar[bool] = True

    event: RawEvent
    register: str
    exact: tuple = ()
    exact_deadline: int | None = None
    outcome: Outcome | None = None
    omitted: tuple[str, ...] = ()


@dataclass(frozen=True)
class StrategyFeedback:
    """F6, with `Explainer.strategies` over a game artifact: the refusal told as a game.

    `spoiler` is one answer to the refused call after which the agent can no longer force a
    compliant end (None when the call has no response or no answer spoils it). `plan` is the
    strategy that gets the refused call accepted within `k` agent calls whatever the tools
    return (None when no k <= k_max does)."""

    action: str
    spoiler: RawEvent | None
    spoiler_labels: frozenset[str]
    plan: object | None            # `strategy.Strategy`
    k: int | None
    k_max: int
    #: Show what each call and answer of the plan binds (`strategy.binding_text`).
    bindings: bool = False


@dataclass(frozen=True)
class Feedback:
    decision: str
    stage: str
    #: The rejected event, the letter it produced (visible labels) and the edge it took.
    event: RawEvent
    labels: frozenset[str]
    edge: tuple[int, int] | None
    #: S5: the values that rule out every completion. None at S4 (the state is dead
    #: whatever the values) or when omitted.
    blocking: CoreResult | None
    #: What the state the event would lead to owes (structural), and the current one.
    owed_after: Obligations | None
    owed_now: Obligations
    outcome: Outcome | None
    alternatives: tuple[Alternative, ...]
    omitted: tuple[str, ...] = ()
    #: Solver calls spent explaining, and how many of them gave up.
    solver_calls: int = 0
    #: Told with the explainer's `detail` (see `Explainer.detail`).
    detail: bool = False
    #: F6: with `Explainer.strategies` over a game artifact; None otherwise.
    strategy: StrategyFeedback | None = None


@dataclass(frozen=True)
class Guidance:
    """What a slice may do next and what it still owes, before anything is proposed."""

    state: int
    owed: Obligations
    #: Every action (and End) that can be taken now and still completed, one event each.
    alternatives: tuple[Alternative, ...]
    omitted: tuple[str, ...] = ()
    solver_calls: int = 0


class MissingTableError(LookupError):
    """An explanation needs an objective table the artifact was not built with."""


class Explainer:
    def __init__(self, policy, dfa, table: CoReachTable, *, k_max: int = 5,
                 max_paths: int = 5, timeout_ms: int | None = 5000,
                 budget_ms: int | None = None, letters: ActionLetters | None = None,
                 tables: Mapping[str, CoReachTable] | None = None,
                 obligations: Mapping[int, Obligations] | None = None,
                 strategies: bool = False, strategy_depth: int | None = None,
                 strategy_nodes: int = 60, strategy_bindings: bool = False,
                 explain_unbound: bool = True) -> None:
        """`letters`, `tables` and `obligations` are an artifact's; see the module doc.

        With `letters`, `policy` must already carry its hidden labels. With `tables`, no
        table is ever built; `k_max` must not exceed the one they were built for.

        `strategies` (F6, off by default; only over a game table): a refused agent call is
        explained as a game — the answer that spoils it, and the plan (`explain.strategy`)
        that gets it accepted whatever the tools return, cut at `strategy_depth` agent calls
        (None: whole) and `strategy_nodes` nodes — and the valid next actions are the calls
        the strict guard accepts, results left out. `strategy_bindings` also says what each
        call and answer of the plan binds (a set append: a new value, or one already held).
        """
        if letters is None:
            policy = with_hidden_labels_for(policy)
            letters = action_letters_for(policy)
        self.policy = policy
        self.dfa = dfa
        self.table = table
        self.k_max = k_max
        self.max_paths = max_paths
        self.timeout_ms = timeout_ms
        self.budget_ms = budget_ms
        self.letters = letters
        self.stepper = Stepper(self.policy, dfa, self.letters)
        self.graph = (LetterGraph(dfa, self.letters) if obligations is None
                      else StoredObligations(obligations))
        self._stored = tables is not None
        #: Edge parts eliminated once and shared by every table this explainer builds.
        self._letter_qe = None
        self._tables: Mapping[str, CoReachTable] = {} if tables is None else tables
        #: Refusals told in terms of what the call can change (off by default, a guard turns
        #: it on): a false condition also with the values the sequence holds put in, its
        #: values split into the call's own and the held ones; the same call accepted now
        #: offered first, listed, and only when it keeps the refused call's label; and the
        #: refused call's own values kept in an alternative wherever they can hold.
        self.detail = False
        self.strategies = bool(strategies) and getattr(table, "semantics", "coop") == "game"
        self.strategy_depth = strategy_depth
        self.strategy_nodes = strategy_nodes
        self.strategy_bindings = bool(strategy_bindings)
        #: A call refused for reading a register nothing stored yet (S3a) also gets where it
        #: can still go (`unbound`); off, that refusal keeps only its "bind it first" repair.
        self.explain_unbound = bool(explain_unbound)
        self._builder = None

    @property
    def detail(self) -> bool:
        return self._detail

    @detail.setter
    def detail(self, on: bool) -> None:
        self._detail = bool(on)
        self.stepper.keep_most = bool(on)

    # -- tables ---------------------------------------------------------------------------

    @property
    def tables(self) -> Mapping[str, CoReachTable]:
        """The objective tables held so far, by objective id."""
        return self._tables

    def objective_table(self, action: str, k: int | None = None) -> CoReachTable:
        """`Eventually(@A)` (k None) or `WithinK(@A, k)`: stored, or built on first use."""
        key = action_objective_id(action, k)
        if key not in self._tables:
            if self._stored:
                raise MissingTableError(
                    f"the artifact holds no {key} table; rebuild it with k_max >= "
                    f"{k or 0} (it was asked for from an explainer with k_max={self.k_max})")
            from ..offlineProcessor.objective import compute_objective
            from ..offlineProcessor.symbolic import LetterQE
            objective = action_objective(self.policy, action, k)
            assert objective.id == key, (objective.id, key)
            if self._letter_qe is None:
                self._letter_qe = LetterQE(self.policy)
            self._tables[key] = compute_objective(self.policy, self.dfa, objective,
                                                  plain=self.table,
                                                  letter_qe=self._letter_qe)
        return self._tables[key]

    def prepare(self, actions=None) -> None:
        for action in sorted(actions or self.policy.event_table):
            self.objective_table(action)
            for k in range(1, self.k_max + 1):
                self.objective_table(action, k)

    def ask(self, table: CoReachTable, state: SliceState, budget: Budget) -> str:
        if budget.exhausted():
            return "UNKNOWN"
        budget.solver_calls += 1
        answer = table.query(state.q, state.store.values, state.slice_id,
                             timeout_ms=budget.timeout())
        if answer == "UNKNOWN":
            budget.unknown += 1
        return answer

    # -- before anything is proposed ------------------------------------------------------

    def guidance(self, state: SliceState) -> Guidance:
        """Every action that can be taken from `state` and still completed, and what the
        state owes. The same one-step search as a rejection's alternatives."""
        budget = Budget.of(self.budget_ms, self.timeout_ms)
        omitted: list[str] = []
        alts = alternatives(self.stepper, self.table, state, None, None, budget)
        if budget.unknown or budget.exhausted():
            omitted.append("alternatives (incomplete)")
        return Guidance(state.q, self.graph.at(state.q), alts, tuple(omitted),
                        budget.solver_calls)

    def outlook(self, state: SliceState, action: str) -> Outcome | None:
        """How soon `action` can happen from `state`: the cascade of a rejection, asked
        directly. None when the solver or the budget could not decide it."""
        if action not in self.policy.event_table:
            raise KeyError(f"no event named {action!r} is declared")
        budget = Budget.of(self.budget_ms, self.timeout_ms)
        alts = alternatives(self.stepper, self.table, state, None, None, budget)
        outcome = cascade(self, state, action, alts, budget)
        return None if outcome.kind == CASCADE_UNKNOWN else outcome

    def ending(self, state: SliceState) -> EndFeedback:
        """Why `End` is refused at `state`, told as the shortest ways to finish: iterative
        deepening from the fewest events the obligations allow up to `k_max`, each path
        replayed concretely and kept only when it lands where `End` is accepted."""
        from .paths import paths_to_end
        budget = Budget.of(self.budget_ms, self.timeout_ms)
        owed = self.graph.at(state.q)
        terminal = self.dfa.terminal_states()
        start = max(1, owed.min_dist or 1) if owed is not None else 1
        omitted: list[str] = []
        for depth in range(start, self.k_max + 1):
            if budget.exhausted():
                omitted.append("paths (budget)")
                break
            found = paths_to_end(self, state, depth, budget, self.max_paths)
            kept = tuple(p for p in found if self._ends(state, p, terminal))
            if kept:
                return EndFeedback(state.slice_id, depth, kept, self.k_max, owed,
                                   tuple(omitted))
        if budget.unknown:
            omitted.append("paths (solver unknown)")
        return EndFeedback(state.slice_id, None, (), self.k_max, owed, tuple(omitted))

    def unbound(self, state: SliceState, event: RawEvent, register: str) -> BindingFeedback:
        """Where a call refused for reading the unset `register` can still go: first the
        shortest sequences ending in exactly that call, then (none within `k_max`) the
        fixed-depth answer for its action, keeping its values where they can hold."""
        from .cascade import LATER_THAN, exact_paths
        from .cascade import _cascade as fixed_depth
        budget = Budget.of(self.budget_ms, self.timeout_ms)
        omitted: list[str] = []
        try:
            exact, depth = exact_paths(self, state, event, budget)
        except MissingTableError as error:
            return BindingFeedback(event, register, omitted=(f"paths ({error})",))
        exact = tuple(p for p in exact if self._replays(state, p))
        if exact:
            return BindingFeedback(event, register, exact, depth)
        outcome = fixed_depth(self, state, event.action, (), budget, event.payload)
        if outcome.kind == LATER_THAN:
            alts = alternatives(self.stepper, self.table, state, None, None, budget)
            outcome = fixed_depth(self, state, event.action, alts, budget, event.payload)
        if outcome.kind == CASCADE_UNKNOWN:
            omitted.append("when the call can happen (solver unknown)")
            outcome = None
        elif outcome.paths:
            kept = tuple(p for p in outcome.paths if self._replays(state, p))
            outcome = replace(outcome, paths=kept) if kept else None
            if outcome is None:
                omitted.append("paths (none replayed)")
        if budget.exhausted():
            omitted.append("paths (budget)")
        return BindingFeedback(event, register, outcome=outcome, omitted=tuple(omitted))

    def _replays(self, state: SliceState, path) -> bool:
        for step in path.steps:
            stepped = concrete_step(state, step.event, self.stepper.full)
            if not stepped.accepted:
                return False
            state = stepped.state
        return True

    def _ends(self, state: SliceState, path, terminal) -> bool:
        for step in path.steps:
            stepped = concrete_step(state, step.event, self.stepper.full)
            if not stepped.accepted:
                return False
            state = stepped.state
        return state.q in terminal

    # -- the explanation ------------------------------------------------------------------

    def explain(self, decision: str, stage: str, before: SliceState, event: RawEvent,
                after: SliceState | None) -> Feedback:
        budget = Budget.of(self.budget_ms, self.timeout_ms)
        omitted: list[str] = []

        stepped = concrete_step(before, event, self.stepper.full)
        labels = visible(stepped.labels) if stepped.accepted else frozenset()
        edge = (before.q, stepped.state.q) if stepped.accepted else None

        blocking = None
        if stage == "S5" and after is not None:
            blocking = blocking_values(self.table, before, after, budget.timeout())
            if blocking.status == CORE_UNKNOWN:
                omitted.append("blocking values")
                blocking = None

        owed_after = self.graph.at(after.q) if after is not None else None
        owed_now = self.graph.at(before.q)

        alts: tuple[Alternative, ...] = ()
        if budget.exhausted():
            omitted.append("alternatives")
        else:
            unknown = budget.unknown
            alts = alternatives(self.stepper, self.table, before, event, stepped.labels
                                if stepped.accepted else None, budget,
                                table_for=self._strict if self.strategies else None)
            if budget.unknown > unknown or budget.exhausted():
                omitted.append("alternatives (incomplete)")

        if self.strategies and event.action not in self.policy.environment_events:
            strategy = self._strategy(before, event, budget, omitted)
            return Feedback(decision, stage, event, labels, edge, blocking, owed_after,
                            owed_now, None, alts, tuple(omitted), budget.solver_calls,
                            self.detail, strategy)

        outcome = None
        if budget.exhausted():
            omitted.append("where the action can still go")
        else:
            outcome = cascade(self, before, event.action, alts, budget, target=event)
            if outcome.kind == CASCADE_UNKNOWN:
                omitted.append("where the action can still go")
                outcome = None

        return Feedback(decision, stage, event, labels, edge, blocking, owed_after, owed_now,
                        outcome, alts, tuple(omitted), budget.solver_calls, self.detail)

    # -- F6: the refusal as a game --------------------------------------------------------

    def _strict(self, move):
        """The table the strict game guard reads after `move`: `E[c]` for a call with a
        response, the agent table otherwise; None for a result (not the agent's move)."""
        if move.action in self.policy.environment_events:
            return None
        if move.action in self.policy.response_table:
            return (self.table.environment or {}).get(move.action)
        return self.table

    @property
    def builder(self):
        if self._builder is None:
            from .strategy import StrategyBuilder
            self._builder = StrategyBuilder(self.stepper, self.table, self.objective_table,
                                            timeout_ms=self.timeout_ms)
        return self._builder

    def _strategy(self, before: SliceState, event: RawEvent, budget: Budget,
                  omitted: list[str]) -> StrategyFeedback | None:
        try:
            builder = self.builder
        except ValueError:                    # a game table without environment tables
            omitted.append("plan (the artifact holds no environment tables)")
            return None
        spoiler, spoiler_labels = None, frozenset()
        if not budget.exhausted():
            spoiler = builder.spoiler(before, event, budget)
            if spoiler is not None:
                stepped = concrete_step(concrete_step(before, event, self.stepper.full).state,
                                        spoiler, self.stepper.full)
                spoiler_labels = visible(stepped.labels) if stepped.accepted else frozenset()
        plan = k_found = None
        try:
            for k in range(1, self.k_max + 1):
                if budget.exhausted():
                    omitted.append("plan")
                    break
                plan = builder.build(before, event.action, k, max_depth=self.strategy_depth,
                                     max_nodes=self.strategy_nodes, budget=budget)
                if plan is not None:
                    k_found = k
                    break
        except (MissingTableError, ValueError) as exc:
            omitted.append(f"plan ({exc})")
            plan = None
        return StrategyFeedback(event.action, spoiler, spoiler_labels, plan, k_found,
                                self.k_max, self.strategy_bindings)

