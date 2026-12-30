"""The library interface: compile a policy once, then check and explain anywhere.

```python
from src import api

artifact = api.compile_policy(source)            # offline: parser, Spot, Z3
api.save_artifact(artifact, "policy.json")

session = api.Session.open("policy.json")        # online: Z3 only, nothing re-derived
result = session.check(model_reply)              # S1-S5; commits on ACCEPT
if not result.accepted:
    prompt += api.render(result)                 # diagnostics, repairs, M9c feedback
session.guidance("txn-1")                        # what may be done now, what is owed
session.outlook("txn-1", "Confirm")              # how soon can Confirm happen
```

Two layers. The **functions** work on a `Monitor` and are what other code composes:
`open_monitor`, `check`, `would_accept`, `explain`, `guidance`, `outlook`, `end`,
`replay`, plus the renderers `render` and `result_to_dict`. **`Session`** holds one artifact
and its monitor and offers the same operations as methods, for the common case.

Only `compile_policy` / `compile_file` import the compiler, and only when called. Everything
else runs on what the artifact stores: a monitor opened here builds no table, no letters map
and no obligations — `tests/test_artifact.py` checks that in a fresh process.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifact import Artifact
from .artifact import load as load_artifact
from .artifact import save as save_artifact
from .core.diagnostics import DiagnosticError
from .core.events import END_ACTION, RawEvent, SliceId
from .core.policy import is_hidden
from .explain import Explainer, Feedback, Guidance, Outcome, to_dict, to_prose
from .explain.render_llm import guidance_to_dict, outlook_to_dict
from .ingest import decode_events
from .offlineProcessor.table import CoReachExtendability, QueryMemo
from .onlineProcessor.concrete_step import StepContext
from .onlineProcessor.monitor import Monitor
from .onlineProcessor.result import Decision, Rejection, StepResult
from .onlineProcessor.slice_state import SliceTable

__all__ = [
    "Artifact", "Explanation", "Session",
    "compile_policy", "compile_file", "load_artifact", "save_artifact",
    "open_monitor", "check", "would_accept", "explain", "guidance", "outlook", "end",
    "replay", "read_events", "render", "result_to_dict", "to_data", "to_text",
]


# --- offline ---------------------------------------------------------------------------------


def compile_policy(source: str, *, filename: str = "<policy>", objectives=(),
                   explain: bool = True, k_max: int = 5, workers: int = 1,
                   arm: str = "qe", semantics: str = "coop",
                   timings: dict[str, float] | None = None) -> Artifact:
    """Compile a policy and every table the online phase reads (see `artifact.build`).
    `workers` > 1 builds the explanation tables in that many forked processes. `arm="closed"`
    or `"noqe"` leaves the extendability table's quantifiers for the solver to answer
    online. `semantics="game"` (F6) adds the game table and builds the objective and
    explanation tables against an adversarial environment. `timings`, when given, is
    filled with the seconds each compilation stage took."""
    from .artifact.build import build
    return build(source, filename=filename, objectives=objectives, explain=explain,
                 k_max=k_max, workers=workers, arm=arm, semantics=semantics,
                 timings=timings)


def compile_file(path: str | Path, **options) -> Artifact:
    path = Path(path)
    return compile_policy(path.read_text(), filename=str(path), **options)


# --- online: the monitor ---------------------------------------------------------------------


def open_monitor(artifact: Artifact, *, timeout_ms: int | None = 5000, memo: bool = True,
                 memo_capacity: int = 4096, explain: bool | None = None,
                 explain_k_max: int | None = None, explain_paths: int = 5,
                 explain_budget_ms: int | None = None, arm: str = "qe",
                 strategies: bool = False, strategy_depth: int | None = None,
                 strategy_bindings: bool = False, explain_unbound: bool = True) -> Monitor:
    """A monitor over an artifact, assembled from what it stores.

    `explain=None` explains temporal rejections whenever the artifact can; `True` insists
    (an artifact built without explanations is then an error). `explain_k_max` may lower
    the artifact's `k_max`, never raise it.

    `strategies` (F6, off by default) explains a refused call of a game artifact as a game:
    the answer that spoils it and the plan that gets it accepted whatever the tools return
    (cut at `strategy_depth` calls; None shows it whole). It needs a game artifact.
    `strategy_bindings` also says what each call and answer of the plan binds.
    `explain_unbound` (on by default) tells a call refused for reading a register nothing
    stored yet where it can still go; off, that refusal is as before (for old runs).

    `arm` must say how the artifact was built. Outside the default its entries still have
    existentials, so a query that does not fold to a constant goes to Z3 under `timeout_ms`
    (`CoReachTable.decide`), and a timeout is `UNKNOWN_SOLVER`, not a verdict.
    """
    if arm != artifact.arm:
        raise ValueError(f"this artifact was built for the {artifact.arm} arm; "
                         f"open it with --arm {artifact.arm}")

    def exact(table) -> CoReachExtendability:
        return CoReachExtendability(table, timeout_ms,
                                    memo=QueryMemo(table, memo_capacity) if memo else None)

    policy, dfa = artifact.policy, artifact.dfa
    ctx = StepContext(policy, dfa, evaluated=policy.formula_propositions)
    extendability = exact(artifact.table)
    if artifact.game is not None:      # F6: strict game check, cooperative fallback
        from .offlineProcessor.table import GameExtendability
        extendability = GameExtendability(artifact.game, extendability,
                                          policy.environment_events, timeout_ms)
    monitor = Monitor(ctx, extendability, SliceTable(dfa.initial),
                      structural=artifact.structural)
    for name in artifact.objectives:
        monitor.add_objective(name, exact(artifact.objectives[name]),
                              artifact.objective_labels[name])

    ex = artifact.explanations
    if explain and ex is None:
        raise ValueError("this artifact was built without explanations; rebuild it "
                         "without --no-explain")
    if ex is not None and explain is not False:
        k_max = ex.k_max if explain_k_max is None else explain_k_max
        if k_max > ex.k_max:
            raise ValueError(f"the artifact holds tables up to k_max={ex.k_max}, "
                             f"not {k_max}")
        monitor.explainer = Explainer(
            policy, dfa, artifact.game if artifact.game is not None else artifact.table,
            k_max=k_max, max_paths=explain_paths,
            timeout_ms=timeout_ms, budget_ms=explain_budget_ms, letters=ex.letters,
            tables=ex.tables, obligations=ex.obligations,
            strategies=strategies, strategy_depth=strategy_depth,
            strategy_bindings=strategy_bindings, explain_unbound=explain_unbound)
    if strategies and artifact.game is None:
        raise ValueError("strategies need a game artifact (compile with --semantics game)")
    return monitor


def check(monitor: Monitor, candidate: str | RawEvent, *, require: object | None = None,
          commit: bool = True, filename: str = "<llm>") -> StepResult:
    """The full decision for one model reply (text) or typed event. Commits on ACCEPT
    unless `commit=False`; a rejection never changes the monitor."""
    if isinstance(candidate, RawEvent):
        return monitor.check_event(candidate, require=require, commit=commit)
    return monitor.check_candidate(candidate, filename=filename, require=require,
                                   commit=commit)


def would_accept(monitor: Monitor, candidate: str | RawEvent, *,
                 require: object | None = None) -> StepResult:
    return check(monitor, candidate, require=require, commit=False)


@dataclass(frozen=True)
class Explanation:
    """A decision and, for a temporal rejection, why — one value for any caller."""

    result: StepResult

    @property
    def accepted(self) -> bool:
        return self.result.accepted

    @property
    def feedback(self) -> Feedback | None:
        return getattr(self.result, "feedback", None)

    def prose(self) -> str:
        return render(self.result)

    def to_dict(self) -> dict[str, Any]:
        return result_to_dict(self.result)


def explain(monitor: Monitor, candidate: str | RawEvent, *,
            require: object | None = None) -> Explanation:
    """Decide `candidate` without committing, and explain a rejection.

    Every rejection carries its diagnostics and repairs; a temporal one also carries M9c
    `Feedback`, which needs a monitor opened with explanations.
    """
    if monitor.explainer is None:
        raise ValueError("this monitor has no explainer; open it with explain=True")
    return Explanation(would_accept(monitor, candidate, require=require))


def _explainer(monitor: Monitor) -> Explainer:
    if monitor.explainer is None:
        raise ValueError("this monitor has no explainer; open it with explain=True")
    return monitor.explainer


def guidance(monitor: Monitor, slice_id: SliceId) -> Guidance:
    """What slice `slice_id` may do next (one completable event per action and letter,
    and End if it may end) and what it still owes. A new id starts at the initial state."""
    return _explainer(monitor).guidance(monitor.state_of(slice_id))


def outlook(monitor: Monitor, slice_id: SliceId, action: str) -> Outcome | None:
    """How soon `action` can happen in slice `slice_id`: now, within `d <= k_max` events
    (with paths), later, or never. None if the solver could not decide."""
    return _explainer(monitor).outlook(monitor.state_of(slice_id), action)


def end(monitor: Monitor, slice_id: SliceId | None = None) -> StepResult:
    """End one slice (local End), or — with no id — the whole run (global End)."""
    if slice_id is None:
        return monitor.check_end()
    return monitor.check_event(RawEvent(slice_id, END_ACTION, {}, {}))


def read_events(text: str, policy, *, filename: str = "<trace>") -> tuple[RawEvent, ...]:
    """A trace: one JSON event, a JSON array of them, or one event per line (JSON Lines)."""
    try:
        return decode_events(text, policy, filename=filename).events
    except DiagnosticError:
        lines = [(n, line) for n, line in enumerate(text.splitlines(), 1) if line.strip()]
        if len(lines) < 2:
            raise
    events: list[RawEvent] = []
    for number, line in lines:
        events.extend(decode_events(line, policy, filename=f"{filename}:{number}").events)
    return tuple(events)


def replay(monitor: Monitor, events: Iterable[str | RawEvent], *,
           stop_on_reject: bool = True) -> list[StepResult]:
    """Check each event in order, committing the accepted ones."""
    results = []
    for event in events:
        result = check(monitor, event)
        results.append(result)
        if stop_on_reject and not result.accepted:
            break
    return results


# --- rendering -----------------------------------------------------------------------------


def render(result: StepResult) -> str:
    """Prose for the generator: the decision, diagnostics, repairs and any feedback."""
    if result.accepted:
        labels = sorted(label for label in result.labels if not is_hidden(label))
        return "ACCEPT" + (f" [labels: {', '.join(labels)}]" if labels else "")
    return result.render()


def result_to_dict(result: StepResult) -> dict[str, Any]:
    """The same facts as `render`, as JSON-able data (a tool result)."""
    if result.accepted:
        return {"decision": str(Decision.ACCEPT),
                "labels": sorted(label for label in result.labels if not is_hidden(label))}
    assert isinstance(result, Rejection)
    out: dict[str, Any] = {
        "decision": str(result.decision), "stage": result.stage,
        "diagnostics": [{"code": d.code, "message": d.message, "at": str(d.span),
                         "notes": list(d.notes)} for d in result.diagnostics],
        "repairs": list(result.repairs)}
    if result.feedback is not None:
        from .explain.feedback import BindingFeedback, EndFeedback
        from .explain.render_llm import binding_to_dict, end_to_dict
        if isinstance(result.feedback, EndFeedback):
            out["end"] = end_to_dict(result.feedback)
        elif isinstance(result.feedback, BindingFeedback):
            out["binding"] = binding_to_dict(result.feedback)
        else:
            out["feedback"] = to_dict(result.feedback)
    return out


# --- a session -----------------------------------------------------------------------------


class Session:
    """One artifact, one monitor: the operations above as methods."""

    def __init__(self, artifact: Artifact, **options) -> None:
        self.artifact = artifact
        self.monitor = open_monitor(artifact, **options)

    @classmethod
    def open(cls, path: str | Path, *, source: str | None = None, **options) -> Session:
        """Load an artifact (checked against `source` when given) and open a monitor."""
        return cls(load_artifact(path, source=source), **options)

    @classmethod
    def compile(cls, source: str, *, objectives=(), k_max: int = 5, **options) -> Session:
        """Compile in this process — for tests and notebooks; production loads a file."""
        return cls(compile_policy(source, objectives=objectives, k_max=k_max), **options)

    @property
    def policy(self):
        return self.artifact.policy

    def check(self, candidate: str | RawEvent, *, require: object | None = None
              ) -> StepResult:
        return check(self.monitor, candidate, require=require)

    def would_accept(self, candidate: str | RawEvent, *, require: object | None = None
                     ) -> StepResult:
        return would_accept(self.monitor, candidate, require=require)

    def explain(self, candidate: str | RawEvent, *, require: object | None = None
                ) -> Explanation:
        return explain(self.monitor, candidate, require=require)

    def guidance(self, slice_id: SliceId) -> Guidance:
        return guidance(self.monitor, slice_id)

    def outlook(self, slice_id: SliceId, action: str) -> Outcome | None:
        return outlook(self.monitor, slice_id, action)

    def end(self, slice_id: SliceId | None = None) -> StepResult:
        return end(self.monitor, slice_id)

    def replay(self, events: Iterable[str | RawEvent], *, stop_on_reject: bool = True
               ) -> list[StepResult]:
        return replay(self.monitor, events, stop_on_reject=stop_on_reject)

    def read_events(self, text: str, *, filename: str = "<trace>") -> tuple[RawEvent, ...]:
        return read_events(text, self.policy, filename=filename)

    def task_block(self, actions: tuple[str, ...] | None = None, **kwargs) -> str:
        """The policy and the event contract, for the generator's task prompt."""
        return self.artifact.task_block(actions, **kwargs)


def to_text(value: Feedback | Guidance | Outcome | None) -> str:
    return "" if value is None else to_prose(value)


def to_data(value: Feedback | Guidance | Outcome | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Guidance):
        return guidance_to_dict(value)
    if isinstance(value, Outcome):
        return outlook_to_dict(value)
    return to_dict(value)
