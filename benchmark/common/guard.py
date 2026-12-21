"""Guards: a check on every tool call before it runs.

The agent loop asks the guard about each call. An allowed call runs; a refused one does
not, and the agent sees the guard's feedback as the tool's (error) result. At the end of
the episode `finish()` reports whether the trace as a whole is acceptable.

- `NoGuard` allows everything (the baseline).
- `src.guard.PolicyGuard` runs several policies through a benchmark's mapper (MANTRA).
- `SteergenGuard` runs one steergen policy: `to_event` turns a tool call into a steergen event
  (or `None` for a call the policy does not see), and the monitor decides. With
  `enforce=False` it only records what it would have refused.
- Agent-C lives in `benchmark/agentc`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

# The agent-side types are steergen's own (`src.guard`), so a `PolicyGuard` plugs in as is.
from src.guard import ALLOW, ToolCall, Verdict


class Guard(Protocol):
    name: str

    def check(self, call: ToolCall) -> Verdict: ...
    def observe(self, call: ToolCall, output: str, is_error: bool) -> None: ...
    def finish(self) -> Verdict: ...


class NoGuard:
    name = "none"

    def check(self, call: ToolCall) -> Verdict:
        return ALLOW

    def observe(self, call: ToolCall, output: str, is_error: bool) -> None:
        pass

    def finish(self) -> Verdict:
        return ALLOW


class SteergenGuard:
    """A steergen monitor in front of the tools.

    `policy` is policy source text (compiled here, with explanations), an `api.Session`, or
    any steergen `Monitor` (e.g. `build(policy, compiled, exact=False)` for a policy whose
    exact tables are too large). `to_event(call)` returns a `RawEvent` (its slice id is the
    sequence the call belongs to) or `None` when the policy does not constrain the tool; it
    may raise `ValueError` for a call no event can represent, which is refused. Accepted
    events are committed; a refused one is not, so the monitor stays in step with the calls
    that actually ran.
    """

    name = "steergen"

    def __init__(self, policy: Any, to_event: Callable[[ToolCall], Any], *,
                 enforce: bool = True, **session_options) -> None:
        from src import api

        self.api = api
        if isinstance(policy, str):
            policy = api.Session.compile(policy, **session_options)
        self.monitor = getattr(policy, "monitor", policy)
        self.to_event = to_event
        self.enforce = enforce
        self.slices: list[str] = []
        self.log: list[dict[str, Any]] = []

    def check(self, call: ToolCall) -> Verdict:
        try:
            event = self.to_event(call)
        except ValueError as why:
            entry = {"tool": call.name, "accepted": False, "feedback": str(why)}
            self.log.append(entry)
            if not self.enforce:
                return Verdict(True, data=entry)
            return Verdict(False, f"This call cannot be checked: {why}", entry)
        if event is None:
            return ALLOW
        if event.slice_id not in self.slices:
            self.slices.append(event.slice_id)
        result = self.api.check(self.monitor, event)
        entry = {"tool": call.name, "accepted": result.accepted}
        if not result.accepted:
            entry["feedback"] = self.api.render(result)
        self.log.append(entry)
        if result.accepted or not self.enforce:
            return Verdict(True, data=entry)
        return Verdict(False, entry["feedback"], entry)

    def observe(self, call: ToolCall, output: str, is_error: bool) -> None:
        pass

    def finish(self) -> Verdict:
        """End every sequence the episode touched; refused if any End is refused."""
        problems = []
        for slice_id in self.slices:
            result = self.api.end(self.monitor, slice_id)
            if not result.accepted:
                problems.append(self.api.render(result))
        self.log.append({"tool": "End", "accepted": not problems})
        return Verdict(not problems, "\n\n".join(problems))
