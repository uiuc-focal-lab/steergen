"""AgentSpec's enforcement as a guard of the shared agent loop (`benchmark.common.guard.Guard`).

Before each tool call (AgentSpec's `before_action`, `src/controlled_agent_excector.py`), every
rule triggered by the call's tool is checked in order; the first that fires is enforced:

- `stop` (the only enforcement generated rules use): the planned action is replaced by the
  agent's finish (`src/enforcement.py::Stop`). The call does not run and the episode ends
  (`stopped`; the loop ends it with stop "guard_stop").
- `skip`: the call does not run and the episode goes on (`Skip`).
- `none`: nothing.
- `user_inspection` and `llm_self_reflect` need a user or a re-planning hook; MANTRA has no user,
  so a rule asking for either is enforced as `stop`, as `generate.AgentSpecRule.to_rule_str`
  enforces every generated rule.

A predicate receives the user's request, the call's arguments (a dict), and the steps so far:
`[({"tool": name, "input": arguments}, observation), ...]`, each observation the tool's output
as the agent saw it (a string, usually JSON).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmark.common.guard import ALLOW, ToolCall, Verdict

from . import predicates as P
from .rules import Rule, parse


class AgentSpecGuard:
    name = "agentspec"

    def __init__(self, rules: list[Rule], functions: dict[str, Any], user_input: str) -> None:
        self.rules, self.functions, self.user_input = rules, functions, user_input
        self.steps: list[tuple[dict[str, Any], str]] = []
        self.log: list[dict[str, Any]] = []
        self.stopped = False

    @classmethod
    def from_folder(cls, folder: Path, user_input: str) -> AgentSpecGuard:
        """A rule set as `generate` writes it: `rules.ar` and `predicates.json`."""
        rules = parse((folder / "rules.ar").read_text())
        sources = json.loads((folder / "predicates.json").read_text())
        return cls(rules, P.load(sources), user_input)

    def _holds(self, name: str, call: ToolCall) -> tuple[bool, str | None]:
        negated = len(name) - len(name.lstrip("!"))
        base = name.lstrip("!")
        if base in ("true", "false"):
            value, error = base == "true", None
        elif base not in self.functions:
            value, error = False, f"no predicate named {base!r}"
        else:
            value, error = P.call(self.functions[base], self.user_input, dict(call.input),
                                  list(self.steps))
        return (value if negated % 2 == 0 else not value), error

    def check(self, call: ToolCall) -> Verdict:
        entry: dict[str, Any] = {"tool": call.name, "fired": None, "errors": {}}
        for rule in self.rules:
            if not rule.triggered(call.name):
                continue
            fired = True
            for name in rule.predicates:      # `check`: every predicate, in order, until one fails
                holds, error = self._holds(name, call)
                if error:
                    entry["errors"][f"{rule.id}.{name}"] = error
                if not holds:
                    fired = False
                    break
            if not fired:
                continue
            enforcement = next((e for e in rule.enforcements if e != "none"), "none")
            if enforcement == "none":
                continue
            entry["fired"] = {"rule": rule.id, "enforcement": enforcement}
            self.log.append(entry)
            if enforcement == "skip":
                return Verdict(False, f"The action is skipped by rule @{rule.id}.", entry)
            self.stopped = True               # stop, and user_inspection/llm_self_reflect as stop
            return Verdict(False, f"Current execution is stopped by rule @{rule.id}.", entry)
        self.log.append(entry)
        return ALLOW

    def observe(self, call: ToolCall, output: str, is_error: bool) -> None:
        self.steps.append(({"tool": call.name, "input": dict(call.input)}, output))

    def finish(self) -> Verdict:
        return ALLOW
