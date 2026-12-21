"""AgentSpec rules: `rule @<id> / trigger <event> / check <predicate>+ / enforce <enforcement>+ /
end`, as `src/spec_lang/AgentSpec.g4` writes them.

A predicate is a name (a function in the rule set's predicates), `true`, `false`, or one of these
negated with `!`. The enforcements are the grammar's: `stop`, `skip`, `user_inspection`,
`llm_self_reflect`, `none`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ENFORCEMENTS = ("stop", "skip", "user_inspection", "llm_self_reflect", "none")
_WORD = re.compile(r"!*[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Rule:
    id: str
    event: str                       # a tool's name, or "any"
    predicates: tuple[str, ...]      # names, each possibly prefixed with "!"
    enforcements: tuple[str, ...]

    def triggered(self, tool: str) -> bool:
        """`src/rule.py::Rule.triggered`: the event is the action's name, or `any`."""
        return self.event == "any" or self.event == tool

    def text(self) -> str:
        return (f"rule @{self.id}\ntrigger\n    {self.event}\ncheck\n    "
                + "\n    ".join(self.predicates) + "\nenforce\n    "
                + "\n    ".join(self.enforcements) + "\nend\n")


def parse(source: str) -> list[Rule]:
    """Every rule in `source` (a program: rule* EOF). Raises ValueError on a malformed rule."""
    tokens = source.split()
    rules, i = [], 0
    while i < len(tokens):
        if tokens[i] != "rule" or i + 1 >= len(tokens) or not tokens[i + 1].startswith("@"):
            raise ValueError(f"expected 'rule @<id>' at {' '.join(tokens[i:i + 3])!r}")
        rule_id, i = tokens[i + 1][1:], i + 2

        def section(keyword: str, stop: str) -> list[str]:
            nonlocal i
            if i >= len(tokens) or tokens[i] != keyword:
                raise ValueError(f"rule @{rule_id}: expected {keyword!r}")
            i += 1
            out = []
            while i < len(tokens) and tokens[i] != stop:
                out.append(tokens[i])
                i += 1
            return out

        event = section("trigger", "check")
        preds = section("check", "enforce")
        enforce = section("enforce", "end")
        if i >= len(tokens):
            raise ValueError(f"rule @{rule_id}: missing 'end'")
        i += 1
        if len(event) != 1:
            raise ValueError(f"rule @{rule_id}: one trigger event expected, got {event}")
        if not preds or not all(_WORD.fullmatch(p) for p in preds):
            raise ValueError(f"rule @{rule_id}: bad predicates {preds}")
        if not enforce or any(e not in ENFORCEMENTS for e in enforce):
            raise ValueError(f"rule @{rule_id}: bad enforcement {enforce}")
        rules.append(Rule(rule_id, event[0], tuple(preds), tuple(enforce)))
    return rules
