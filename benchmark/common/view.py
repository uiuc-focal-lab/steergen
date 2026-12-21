"""One data item of a benchmark, as the notebooks show it.

Every benchmark adapter has `item(...) -> Item` and `overview(...) -> list[dict]`. An
`Item` collects, for one task:
- `task`: the benchmark's own record of what the task is (instructions, known facts, the
  initial state);
- `constraints`: what the item is constrained and scored on (checks, rules, expected
  actions or state), with a `passed_when` line saying how the score is decided;
- the inputs the agent gets, exactly as the runner builds them: `system` (the system
  prompt), `first_message` (the first user turn), `tools` (name, description, schema);
- `user`: how the other side of the conversation behaves (none, a fixed reply, or a
  simulated user's own prompt);
- `extras`: related texts, such as a steergen policy or an Agent-C spec.

`item.show()` prints every section; `item.show("constraints", "tools")` prints some;
`item.show("system", limit=None)` prints a long section in full.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .llm import Tool

SECTIONS = ("task", "constraints", "system", "first_message", "tools", "user", "extras")
TITLES = {"task": "Task", "constraints": "Constraints and scoring",
          "system": "Agent input: system prompt", "first_message": "Agent input: first user turn",
          "tools": "Agent input: tools", "user": "The user side", "extras": "Related"}


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, default=str, ensure_ascii=False)


def clip(text: str, limit: int | None) -> str:
    if limit is None or len(text) <= limit:
        return text
    return text[:limit] + f"\n... [{len(text) - limit} more characters; limit=None shows all]"


def render(value: Any, limit: int | None) -> str:
    """A dict field by field (`- key: value`, or the key and then its value indented, with
    long text as plain text), each field clipped to `limit`; anything else as text."""
    if not isinstance(value, dict):
        return clip(as_text(value), limit)
    out = []
    for key, v in value.items():
        text = clip(as_text(v), limit)
        if "\n" not in text and len(text) <= 100:
            out.append(f"- {key}: {text}")
        else:
            out.append(f"- {key}:\n" + "\n".join("    " + line for line in text.splitlines()))
    return "\n".join(out)


def tool_line(tool: Tool) -> str:
    """`name(arg: type, [optional: type])`: first line of the description."""
    props = tool.input_schema.get("properties", {}) or {}
    required = set(tool.input_schema.get("required", []) or [])
    args = []
    for name, schema in props.items():
        kind = schema.get("type") or "/".join(
            s.get("type", "?") for s in schema.get("anyOf", []) if isinstance(s, dict)) or "?"
        args.append(f"{name}: {kind}" if name in required else f"[{name}: {kind}]")
    first = (tool.description or "").strip().splitlines()
    return f"{tool.name}({', '.join(args)})" + (f"\n    {first[0]}" if first else "")


@dataclass
class Item:
    benchmark: str
    item_id: str
    task: dict[str, Any]
    constraints: dict[str, Any]
    system: str
    first_message: str
    tools: list[Tool]
    user: dict[str, Any]
    extras: dict[str, str] = field(default_factory=dict)

    def section(self, name: str, limit: int | None = 4000, schemas: bool = False) -> str:
        if name == "tools":
            if not self.tools:
                return "(none: the agent gets no tools)"
            if schemas:
                return as_text([t.spec()["toolSpec"] for t in self.tools])
            return f"{len(self.tools)} tools\n" + "\n".join(tool_line(t) for t in self.tools)
        if name == "extras":
            return "\n\n".join(f"### {k}\n{clip(v, limit)}" for k, v in self.extras.items()) \
                or "(none)"
        return render(getattr(self, name), limit)

    def show(self, *sections: str, limit: int | None = 3000, schemas: bool = False) -> None:
        """Print the given sections (all by default). `limit` caps each field's length;
        `schemas=True` prints the tools' full JSON specs as the model receives them."""
        for name in sections or SECTIONS:
            if name not in SECTIONS:
                raise ValueError(f"unknown section {name!r}; one of {SECTIONS}")
            print(f"## {TITLES[name]}  [{self.benchmark} {self.item_id}]")
            print(self.section(name, limit, schemas))
            print()

    def to_dict(self) -> dict[str, Any]:
        return {"benchmark": self.benchmark, "item_id": self.item_id, "task": self.task,
                "constraints": self.constraints, "system": self.system,
                "first_message": self.first_message,
                "tools": [t.spec()["toolSpec"] for t in self.tools], "user": self.user,
                "extras": self.extras}
