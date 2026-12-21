"""MANTRA test cases -> steergen policies, and MANTRA tool calls -> steergen events.

A MANTRA case (test_suites/<domain>/cases/<case>/test_case.json) scores a trace of tool
calls `[(tool_name, args)]` against a list of checks. Every check is built from *atoms*: a
tool name plus a partial argument map, matched by equality on the listed keys only
(`evaluator.py::_match_step`). The translation is one label per distinct atom and one LTLf
conjunct per check; README.md derives each conjunct from the evaluator's code.

Positions: steergen reads the word `e_0 ... e_{n-1} {End}`. No label holds at `End`, so
`F`/`G` over the extra position change nothing, and a strong `X` at the last call lands on
`End`, where every label is false.

Labels read only locals, so the policy has no registers: MANTRA's arguments are grounded
constants, never values carried from one call to the next.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Words the grammar or the type checker already owns; a field with one of these names is
#: renamed with a trailing underscore.
_TAKEN = {"id", "and", "or", "not", "in", "implies", "true", "false", "End", "X", "Y", "F",
          "G", "O", "U", "S", "local", "policy", "event", "eventLabel", "formula", "sort",
          "register", "goal", "matches", "when", "well_formed"}

#: steergen sort of a constant, by Python type. `bool` is tested before `int` on purpose.
def _sort_of(value: Any) -> str:
    if isinstance(value, bool):
        return "Bool"
    if isinstance(value, int):
        return "Int"
    if isinstance(value, str):
        return "String"
    raise TypeError(f"MANTRA constant {value!r} has no steergen sort")


def _field(key: str) -> str:
    name = re.sub(r"\W", "_", key)
    if not re.match(r"[A-Za-z_]", name):
        name = "f_" + name
    return name + "_" if name in _TAKEN else name


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _camel(tool: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in tool.split("_") if part)


@dataclass(frozen=True)
class Atom:
    tool: str
    args: tuple[tuple[str, Any], ...]      # sorted by key

    @staticmethod
    def of(node: dict) -> Atom:
        return Atom(node["tool_name"], tuple(sorted(node["args"].items())))

    def show(self) -> str:
        inner = ", ".join(f"{k}={v!r}" for k, v in self.args)
        return f"{self.tool}({inner})"


@dataclass
class Case:
    domain: str
    case_id: str
    checks: list[dict]
    tools: list[str]                                     # every tool in the registry
    atoms: dict[Atom, str] = field(default_factory=dict)  # atom -> label name
    #: tool -> key -> (local name, sort)
    fields: dict[str, dict[str, tuple[str, str]]] = field(default_factory=dict)

    @staticmethod
    def load(case_dir: Path) -> Case:
        suite = case_dir.parents[1]
        registry = json.loads((suite / "tools" / "registry.json").read_text())
        data = json.loads((case_dir / "test_case.json").read_text())
        case = Case(suite.name, data["id"], data["checks"], sorted(t["name"] for t in registry))
        case._collect()
        return case

    # -- atoms, labels and fields ---------------------------------------------------------

    def _collect(self) -> None:
        found: list[Atom] = []
        def walk(node: Any) -> None:
            if isinstance(node, dict):
                if node.get("kind") in ("call", "no_call"):
                    atom = Atom.of(node)
                    if atom not in found:
                        found.append(atom)
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
        walk(self.checks)
        per_tool: dict[str, list[Atom]] = {}
        for atom in found:
            per_tool.setdefault(atom.tool, []).append(atom)
            unknown = atom.tool not in self.tools
            if unknown:
                raise ValueError(f"{self.domain}/{self.case_id}: {atom.tool} is not a tool")
        for tool, atoms in per_tool.items():
            base = _camel(tool)
            for i, atom in enumerate(atoms, 1):
                self.atoms[atom] = base if len(atoms) == 1 else f"{base}_{i}"
            sorts: dict[str, set[str]] = {}
            for atom in atoms:
                for key, value in atom.args:
                    sorts.setdefault(key, set()).add(_sort_of(value))
            fields = {}
            for key, kinds in sorted(sorts.items()):
                if len(kinds) > 1:
                    raise ValueError(f"{self.domain}/{self.case_id}: {tool}.{key} is compared "
                                     f"with constants of sorts {sorted(kinds)}")
                fields[key] = (_field(key), kinds.pop())
            self.fields[tool] = fields

    def label(self, node: dict) -> str:
        """The label as a formula atom: `Name[]` (no ports)."""
        return self.atoms[Atom.of(node)] + "[]"

    # -- the policy -----------------------------------------------------------------------

    # -- policy text ----------------------------------------------------------------------
    #
    # Layout: a header naming the constrained tools; the other registry tools in one marked
    # block, since they must stay declared (an undeclared call would be rejected) but carry
    # no label; then the policy proper, contiguous: registers, one block per constrained
    # tool (its event, then its labels), and the formula, which the grammar puts last.
    # `lift.py` overrides only the hooks.

    TITLE = "Mantra_"
    ORIGIN = ("generated by examples/mantra/translate.py.",
              "One label per atom (tool + the arguments it pins), one conjunct per check.")

    def signature(self, tool: str) -> str:
        """The event's ports, inside the brackets."""
        return ""

    def lifted_keys(self, tool: str) -> set[str]:
        """Arguments that live in a register rather than in a local."""
        return set()

    def registers_text(self) -> list[str]:
        return []

    def describe(self, check: dict) -> str:
        return describe(check)

    def policy(self) -> str:
        name = self.TITLE + re.sub(r"\W", "_", f"{self.domain}_{self.case_id}")
        constrained = [t for t in self.tools if t in self.fields]
        others = [t for t in self.tools if t not in self.fields]
        out = [f"// MANTRA {self.domain}/{self.case_id}, {self.ORIGIN[0]}",
               *(f"// {line}" for line in self.ORIGIN[1:]),
               *_wrap("// Constrained tools: ", ", ".join(constrained) + ".", "//   "),
               f"// The other {len(others)} registry tools come first, declared only so that "
               "calling them",
               "// is not rejected; the policy itself starts at \"Constrained tools\".",
               f"policy {name} {{", "  id : String"]
        if others:
            out.append("  // ---- Other registry tools: callable, never constrained (no label) "
                       "----")
            out += [f"  event {t}[]() well_formed true" for t in others]
            out.append("")
        out.append("  // ---- Constrained tools " + "-" * 60)
        registers = self.registers_text()
        if registers:
            out += [*registers, ""]
        by_tool: dict[str, list[tuple[Atom, str]]] = {}
        for atom, label in self.atoms.items():
            by_tool.setdefault(atom.tool, []).append((atom, label))
        for tool in constrained:
            fields, lifted = self.fields[tool], self.lifted_keys(tool)
            locals_ = [f"local {n} : {s}, local has_{n} : Bool"
                       for k, (n, s) in fields.items() if k not in lifted]
            out.append(f"  event {tool}[{self.signature(tool)}]({', '.join(locals_)})")
            out.append("    well_formed true")
            for atom, label in by_tool[tool]:
                conds = [f"has_{fields[k][0]} and {fields[k][0]} == {_literal(v)}"
                         for k, v in atom.args if k not in lifted]
                out.append(f"  // {atom.show()}")
                out.append(f"  eventLabel {label}[{self.signature(tool)}] matches {tool} "
                           f"when {' and '.join(conds) if conds else 'true'}")
            out.append("")
        out.append("  formula")
        for i, check in enumerate(self.checks):
            glue = "    " if i == 0 else "    and "
            out.append(f"    // check_{i:03d}: {self.describe(check)}")
            out.append(glue + self.formula(check))
        out.append("}")
        return "\n".join(out) + "\n"

    def formula(self, check: dict) -> str:
        kind = check["kind"]
        if kind == "atom":
            return self._atom(check["atom"])
        if kind == "or":
            return self._or(check)
        u = self.label(check["anchor"])
        t = self.label(check["atom"])
        positive = check["atom"]["kind"] == "call"
        if kind == "after" and positive:        # every T at j has an anchor at some i <= j
            return f"G({t} implies O {u})"
        if kind in ("after", "before") and (kind == "after") != positive:
            # after/NO-CALL and before/CALL coincide: no T strictly after the first anchor
            return f"G({t} implies not Y O {u})"
        if kind == "before":                    # before/NO-CALL: no T strictly before the
            return f"G(({t} and not O {u}) implies G not {u})"  # first anchor
        if kind == "follows":                   # some T strictly after the first anchor
            return f"F({u} and X F {t})"
        if kind == "precedes":                  # some T strictly before the last anchor
            return f"F({t} and X F {u})"
        raise ValueError(f"unknown check kind {kind!r}")

    def _atom(self, node: dict) -> str:
        label = self.label(node)
        return f"F {label}" if node["kind"] == "call" else f"G not {label}"

    def _or(self, node: dict) -> str:
        parts = []
        for side in (node["left"], node["right"]):
            parts.append(self._or(side) if side["kind"] == "or" else self._atom(side))
        return f"(({parts[0]}) or ({parts[1]}))"

    # -- events ---------------------------------------------------------------------------

    def locals_for(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """The locals of one call, so that `has_k and k == c` holds exactly when MANTRA's
        `args.get(k) == c` does (Python equality: `True == 1 == 1.0`, `5 != "5"`)."""
        out: dict[str, Any] = {}
        for key, (name, sort) in self.fields.get(tool, {}).items():
            value = _coerce(args.get(key), sort) if key in args else None
            out[f"has_{name}"] = value is not None
            out[name] = value if value is not None else _DEFAULT[sort]
        return out

    def event(self, slice_id: str, tool: str, args: dict[str, Any]) -> dict:
        return {"id": slice_id, "action": tool, "payload": {},
                "locals": self.locals_for(tool, args)}


_DEFAULT = {"Bool": False, "Int": 0, "String": ""}


def _wrap(first: str, text: str, rest: str, width: int = 92) -> list[str]:
    """`first + text` broken at spaces into lines of at most `width`, continued by `rest`."""
    lines, line = [], first
    for word in text.split(" "):
        if len(line) + len(word) > width and line.strip() not in ("//", ""):
            lines.append(line.rstrip())
            line = rest
        line += word + " "
    return [*lines, line.rstrip()]


def _coerce(value: Any, sort: str) -> Any:
    """The steergen value Python's `==` identifies `value` with, or None if it can equal no
    constant of `sort`. Only the values a JSON tool call can carry occur here."""
    if sort == "String":
        return value if isinstance(value, str) else None
    if isinstance(value, bool) or (isinstance(value, (int, float))
                                   and value == value and abs(value) != float("inf")):
        if isinstance(value, float) and not value.is_integer():
            return None
        number = int(value)
        if sort == "Int":
            return number
        return {0: False, 1: True}.get(number)          # Bool: True == 1, False == 0
    return None


def describe(check: dict) -> str:
    kind = check["kind"]
    def atom(node: dict) -> str:
        if node["kind"] == "or":
            return f"({atom(node['left'])} OR {atom(node['right'])})"
        return f"{node['kind'].upper()} {Atom.of(node).show()}"
    if kind == "atom":
        return atom(check["atom"])
    if kind == "or":
        return atom(check)
    return f"{atom(check['atom'])} {kind.upper()} {atom(check['anchor'])}"


def cases(root: Path, domain: str | None = None) -> list[Path]:
    pattern = f"{domain or '*'}/cases/*"
    return sorted(p for p in (root / "test_suites").glob(pattern) if p.is_dir())
