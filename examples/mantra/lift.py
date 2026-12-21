"""MANTRA cases lifted to registers: an identifier shared by calls becomes a register.

`translate.py` is the faithful translation: every argument is the constant the case was
grounded with, so a check such as "close report CSR-2026-0417 after processing report
CSR-2026-0417" never relates two calls. This module lifts such a constant back into a
variable: "close the report you processed".

A constant `c` is lifted when
- it is a non-empty string (numbers such as `quantity=1` and the empty string coincide by
  accident far more often than they name an entity);
- it is pinned on at least two (tool, key) pairs, e.g. `process_hazard_report.report_id`
  and `close_hazard_report.report_id`;
- on each of those pairs every atom that pins the key pins it to `c`. A pair that some
  atom pins to another value (`search_direct_flight.origin` is "Boston" in one atom and
  "Cancun" in another) stays grounded.

The lifted pairs share one write-once register `r`. Each of those tools gets the port
`↓r`, its argument moves from the locals to the payload field `r`, and the conditions
`has_k and k == c` drop out of its labels. A port constrains every call of its event:
the first call binds `r`, and every later call must offer the same value. So the lifted
policy reads: within one sequence, the calls that name this entity name the same one, and
the checks hold of it. A call that omits the argument has no value for the port and is
rejected.

The lifted policy is the faithful one with `c` abstracted: on a trace where every lifted
argument is present and equal to `c` the two agree, and a consistent renaming of `c`
leaves the lifted verdict unchanged (`lift_check.py` tests both). On other traces it is
stricter: a sequence may not mix two reports.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .translate import Case, _field, _literal, describe


@dataclass(frozen=True)
class Register:
    name: str
    value: str                          # the constant it abstracts
    pairs: frozenset[tuple[str, str]]   # (tool, key)


@dataclass
class LiftedCase(Case):
    registers: list[Register] = field(default_factory=list)
    #: tool -> key -> register name
    ports: dict[str, dict[str, str]] = field(default_factory=dict)

    @staticmethod
    def load(case_dir: Path) -> LiftedCase:
        base = Case.load(case_dir)
        case = LiftedCase(base.domain, base.case_id, base.checks, base.tools,
                          base.atoms, base.fields)
        case._lift()
        return case

    def _lift(self) -> None:
        pinned: dict[tuple[str, str], set[str]] = defaultdict(set)   # pair -> constants
        for atom in self.atoms:
            for key, value in atom.args:
                pinned[(atom.tool, key)].add(json.dumps(value))
        by_value: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for pair, values in pinned.items():
            if len(values) == 1:
                value = json.loads(next(iter(values)))
                if isinstance(value, str) and value:
                    by_value[value].add(pair)
        shared = {v: pairs for v, pairs in sorted(by_value.items()) if len(pairs) >= 2}
        lifted = {pair for pairs in shared.values() for pair in pairs}
        # A register name must not clash with a local that stays.
        taken = {name for tool, fields in self.fields.items()
                 for key, (name, _) in fields.items() if (tool, key) not in lifted}
        taken |= {f"has_{name}" for name in taken}
        for value, pairs in shared.items():
            keys = Counter(key for _, key in pairs)
            key = max(keys, key=lambda k: (keys[k], len(k), k))
            name = _field(key)
            while name in taken:
                name += "_r"
            taken.add(name)
            self.registers.append(Register(name, value, frozenset(pairs)))
            for tool, key in pairs:
                self.ports.setdefault(tool, {})[key] = name

    # -- policy text ----------------------------------------------------------------------

    TITLE = "MantraLifted_"
    ORIGIN = ("lifted by examples/mantra/lift.py.",
              "One register per identifier that several calls share; see lift.py.")

    def signature(self, tool: str) -> str:
        return ", ".join(f"↓{r}" for r in sorted(set(self.ports.get(tool, {}).values())))

    def lifted_keys(self, tool: str) -> set[str]:
        return set(self.ports.get(tool, {}))

    def label(self, node: dict) -> str:
        return f"{super().label(node)[:-2]}[{self.signature(node['tool_name'])}]"

    def registers_text(self) -> list[str]:
        out = []
        for reg in self.registers:
            shown = ", ".join(f"{t}.{k}" for t, k in sorted(reg.pairs))
            out.append(f"  // {reg.name}: {shown} (grounded as {_literal(reg.value)})")
            out.append(f"  register {reg.name} : String")
        return out

    def describe(self, check: dict) -> str:
        text = describe(check)
        for reg in self.registers:
            text = text.replace(repr(reg.value), reg.name)
        return text

    # -- events ---------------------------------------------------------------------------

    def locals_for(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        lifted = self.ports.get(tool, {})
        return {k: v for k, v in super().locals_for(tool, args).items()
                if not any(k in (self.fields[tool][key][0], f"has_{self.fields[tool][key][0]}")
                           for key in lifted)}

    def payload_for(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """The register fields of one call; a missing argument is left out (and rejected)."""
        return {name: args[key] for key, name in self.ports.get(tool, {}).items()
                if key in args}
