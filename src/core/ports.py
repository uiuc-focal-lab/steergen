"""Ports. Here, not in the parser, because the runtime reads them too.

A port `↓r` binds register `r`; a port `↑r` reads it; `+L` extends list `L` (M14). The
concrete step (online) and the step relation (offline) both branch on this, and neither may
import the parser (§6.4).
"""

from __future__ import annotations

from dataclasses import dataclass

from .diagnostics import Span

BIND = "bind"
USE = "use"
#: `+L`: append the payload value to list `L`, in its next empty slot, even if the value is
#: already there (F3; M14 skipped duplicates). Only lists have this port, and only this port
#: writes a list.
EXTEND = "extend"


@dataclass(frozen=True)
class Port:
    mode: str  # BIND, USE or EXTEND
    register: str  # the register's name, or the list's for EXTEND
    span: Span

    def __str__(self) -> str:
        return {BIND: "↓", USE: "↑", EXTEND: "+"}[self.mode] + self.register
