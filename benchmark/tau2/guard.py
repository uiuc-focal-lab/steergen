"""The steergen guard for tau²: `src.guard.PolicyGuard` over a domain's policies and mapper.

Everything the agent is told comes from `PolicyGuard`: `api.render` of a refusal (for a
temporal refusal, steergen's feedback with the alternatives and the accepted paths to the
refused action) and, at `done`, `api.guidance`. The domains' mappers (`airline.py`,
`retail.py`, `telecom.py`) turn calls and results into events and never see a monitor.

One thing is particular to tau² and is the only behaviour of `Tau2Guard`: some tau² tools
return plain text rather than JSON (`get_flight_status` returns `delayed`, for example).
`PolicyGuard.observe` hands the mapper a JSON-decoded result and skips text it cannot decode,
so a plain-text result is passed on as the JSON string it is. A mapper sees the same Python
`str` that the tool returned.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.guard import (
    Mapper,
    PolicyGuard,
    ToolCall,
    load_monitors,
    read_declarations,
)

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ROOT / "policies" / "tau2"
#: Compiled artifacts (gitignored, rebuilt when the policy text or the depth changes).
ARTIFACTS = ROOT / "out" / "tau2"

#: Explanation depth per part: the longest accepted path a refusal lists (events, the refused
#: call included). At these depths, from a fresh sequence, every call a part constrains is
#: reachable with listed paths (`validate.design` checks it): a certificate needs
#: the owner's profile, the reservation and a flight status shown first, so the airline
#: reservation part needs 4; every other part needs at most 3, the depth MANTRA's parts use (a
#: retail order's write needs whose it is and its status shown first: 3).
K_MAX = {("airline", "reservation"): 4, ("airline", "user"): 3,
         ("telecom", "customer"): 3, ("telecom", "line"): 3, ("telecom", "bill"): 3,
         ("retail", "session"): 3, ("retail", "user"): 3, ("retail", "order"): 3}
#: Processes for the explanation tables (`api.compile_policy(workers=...)`).
WORKERS = 8


def policy_path(domain: str, part: str) -> Path:
    """A domain with one policy names its one part after itself: `<domain>.policy`."""
    return POLICIES / domain / (f"{domain}.policy" if part == domain
                                else f"{domain}_{part}.policy")


def artifact_path(domain: str, part: str) -> Path:
    return ARTIFACTS / domain / (f"{domain}.artifact" if part == domain
                                 else f"{domain}_{part}.artifact")


def open_monitors(domain: str, parts: tuple[str, ...], *,
                  rebuild: bool = False) -> dict[str, Any]:
    """One monitor per part, from the saved artifact when it matches the policy source and
    `K_MAX` (compiling and saving it otherwise)."""
    return load_monitors({p: policy_path(domain, p) for p in parts},
                         {p: artifact_path(domain, p) for p in parts},
                         k_max={p: K_MAX[domain, p] for p in parts}, workers=WORKERS,
                         rebuild=rebuild)


def declarations(domain: str, parts: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """Each part's event declarations, comments included (`src.guard.read_declarations`): what
    a refusal at S3b quotes."""
    return read_declarations({p: policy_path(domain, p) for p in parts})


class Tau2Guard(PolicyGuard):
    """`PolicyGuard` over one tau² domain. `enforce=False` is the record-only (shadow) mode:
    every call runs, and what the monitors would have refused is only logged. `explain=False`
    is the feedback ablation: the same refusals, but the agent is told only that the call was
    refused (`PolicyGuard._told`); the monitors' full output stays in the log."""

    def __init__(self, monitors: Mapping[str, Any], mapper: Mapper, *,
                 enforce: bool = True, explain: bool = True,
                 declarations: Mapping[str, Mapping[str, str]] | None = None,
                 omit: tuple[str, ...] = ()) -> None:
        super().__init__(monitors, mapper, enforce=enforce, explain=explain,
                         declarations=declarations, omit=omit)
        self.name = ("steergen" if explain else "steergen-noexplain") if enforce \
            else "steergen-shadow"

    def observe(self, call: ToolCall, output: str, is_error: bool) -> None:
        try:
            json.loads(output)
        except (TypeError, ValueError):
            output = json.dumps(output)
        super().observe(call, output, is_error)

