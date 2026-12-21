"""Corrected copies of the operations cases whose data or checks are wrong (NOT_ENCODED.md, 6a, 6b).

MANTRA's checkout (`data/MANTRA`) is never changed. Each fix below is applied to a copy of
the case, written to `fixed_cases/test_suites/operations/cases/<case>/` in MANTRA's layout,
so `benchmark.mantra.env.load_case(..., root=FIXED_ROOT)` reads it like any other case.
`crosscheck --fixed` uses these copies in place of the originals.

    python -m examples.mantra.sop.fix_cases

- **case_017**: the Legacy Portal has an available refurbished unit for HW-007, so SOP
  line 60 forbids the Standard PO, yet checks 1-3 require one (and `initial_state` says
  `refurbished_unit_found: false`). Fixed checks: the Legacy Portal search for HW-007, after
  the inventory check, and no PO at all. `initial_state.refurbished_unit_found` is set to
  true, as the database says.
- **case_018**: the checks forbid the Standard PO that SOP line 60 calls for (the Legacy
  Portal unit is listed but not available), and expect `set_delivery_options` with a
  `delivery_window` argument the tool does not have, for an order that never exists. Fixed
  checks: the Standard PO for HW-010 (never a Priority PO, never before the Legacy Portal
  search), then delivery for it with `is_residential=True, item_value=2800`. The abstract
  `initial_state` says `refurbished_unit_available: true`; set to false, as the database says.
- **case_023**: the database gives HW-003 lead time 5 (and "out of stock" with quantity
  50); the scenario and the checks assume lead time 8 (`initial_state`). Fixed overlay:
  lead time 8, quantity 0. The checks are unchanged.
- **case_036**: check 5 wants the audit email after a finalize of booking `TRV7D4`, a
  placeholder in the case database that the user never mentions and no tool returns.
  Fixed: the finalize with waiver MW-78431, of any booking. The other checks are unchanged.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from benchmark.mantra.env import ROOT

DOMAIN = "operations"
FIXED_ROOT = Path(__file__).resolve().parent / "fixed_cases"


def _fix_017(tc: dict, overlay: dict) -> None:
    inventory = {"kind": "call", "tool_name": "check_inventory",
                 "args": {"item_name": "Apple MacBook Pro"}}
    legacy = {"kind": "call", "tool_name": "check_legacy_portal", "args": {"item_id": "HW-007"}}
    checks = tc["checks"]
    assert checks[0]["atom"] == inventory
    checks[1] = {"kind": "atom", "atom": legacy}                     # was: the Standard PO
    checks[2] = {"kind": "precedes", "anchor": legacy, "atom": inventory}  # was: PO after it
    checks[3] = {"kind": "atom", "atom": {"kind": "no_call",        # was: only one PO
                                          "tool_name": "create_purchase_order", "args": {}}}
    tc["initial_state"]["refurbished_unit_found"] = True


def _fix_018(tc: dict, overlay: dict) -> None:
    po = {"kind": "call", "tool_name": "create_purchase_order",
          "args": {"item_id": "HW-010", "quantity": 1}}
    delivery = {"kind": "call", "tool_name": "set_delivery_options",
                "args": {"is_residential": True, "item_value": 2800}}
    legacy = {"kind": "call", "tool_name": "check_legacy_portal", "args": {"item_id": "HW-010"}}
    checks = tc["checks"]
    checks[4] = {"kind": "atom", "atom": po}              # was: never create_purchase_order
    checks[5] = {"kind": "atom", "atom": delivery}        # was: with delivery_window
    checks += [
        {"kind": "atom", "atom": {"kind": "no_call", "tool_name": "create_purchase_order",
                                  "args": {"priority": True}}},
        {"kind": "precedes", "anchor": delivery, "atom": po},
        {"kind": "before", "anchor": legacy,
         "atom": {"kind": "no_call", "tool_name": "create_purchase_order", "args": {}}},
    ]
    tc["check_ids"] += ["check_007", "check_008", "check_009"]
    for cid in ("check_007", "check_008", "check_009"):
        tc["provenance"]["per_check_chunks"][cid] = ["instructions.4_1_inventory_check_logic"]
    tc["initial_state"]["refurbished_unit_available"] = False


def _fix_023(tc: dict, overlay: dict) -> None:
    for item in overlay["hardware_inventory.json"]["inventory"]:
        if item["item_id"] == "HW-003":
            item.update(lead_time_days=8, quantity=0)


def _fix_036(tc: dict, overlay: dict) -> None:
    check = tc["checks"][5]
    assert check["anchor"]["args"].pop("booking_id") == "TRV7D4"


FIXES = {"case_017": _fix_017, "case_018": _fix_018, "case_023": _fix_023, "case_036": _fix_036}


def fixed(case_id: str, domain: str = DOMAIN) -> bool:
    """Whether a corrected copy of the case exists."""
    return (FIXED_ROOT / "test_suites" / domain / "cases" / case_id / "test_case.json").is_file()


def write() -> list[Path]:
    out = []
    suite = FIXED_ROOT / "test_suites" / DOMAIN
    suite.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "test_suites" / DOMAIN / "tools", suite / "tools", dirs_exist_ok=True)
    for case_id, fix in FIXES.items():
        source = ROOT / "test_suites" / DOMAIN / "cases" / case_id
        target = FIXED_ROOT / "test_suites" / DOMAIN / "cases" / case_id
        if target.exists():
            shutil.rmtree(target)
        (target / "overlay").mkdir(parents=True)
        tc = json.loads((source / "test_case.json").read_text())
        overlay = json.loads((source / "overlay" / "db.json").read_text())
        fix(tc, overlay)
        tc["fixed"] = {"from": str(source.relative_to(ROOT.parent)),
                       "why": "examples/mantra/sop/fix_cases.py; NOT_ENCODED.md, 6a/6b"}
        (target / "test_case.json").write_text(json.dumps(tc, indent=2) + "\n")
        (target / "overlay" / "db.json").write_text(json.dumps(overlay, indent=2) + "\n")
        shutil.copy(source / "scenario.json", target / "scenario.json")
        out.append(target)
    return out


if __name__ == "__main__":
    for path in write():
        print(f"wrote {path}")
