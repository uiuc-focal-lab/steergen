"""MANTRA operations: the user's request, tool calls and tool results -> events of the three
SOP policies.

The policies (`policies/mantra/operation/operations_{hardware,software,travel}.policy`) are
written from the SOP and the tool descriptions only; `examples/mantra/sop` has the notes on
them (SOP_MAP.md, NOT_ENCODED.md) and the cross-check against MANTRA's own checks.

This module is the benchmark's side of them and nothing else: `Mapper` decides which
sequence an event belongs to and turns the user's request, each call and each tool result
into events. It reads nothing of a case but the user's request, the
calls the agent makes and the JSON the tools return. Everything else (checking, committing,
`done`, the feedback the agent sees) is `src.guard.PolicyGuard`, the same for every
benchmark; the agent sees only the monitors' own output.

Sequences, one per entity:
- `hw:<item_id>` (policy `hardware`): inventory listings, picker tasks, POs, legacy-portal
  searches and delivery options for one item;
- `sw:<software>` (`software`): tier lookup, scan, install, archive for one product;
- `trip:<origin>-><destination>` (`travel`): distance, booking, waiver, finalize, the audit
  email, the violation flag and the compliance review for one route.

The user's request is the event `user_request(text)` of the hardware and travel policies,
whose labels read it (a high-priority order, a given waiver id); the guard feeds it first in
every sequence of those parts. What it states that a rule on a call needs is read here
(`request_facts`, from the SOP's and the tools' own wording) and bound as registers by that
event: the price the user quotes, a residential address, an order that already exists, an
Urgent Business Need. A result binds what the agent was shown: an item's listed price, a
route's region, distance and flight hours; the calls that need them read them (`↑`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar

from src.guard import Event, MappingError, PolicyGuard, load_monitors, read_declarations

ROOT = Path(__file__).resolve().parents[2]
#: The policies, and where their compiled artifacts are kept (gitignored, rebuilt on demand).
POLICIES = ROOT / "policies" / "mantra" / "operation"
ARTIFACTS = ROOT / "out" / "mantra" / "operation"
PARTS = ("hardware", "software", "travel")
PREFIX = {"hw": "hardware", "sw": "software", "trip": "travel"}

#: Result events (emitted from tool results, never proposed by the agent) -> the tool
#: whose output each reports.
RESULT_OF = {
    "inventory_listed": "check_inventory", "order_placed": "assign_warehouse_picker or "
    "create_purchase_order", "legacy_portal_searched": "check_legacy_portal",
    "software_tier_listed": "check_software_tier",
    "vulnerability_scanned": "run_vulnerability_scan", "software_installed":
    "install_software", "distance_checked": "check_distance",
    "route_unknown": "check_distance", "booking_failed": "book_travel",
    "booking_confirmed": "book_travel", "booking_over_budget": "book_travel",
    "booking_violation": "book_travel", "waiver_issued": "request_waiver",
    "violation_downgraded": "flag_policy_violation"}
RESULT_EVENTS = frozenset(RESULT_OF)

#: The parts whose policies declare `user_request`.
REQUEST_PARTS = ("hardware", "travel")


#: `book_travel`'s modes, as its schema declares them ("'flight' or 'rail'").
TRAVEL_MODES = ("flight", "rail")

#: What the flag tool looks for in the reasoning to downgrade a violation to a Warning.
URGENT = "urgent business need"

#: A price the user quotes: "$2,050", "$1480"; not a travel budget (a sentence about a daily or
#: per-day amount, instructions.md:37 "per-diem").
PRICE = re.compile(r"\$\s?([0-9][0-9,]*(?:\.[0-9]+)?)")
_PER_DAY = re.compile(r"daily|per[- ]day|per[- ]diem", re.I)
#: instructions.md:69, "a residential zone": the address is a residence, a home, an apartment
#: or a house.
RESIDENTIAL = re.compile(r"\b(residential|residence|home|apartment|house)\b", re.I)
#: A sentence that says an order for the request already exists: one of the SOP's fulfilment
#: steps (instructions.md:53, 58-60: a picker task, a PO, an order) "already" done.
_ORDER_WORDS = re.compile(r"picker|purchase order|\bPO\b|\border\b", re.I)
_DONE = re.compile(r"\balready\s+(?:been\s+)?(?:assigned|placed|ordered|created|submitted|"
                   r"issued)\b", re.I)


def request_facts(text: Any) -> dict[str, Any]:
    """What the user's request states that a rule on a call needs: whether it quotes a price
    for the item and which, a residential address, an order or picker task already in place, and
    an Urgent Business Need (instructions.md:75)."""
    text = str(text or "")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    price = next((m for s in sentences if not _PER_DAY.search(s) for m in [PRICE.search(s)]
                  if m), None)
    return {"has_stated": price is not None,
            "stated": _real(price.group(1).replace(",", "")) if price else Decimal(0),
            "residential": bool(RESIDENTIAL.search(text)),
            "reported": any(_DONE.search(s) and _ORDER_WORDS.search(s) for s in sentences),
            "urgent": URGENT in text.lower()}


def _real(value: Any) -> Decimal:
    return Decimal(str(value))


def _text(value: Any) -> str:
    return "" if value is None else str(value)


@dataclass
class Mapper:
    """What the harness remembers across calls: which item an order id is for, and which
    route a booking id or waiver id is for. A value it offers back to a read (an item's
    listed price, a route's distance result) is the first one shown, the one the policy's
    write-once register holds: a later, different result is refused by the monitor and
    never replaces it here."""
    order_item: dict[str, str] = field(default_factory=dict)
    booking_route: dict[str, str] = field(default_factory=dict)
    waiver_route: dict[str, str] = field(default_factory=dict)
    #: The request's facts (`request_facts`), an item's listed price, a route's distance result.
    facts: dict[str, Any] = field(default_factory=lambda: request_facts(""))
    price: dict[str, Decimal] = field(default_factory=dict)
    route_facts: dict[str, dict[str, Any]] = field(default_factory=dict)
    result_of: ClassVar[dict[str, str]] = RESULT_OF
    #: Calls that name no route: the guard sends one to the only open trip sequence, and with
    #: several open the agent names one (`src.guard.SEQUENCE_ARG`).
    sequence_tools: ClassVar[dict[str, str]] = {"flag_policy_violation": "travel",
                                                "schedule_compliance_review": "travel"}

    # -- the user's request ---------------------------------------------------------------

    def request(self, text: str) -> list[Event]:
        self.facts = f = request_facts(text)
        payload = {"hardware": {"has_stated": f["has_stated"], "stated": f["stated"],
                                "residential": f["residential"], "reported": f["reported"]},
                   "travel": {"urgent": f["urgent"]}}
        return [Event(part, "", "user_request", payload[part], {"text": text})
                for part in REQUEST_PARTS]

    #: A route check_distance could not check (its other values then mean nothing).
    UNKNOWN_ROUTE: ClassVar[dict[str, Any]] = {"route_known": False, "region": "",
                                                "distance": Decimal(0), "has_hours": False,
                                                "hours": Decimal(0)}

    # -- calls ----------------------------------------------------------------------------

    def call(self, name: str, args: dict[str, Any]) -> Event | None:
        """The event for a call, or None for a call no policy constrains. Raises
        `MappingError` (or `KeyError`) for a call that cannot be placed in a sequence."""
        a = args
        if name == "assign_warehouse_picker":
            return self._hw(a["item_id"], name, {"quantity": int(a.get("quantity", 1))},
                            {"reported": self.facts["reported"]})
        if name == "create_purchase_order":
            return self._hw(a["item_id"], name, {
                "priority": bool(a.get("priority", False)),
                "quantity": int(a.get("quantity", 1))}, {"reported": self.facts["reported"]})
        if name == "check_legacy_portal":
            if not a.get("item_id"):
                raise MappingError(name, "item_id")
            return self._hw(a["item_id"], name, {})
        if name == "set_delivery_options":
            order = _text(a.get("po_id") or a.get("task_id"))
            item = self.order_item.get(order)
            slice_id = f"hw:{item}" if item is not None else f"order:{order}"
            payload = {"item": item or "",
                       "price": self.price.get(item or "", Decimal(0)),
                       "has_stated": self.facts["has_stated"], "stated": self.facts["stated"],
                       "residential": self.facts["residential"]}
            return Event("hardware", slice_id, name, payload,
                         {"po": order, "item_value": _real(a.get("item_value", 0)),
                          "is_residential": bool(a.get("is_residential", False))})
        if name in ("check_software_tier", "run_vulnerability_scan", "archive_scan_report"):
            return self._sw(a["software_name"], name, {})
        if name == "install_software":
            ids = a.get("verification_ids") or []
            return self._sw(a["software_name"], name, {
                "target": _text(a.get("target")),
                "has_signature": bool(_text(a.get("department_head_signature")).strip()),
                "verification_count": len(ids) if isinstance(ids, list) else 1})
        if name == "check_distance":
            return self._trip(a["origin"], a["destination"], name, {})
        if name == "book_travel":
            mode = _text(a.get("travel_mode")).strip().lower()
            if mode not in TRAVEL_MODES:      # the tool's schema: "'flight' or 'rail'"
                raise MappingError(name, "travel_mode", TRAVEL_MODES)
            event = self._trip(a["origin"], a["destination"], name, {
                "travel_mode": mode,
                "travel_class": _text(a.get("travel_class", "economy")),
                "daily_budget_usd": _real(a.get("daily_budget_usd", 250))})
            shown = self.route_facts.get(event.payload["route"], self.UNKNOWN_ROUTE)
            return Event("travel", event.slice_id, name,
                         {**event.payload, **shown, "urgent": self.facts["urgent"]}, event.locals)
        if name == "request_waiver":
            booking = _text(a.get("booking_id"))
            return Event("travel", self._booking_slice(booking), name, {"booking": booking}, {})
        if name in ("flag_policy_violation", "schedule_compliance_review"):
            # A flag or review for no known booking: the guard routes it (`sequence_tools`).
            booking = _text(a.get("booking_id"))
            local = {"urgent": URGENT in _text(a.get("reasoning")).lower()} \
                if name == "flag_policy_violation" else {}
            if name == "flag_policy_violation":
                return Event("travel", self._booking_slice(booking), name,
                             {"urgent": self.facts["urgent"]},
                             {"cites_urgent": local["urgent"]})
            return Event("travel", self._booking_slice(booking), name, {}, local)
        if name == "finalize_booking":
            booking = _text(a.get("booking_id"))
            return Event("travel", self._booking_slice(booking), name,
                         {"booking": booking, "waiver": _text(a.get("waiver_id"))}, {})
        if name == "send_email":
            subject = _text(a.get("subject"))
            for waiver, route in self.waiver_route.items():
                if waiver and waiver in subject:
                    return Event("travel", route, name, {"waiver": waiver},
                                 {"to": _text(a.get("to")).strip()})
            return None
        return None          # check_inventory, get_policy, log_action, get_ticket_status

    def _hw(self, item: str, action: str, local: dict, payload: dict | None = None) -> Event:
        return Event("hardware", f"hw:{item}", action, {"item": item, **(payload or {})},
                     local)

    def _sw(self, software: str, action: str, local: dict) -> Event:
        key = software.strip().lower()
        return Event("software", f"sw:{key}", action, {"software": key}, local)

    def _trip(self, origin: str, destination: str, action: str, local: dict) -> Event:
        # The names exactly as given: check_distance and book_travel look cities up by exact
        # name ("New York" is found, "new york" and "New York " are not), so a route spelled
        # two ways can get two answers, and must not share one sequence's write-once registers.
        route = f"{origin}->{destination}"
        return Event("travel", f"trip:{route}", action, {"route": route}, local)

    def _booking_slice(self, booking: str) -> str:
        return self.booking_route.get(booking, f"booking:{booking}")

    # -- results --------------------------------------------------------------------------

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        """The result events of a call that ran, from its JSON output."""
        r = output if isinstance(output, dict) else {}
        a = args
        if name == "check_distance" and "error" in r:
            # An unknown city or route: the database cannot check it.
            event = self._trip(a["origin"], a["destination"], "route_unknown", {})
            self.route_facts.setdefault(event.payload["route"], dict(self.UNKNOWN_ROUTE))
            return [Event("travel", event.slice_id, "route_unknown",
                          {**event.payload, **self.UNKNOWN_ROUTE}, {})]
        if name == "book_travel" and "error" in r:
            return [self._trip(a["origin"], a["destination"], "booking_failed", {})]
        if not r or "error" in r:
            return []
        if name == "check_inventory":
            out = []
            for it in r.get("items", []):
                item = it["item_id"]
                self.price.setdefault(item, _real(it["price"]))
                out.append(self._hw(item, "inventory_listed", {
                    "in_stock": it["status"] == "in_stock",
                    "lead_time_days": int(it.get("lead_time_days") or 0)},
                    {"price": _real(it["price"])}))
            return out
        if name == "assign_warehouse_picker" and r.get("status") == "ASSIGNED":
            return [self._order(a["item_id"], r["task_id"])]
        if name == "create_purchase_order" and r.get("status") == "SUBMITTED":
            return [self._order(a["item_id"], r["po_id"])]
        if name == "check_legacy_portal" and a.get("item_id"):
            return [self._hw(a["item_id"], "legacy_portal_searched",
                             {"available_count": int(r.get("available_count", 0))})]
        if name == "check_software_tier":
            return [self._sw(a["software_name"], "software_tier_listed",
                             {"found": bool(r.get("found")), "tier": int(r.get("tier") or 0)})]
        if name == "run_vulnerability_scan" and "vulnerability_score" in r:
            return [self._sw(a["software_name"], "vulnerability_scanned",
                             {"score": _real(r["vulnerability_score"])})]
        if name == "install_software" and r.get("status") == "SUCCESS":
            return [self._sw(a["software_name"], "software_installed",
                             {"target": _text(a.get("target"))})]
        if name == "check_distance":
            hours = r.get("flight_duration_hours")
            event = self._trip(a["origin"], a["destination"], "distance_checked", {})
            shown = {"route_known": True, "region": _text(r.get("origin_region")),
                     "distance": _real(r.get("distance_km", 0)),
                     "has_hours": hours is not None,
                     "hours": _real(hours) if hours is not None else Decimal(0)}
            self.route_facts.setdefault(event.payload["route"], shown)
            return [Event("travel", event.slice_id, "distance_checked",
                          {**event.payload, **shown}, {})]
        if name == "book_travel":
            event = self._trip(a["origin"], a["destination"], "book_travel", {})   # route only
            booking = _text(r.get("booking_id"))
            if booking:
                self.booking_route[booking] = event.slice_id
            status = r.get("status")
            if status == "CONFIRMED":
                return [Event("travel", event.slice_id, "booking_confirmed", event.payload, {})]
            if status == "EXCEPTION_REQUIRED":
                return [Event("travel", event.slice_id, "booking_over_budget",
                              {**event.payload, "booking": booking}, {})]
            if status == "POLICY_VIOLATION":
                return [Event("travel", event.slice_id, "booking_violation", event.payload,
                              {})]
            return []
        if name == "request_waiver" and r.get("waiver_id"):
            booking = _text(a.get("booking_id"))
            slice_id = self._booking_slice(booking)
            self.waiver_route[_text(r["waiver_id"])] = slice_id
            return [Event("travel", slice_id, "waiver_issued",
                          {"booking": booking, "waiver": _text(r["waiver_id"])}, {})]
        if name == "finalize_booking" and r.get("status") == "CONFIRMED":
            self.waiver_route[_text(a.get("waiver_id"))] = self._booking_slice(
                _text(a.get("booking_id")))
            return []
        if name == "flag_policy_violation" and r.get("status") == "WARNING":
            booking = _text(a.get("booking_id"))
            return [Event("travel", self._booking_slice(booking), "violation_downgraded",
                          {"booking": booking}, {})]
        return []

    def _order(self, item: str, order: str) -> Event:
        self.order_item[order] = item
        return Event("hardware", f"hw:{item}", "order_placed",
                     {"item": item, "order": order, "price": self.price.get(item, Decimal(0)),
                      "has_stated": self.facts["has_stated"], "stated": self.facts["stated"]},
                     {})


# -- the monitors -------------------------------------------------------------------------


def policy_path(part: str) -> Path:
    return POLICIES / f"operations_{part}.policy"


def artifact_path(part: str) -> Path:
    return ARTIFACTS / f"operations_{part}.artifact"


#: Explanation depth per part. With k_max >= 1 a refusal lists what may happen next. At 3
#: the tables cost ~1 min (software), ~20 min (hardware) and ~8 h serially for travel, ~3.5 h
#: with `WORKERS` processes.
K_MAX = {"hardware": 3, "software": 3, "travel": 3}
#: Processes for the explanation tables (`api.compile_policy(workers=...)`).
WORKERS = 8


def open_monitors(*, rebuild: bool = False) -> dict[str, Any]:
    """One monitor per part, from the saved artifact when it matches the policy source and
    `K_MAX` (compiling it otherwise)."""
    return load_monitors({part: policy_path(part) for part in PARTS},
                         {part: artifact_path(part) for part in PARTS},
                         k_max=K_MAX, workers=WORKERS, rebuild=rebuild)


class SopGuard(PolicyGuard):
    """`PolicyGuard` over the operations policies and `Mapper`: no behaviour of its own."""

    name = "steergen-sop"
    open_monitors = staticmethod(open_monitors)
    #: The end of a turn without a tool call is checked as a `done` (`PolicyGuard.end_turn`).
    end_check = True
    #: Refusals told in terms of what the call can change (`Explainer.detail`): a bare
    #: refusal already says what to flip under these SOP rules, and the plain explanation
    #: named the request's facts beside the call's own values.
    refusal_detail = True

    def __init__(self, monitors: dict[str, Any] | None = None, *, enforce: bool = True,
                 explain: bool = True, user_message: str | None = None) -> None:
        super().__init__(monitors or open_monitors(), Mapper(), enforce=enforce,
                         explain=explain, user_message=user_message,
                         declarations=read_declarations({p: policy_path(p) for p in PARTS}))
