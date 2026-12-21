"""tau² telecom: tool calls and tool results -> events of the three telecom policies.

The policies (`policies/tau2/telecom/telecom_{customer,line,bill}.policy`) are written from the
domain policy the agent is given (`main_policy.md`, `tech_support_manual.md`) and the tool
descriptions only.

This module is the benchmark's side of them and nothing else, as `airline.py` is: it reads only
the calls the agent makes and the JSON the tools return to the agent. Telecom is dual-control
(the user simulator has device tools of its own, and pays bills with them); those calls never
reach the agent, so they are never mapped. A payment shows up when the agent next looks at the
bills.

Sequences, one per entity:
- `cust:<customer_id>` (part `customer`): identification, every call that names the customer
  (by `customer_id`, or by the id of a line, bill or device the agent was shown in the
  customer's records), and transfer_to_human_agents, for the customer identified last
  (`cust:?` when none is). A record id the agent was never shown in an identified customer's
  records gets `record:<id>`, where no customer is identified;
- `line:<line_id>` (part `line`): the line's results (details, usage, roaming and refuel
  results), the calls on the line, and a transfer, on every shown line of the customer
  (telecom_line checks it only on the one shown as the user's);
- `bill:<bill_id>` (part `bill`): the bill's status, a payment request for it, and every
  resume of a line of its customer.

A call that touches several entities (resume_line: the customer, the line and each of the
customer's bills; a call on a line or a bill: the customer too; a transfer: the customer and
the user's line) is one event per sequence, and runs only if every one accepts it.

Every fact reaches a policy as a result event emitted from the tool result that showed it. What
the mapper remembers is where an event goes (whose record an id is, the customer identified
last, the customer's bills); the registers each line's and bill's first result bound, which a
call that reads them offers back (as `airline.Mapper.bound`; before the result, nothing is
offered and the monitor refuses the read). Whether a line is the user's is telecom_line's to
decide: the number get_customer_by_phone found the customer by is relayed to each of the
customer's lines (`user_phone_shown`), and the line's details carry its own phone_number.
telecom_customer decides it the same way: the number is relayed to the customer's sequence
too, and each shown line of the customer reaches it with its number
(`customer_line_shown`). The mapper compares no two results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, ClassVar

from src.guard import Event, MappingError

from .guard import Tau2Guard, declarations
from .guard import open_monitors as _open

DOMAIN = "telecom"
PARTS = ("customer", "line", "bill")

#: main_policy.md:3  "The current time is 2025-02-25 12:08:00 EST."
TODAY = date(2025, 2, 25)

RESULT_OF = {
    "customer_identified": "get_customer_by_phone, get_customer_by_id or get_customer_by_name",
    "customer_line_shown": "get_details_by_id",
    "user_phone_shown": "get_customer_by_phone",
    "line_shown": "get_details_by_id",
    "roaming_enabled": "enable_roaming",
    "roaming_disabled": "disable_roaming",
    "usage_shown": "get_data_usage",
    "data_refueled": "refuel_data",
    "bill_shown": "get_bills_for_customer or get_details_by_id",
    "payment_requested": "send_payment_request",
}

#: Each field of a call event (a register it reads or a local) -> the tools whose calls or
#: results it comes from (besides the event's own call). A declaration's comment, which a
#: refusal quotes to the agent, may name only these (`audit.declarations_told`).
FIELD_SOURCES = {
    "has_contract_end": ("get_details_by_id",),
    "contract_end_days": ("get_details_by_id",),
    "gb_amount": (),
    "line": ("get_details_by_id",),
    "bill": ("get_bills_for_customer", "get_details_by_id"),
}

#: Tools whose `customer_id` argument names the customer they read or change.
CUSTOMER_TOOLS = ("get_bills_for_customer", "get_data_usage", "enable_roaming",
                  "disable_roaming", "suspend_line", "resume_line", "send_payment_request",
                  "refuel_data")
LINE_TOOLS = ("get_data_usage", "enable_roaming", "refuel_data", "resume_line")
LOOKUPS = ("get_customer_by_phone", "get_customer_by_id", "get_customer_by_name")
#: The bill statuses (main_policy.md:90), as the policy's `BillStatus` members.
BILL_STATUSES = {"draft": "draft", "issued": "issued", "awaiting payment": "awaiting_payment",
                 "paid": "paid", "overdue": "overdue", "disputed": "disputed"}


def _id(tool: str, name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MappingError(tool, name)
    return value.strip()


@dataclass
class Mapper:
    """What the harness remembers across calls: where events go (whose record each id the agent
    was shown is, the customer identified last, the bills of each customer), the registers each
    line's and bill's result bound (`bound`, by its id), the lines shown, and which sequences
    were given the user's lookup number."""
    owner: dict[str, str] = field(default_factory=dict)
    current: str | None = None
    #: the lines the agent was shown (get_details_by_id), for routing a transfer
    lines_shown: set[str] = field(default_factory=set)
    #: lines and customers whose sequence was given the user's lookup number
    #: (`user_phone_shown`; once each)
    phone_relayed: set[str] = field(default_factory=set)
    bills_of: dict[str, set[str]] = field(default_factory=dict)
    #: line or bill id -> the registers its first result bound (offered back to a call that
    #: reads one)
    bound: dict[str, dict[str, Any]] = field(default_factory=dict)
    result_of: ClassVar[dict[str, str]] = RESULT_OF

    def request(self, text: str) -> list[Event]:
        return []

    # -- calls ----------------------------------------------------------------------------

    def call(self, name: str, args: dict[str, Any]) -> Event | list[Event] | None:
        a = args
        if name == "get_details_by_id":
            rid = _id(name, "id", a["id"])
            if rid.startswith(("P", "C")):
                return None       # a plan is catalogue data; a customer id is a lookup
            owner = self.owner.get(rid)
            return Event("customer", f"cust:{owner}" if owner else f"record:{rid}", name, {},
                         {})
        if name == "transfer_to_human_agents":
            events = [Event("customer", f"cust:{self.current or '?'}", name, {}, {})]
            events += [Event("line", f"line:{lid}", name, self._reads(lid, "line"), {})
                       for lid in self._users_lines(self.current)]
            return events if len(events) > 1 else events[0]
        if name not in CUSTOMER_TOOLS:
            return None           # the lookups
        cid = _id(name, "customer_id", a["customer_id"])
        events = [Event("customer", f"cust:{cid}", name, {}, {})]
        if name in LINE_TOOLS:
            lid = _id(name, "line_id", a["line_id"])
            line = f"line:{lid}"
            if name == "refuel_data":
                amount = a["gb_amount"]
                if isinstance(amount, bool) or not isinstance(amount, (int, float)):
                    raise MappingError(name, "gb_amount")
                events.append(Event("line", line, name, self._reads(lid, "line"),
                                    {"gb_amount": Decimal(str(amount))}))
            elif name == "resume_line":
                events.append(Event("line", line, name, self._reads(
                    lid, "has_contract_end", "contract_end_days"), {}))
            else:
                events.append(Event("line", line, name, self._reads(lid, "line"), {}))
        if name == "resume_line":
            events += [Event("bill", f"bill:{b}", name, self._reads(b, "bill"), {})
                       for b in sorted(self.bills_of.get(cid, ()))]
        if name == "send_payment_request":
            bid = _id(name, "bill_id", a["bill_id"])
            events.append(Event("bill", f"bill:{bid}", name, self._reads(bid, "bill"), {}))
        return events if len(events) > 1 else events[0]

    def _reads(self, rid: str, *names: str) -> dict[str, Any]:
        """The registers a call reads, as the line's or bill's first result bound them; none
        before it (the monitor then refuses the read: nothing has bound them)."""
        bound = self.bound.get(rid, {})
        return {n: bound[n] for n in names if n in bound}

    def _users_lines(self, cid: str | None) -> list[str]:
        """The shown lines of a customer (a transfer is checked on each; telecom_line applies
        its rules only to the one shown as the user's, which needs a lookup by phone)."""
        if cid is None:
            return []
        return sorted(lid for lid in self.lines_shown if self.owner.get(lid) == cid)

    # -- results --------------------------------------------------------------------------

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        if name in LOOKUPS:
            found = output if isinstance(output, list) else [output]
            if len(found) == 1 and isinstance(found[0], dict) and found[0].get("customer_id"):
                out = self._identified(found[0])
                if name == "get_customer_by_phone" and isinstance(args.get("phone_number"), str):
                    out += self._relay_phone(found[0], args["phone_number"].strip())
                return out
            return []
        if name == "get_details_by_id" and isinstance(output, dict):
            if output.get("customer_id") and "line_ids" in output:
                return self._identified(output)
            if output.get("line_id") and "contract_end_date" in output:
                return self._line(output)
            if output.get("bill_id") and output.get("status"):
                return self._bills(str(output["customer_id"]), [output])
            return []
        if name == "get_bills_for_customer" and isinstance(output, list):
            return self._bills(str(args.get("customer_id")), output)
        line = f"line:{args.get('line_id')}"
        if name == "get_data_usage" and isinstance(output, dict):
            try:
                used, limit = float(output["data_used_gb"]), float(output["data_limit_gb"])
                refuel = float(output.get("data_refueling_gb") or 0)
            except (KeyError, TypeError, ValueError):
                return []
            return [Event("line", line, "usage_shown", {}, {"over": used >= limit + refuel})]
        if name == "refuel_data":
            return [Event("line", line, "data_refueled", {}, {})]
        if name == "enable_roaming":
            return [Event("line", line, "roaming_enabled", {}, {})]
        if name == "disable_roaming":
            return [Event("line", line, "roaming_disabled", {}, {})]
        if name == "send_payment_request":
            return [Event("bill", f"bill:{args.get('bill_id')}", "payment_requested", {}, {})]
        return []

    def _identified(self, c: dict) -> list[Event]:
        cid = str(c["customer_id"])
        for rid in list(c.get("line_ids") or []) + list(c.get("bill_ids") or []):
            self.owner[str(rid)] = cid
        self.bills_of.setdefault(cid, set()).update(str(b) for b in c.get("bill_ids") or [])
        self.current = cid
        return [Event("customer", f"cust:{cid}", "customer_identified", {}, {})]

    def _relay_phone(self, c: dict, phone: str) -> list[Event]:
        """The number the user's lookup found the customer by, once, in the customer's
        sequence and in each of the customer's lines' (the policies' one-slot list
        `user_phone`)."""
        out = []
        cid = str(c["customer_id"])
        if f"cust:{cid}" not in self.phone_relayed:
            self.phone_relayed.add(f"cust:{cid}")
            out.append(Event("customer", f"cust:{cid}", "user_phone_shown",
                             {"user_phone": phone}, {}))
        for lid in (str(x) for x in c.get("line_ids") or []):
            if lid not in self.phone_relayed:
                self.phone_relayed.add(lid)
                out.append(Event("line", f"line:{lid}", "user_phone_shown",
                                 {"user_phone": phone}, {}))
        return out

    def _line(self, line: dict) -> list[Event]:
        lid = str(line["line_id"])
        cid = self.owner.get(lid)
        if line.get("device_id") and cid:
            self.owner[str(line["device_id"])] = cid
        self.lines_shown.add(lid)
        end = line.get("contract_end_date")
        days = (date.fromisoformat(str(end)[:10]) - TODAY).days if end else 0
        registers = self.bound.setdefault(lid, {
            "line": lid, "has_contract_end": bool(end), "contract_end_days": days})
        out = [Event("line", f"line:{lid}", "line_shown", dict(registers),
                     {"roaming": bool(line.get("roaming_enabled")),
                      "phone": str(line.get("phone_number"))})]
        if cid:
            out.append(Event("customer", f"cust:{cid}", "customer_line_shown", {},
                             {"phone": str(line.get("phone_number"))}))
        return out

    def _bills(self, cid: str, bills: list[Any]) -> list[Event]:
        out = []
        for b in bills:
            if not isinstance(b, dict) or not b.get("bill_id"):
                continue
            status = BILL_STATUSES.get(str(b.get("status", "")).strip().lower())
            if status is None:
                continue
            bid = str(b["bill_id"])
            self.bills_of.setdefault(cid, set()).add(bid)
            self.bound.setdefault(bid, {"bill": bid})
            out.append(Event("bill", f"bill:{bid}", "bill_shown", {"bill": bid},
                             {"status": status}))
        return out


def open_monitors(*, rebuild: bool = False) -> dict[str, Any]:
    return _open(DOMAIN, PARTS, rebuild=rebuild)


class TelecomGuard(Tau2Guard):
    """`Tau2Guard` over the telecom policies and `Mapper`, with each event's declaration for an
    S3b refusal; otherwise the monitor's feedback as it is, as MANTRA sneaky-sasquatch's
    guard tells it (`SasquatchGuard`)."""

    def __init__(self, monitors: dict[str, Any] | None = None, *,
                 enforce: bool = True, explain: bool = True) -> None:
        super().__init__(monitors or open_monitors(), Mapper(), enforce=enforce,
                         explain=explain, declarations=declarations(DOMAIN, PARTS))
