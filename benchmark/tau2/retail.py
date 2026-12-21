"""tau² retail: tool calls and tool results -> events of the three retail policies.

The policies (`policies/tau2/retail/retail_{session,user,order}.policy`) are written from the
domain policy the agent is given (`policy.md`) and the tool descriptions only.

This module is the benchmark's side of them and nothing else, as `airline.py` and `telecom.py`
are: it reads only the calls the agent makes and the JSON the tools return to the agent, never
the database, a task's evaluation criteria or the user simulator's instructions.

Sequences, one per entity:
- `conversation` (part `session`): the conversation's authentication, and reading an order
  (whose it is shows only in its details);
- `user:<user_id>` (part `user`): the user's lookup, reading the profile, changing the default
  address;
- `order:<order_id>` (part `order`): whose the order is, its status as each result showed it,
  and every write to it.

The conversation's customer is the first user a lookup found (policy.md:14, one user per
conversation). Whose an order is is compared with the customer here, from what the agent was
shown: the `user_id` in the order's own result, or the order listed in a user's profile
(`get_user_details` shows the user's `orders`); the policies state the rules over the resulting
labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

from src.guard import Event, MappingError

from .guard import Tau2Guard
from .guard import open_monitors as _open

DOMAIN = "retail"
PARTS = ("session", "user", "order")
#: The single sequence of the `session` part.
CONVERSATION = "conversation"

LOOKUPS = ("find_user_id_by_email", "find_user_id_by_name_zip")
#: Result events (emitted from tool results, never proposed by the agent) -> the tool whose
#: output each reports.
RESULT_OF = {
    "authenticated": "find_user_id_by_email or find_user_id_by_name_zip",
    "user_authenticated": "find_user_id_by_email or find_user_id_by_name_zip",
    "order_owner_shown": "get_order_details, get_user_details, find_user_id_by_email or "
                         "find_user_id_by_name_zip",
    "order_shown": "get_order_details",
}
#: The tools that return the order they act on.
RETURNS_ORDER = ("get_order_details", "cancel_pending_order", "modify_pending_order_address",
                 "modify_pending_order_payment", "modify_pending_order_items",
                 "return_delivered_order_items", "exchange_delivered_order_items")
#: The writes to an order (checked in the order's sequence).
ORDER_WRITES = RETURNS_ORDER[1:]
#: The calls that name a user (checked in the user's sequence).
USER_CALLS = ("get_user_details", "modify_user_address")
#: tau²'s order statuses (`OrderStatus`), as the policy's `Status` members.
STATUSES = {"processed": "processed", "pending": "pending",
            "pending (item modified)": "pending_item_modified", "delivered": "delivered",
            "cancelled": "cancelled", "exchange requested": "exchange_requested",
            "return requested": "return_requested"}


def _id(tool: str, name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MappingError(tool, name)
    return value.strip()


def _items(tool: str, name: str, value: Any) -> list[str]:
    if not isinstance(value, list):
        raise MappingError(tool, name)
    return [str(v) for v in value]


@dataclass
class Mapper:
    """What the harness remembers across calls: the conversation's customer (the first user a
    lookup returned), whose each order the agent was shown is, and the orders whose owner was
    already reported to their sequence."""
    customer: str | None = None
    owner_of: dict[str, str] = field(default_factory=dict)
    owner_reported: set[str] = field(default_factory=set)
    result_of: ClassVar[dict[str, str]] = RESULT_OF

    # -- the user's request: tau²'s user is simulated, so no request is known in advance --

    def request(self, text: str) -> list[Event]:
        return []

    # -- calls ----------------------------------------------------------------------------

    def call(self, name: str, args: dict[str, Any]) -> Event | None:
        a = args
        if name == "get_order_details":
            _id(name, "order_id", a["order_id"])
            return Event("session", CONVERSATION, name, {}, {})
        if name in USER_CALLS:
            return Event("user", f"user:{_id(name, 'user_id', a['user_id'])}", name, {}, {})
        if name in ORDER_WRITES:
            order = f"order:{_id(name, 'order_id', a['order_id'])}"
            if name == "exchange_delivered_order_items":
                old = _items(name, "item_ids", a["item_ids"])
                new = _items(name, "new_item_ids", a["new_item_ids"])
                same = any(o == n for o, n in zip(old, new, strict=False))
                return Event("order", order, name, {}, {"unchanged_item": same})
            return Event("order", order, name, {}, {})
        # find_user_id_by_email, find_user_id_by_name_zip, get_product_details,
        # get_item_details, list_all_product_types, calculate, transfer_to_human_agents: no
        # rule constrains the call (the lookups' results are events).
        return None

    # -- results --------------------------------------------------------------------------

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        if name in LOOKUPS and isinstance(output, str) and output.strip():
            return self._authenticated(output.strip())
        if name in RETURNS_ORDER and isinstance(output, dict) and output.get("order_id"):
            return self._order(output)
        if name == "get_user_details" and isinstance(output, dict) and output.get("user_id") \
                and isinstance(output.get("orders"), list):
            return self._listed(str(output["user_id"]), [str(o) for o in output["orders"]])
        return []

    def _listed(self, uid: str, orders: list[str]) -> list[Event]:
        """A profile lists the user's orders: whose they are is shown."""
        out = []
        for oid in orders:
            self.owner_of.setdefault(oid, uid)
            if self.customer is not None and oid not in self.owner_reported:
                out.append(self._owner(oid))
        return out

    def _authenticated(self, uid: str) -> list[Event]:
        first = self.customer is None
        if first:
            self.customer = uid
        out = [Event("session", CONVERSATION, "authenticated", {}, {}),
               Event("user", f"user:{uid}", "user_authenticated",
                     {"customer": uid == self.customer}, {})]
        if first:
            # Orders the agent was shown before anyone was found: whose they are is known now.
            for oid in sorted(self.owner_of.keys() - self.owner_reported):
                out.append(self._owner(oid))
        return out

    def _order(self, order: dict) -> list[Event]:
        oid = str(order["order_id"])
        self.owner_of[oid] = str(order.get("user_id"))
        out = []
        if self.customer is not None and oid not in self.owner_reported:
            out.append(self._owner(oid))
        status = STATUSES.get(str(order.get("status", "")).strip().lower())
        if status is not None:
            out.append(Event("order", f"order:{oid}", "order_shown", {}, {"status": status}))
        return out

    def _owner(self, oid: str) -> Event:
        self.owner_reported.add(oid)
        return Event("order", f"order:{oid}", "order_owner_shown",
                     {"of_customer": self.owner_of[oid] == self.customer}, {})


def open_monitors(*, rebuild: bool = False) -> dict[str, Any]:
    return _open(DOMAIN, PARTS, rebuild=rebuild)


class RetailGuard(Tau2Guard):
    """`Tau2Guard` over the retail policies and `Mapper`."""

    def __init__(self, monitors: dict[str, Any] | None = None, *,
                 enforce: bool = True, explain: bool = True) -> None:
        super().__init__(monitors or open_monitors(), Mapper(), enforce=enforce,
                         explain=explain)
