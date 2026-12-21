"""tau² airline: tool calls and tool results -> events of the two airline policies.

The policies (`policies/tau2/airline/airline_{reservation,user}.policy`) are written from the
domain policy the agent is given (`policy.md`) and the tool descriptions only.

This module is the benchmark's side of them and nothing else: `Mapper` decides which sequence
an event belongs to and turns each call and each tool result into events. It reads nothing of
a task: only the calls the agent makes and the JSON the tools return to the agent, never the
database, a task's evaluation criteria or the user simulator's instructions. Everything else
(checking, committing, the feedback the agent sees) is `src.guard.PolicyGuard`, the same for
every benchmark.

Sequences, one per entity:
- `<reservation_id>` (part `reservation`): the owner's profile (relayed: `user_shown`, to
  every reservation the profile lists and to every reservation shown with that owner), the
  reservation's details (once), its flight statuses, its changes (bags added: the allowance;
  the flights; the passengers), its cancellation, and the certificates for it. A call reads
  the facts the profile and the details bind, so it is refused until both were shown.
  `send_certificate` names a user, not a reservation: the agent names the reservation with
  `sequence_id` (`sequence_tools`; refused, with the open reservations listed, when several
  are open and it names none);
- `user:<user_id>` (part `user`): the profile, booking, and every change or cancellation of
  one of the user's reservations (A2). A change to a reservation whose owner the agent was
  never shown is checked in `user:?`, where no profile was shown.

The mapper compares no two events: each event carries its own values (a call's arguments, a
result's fields), and the policy compares them with the registers and lists earlier results
bound (the reservation's route and owner, its checked bags and flights as last shown, the
cabin as a letter). The mapper remembers results only to route events to sequences and to
give a call the routes of the flights it names, as searches showed them. That last one is a
documented gap (the policy's [gap] on update_reservation_flights, POLICY_ISSUES.md 7a): the
number-to-route join is the mapper's, and fails open.
Dates and times are read against policy.md's "The current time is 2024-05-15 15:00:00 EST.":
the booking time as hours before it (the policy compares them with 24), a flight as having
left if it is dated before that day.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any, ClassVar

from src.guard import SEQUENCE_ARG, Event, MappingError

from .guard import Tau2Guard, declarations
from .guard import open_monitors as _open

DOMAIN = "airline"
PARTS = ("reservation", "user")

#: policy.md:3  "The current time is 2024-05-15 15:00:00 EST."
NOW = datetime(2024, 5, 15, 15, 0, 0)
TODAY = NOW.date()

#: Result events (emitted from tool results, never proposed by the agent) -> the tool whose
#: output each reports.
RESULT_OF = {
    "user_shown": "get_user_details",
    "reservation_shown": "get_reservation_details",
    "flights_updated": "update_reservation_flights",
    "reservation_cancelled": "cancel_reservation",
    "segment_status_shown": "get_flight_status",
}

#: Calls whose arguments do not name their sequence -> their part (`src.guard`).
SEQUENCE_TOOLS = {"send_certificate": "reservation"}

CABINS = ("basic_economy", "economy", "business")
#: The owner of a reservation the agent was shown neither in a profile nor itself.
UNKNOWN_OWNER = "?"
#: The reservation of a certificate whose user has no reservation the agent was shown.
UNKNOWN_RESERVATION = "?"
TIERS = ("regular", "silver", "gold")
#: get_flight_status's statuses, as the policies' `Status` members.
STATUSES = {"available": "available", "on time": "on_time", "delayed": "delayed",
            "flying": "flying", "landed": "landed", "cancelled": "cancelled"}
#: The tools that return the reservation they act on.
RETURNS_RESERVATION = ("get_reservation_details", "update_reservation_flights",
                       "update_reservation_baggages", "update_reservation_passengers",
                       "cancel_reservation", "book_reservation")


def payment_kind(payment_id: Any) -> str:
    """The kind of a payment id, from the tools' own id format ('credit_card_7815826')."""
    text = str(payment_id or "")
    for kind in ("credit_card", "gift_card", "certificate"):
        if text.startswith(kind):
            return kind
    return "unknown"


def _flights(arg: Any) -> list[tuple[str, str]]:
    if not isinstance(arg, list):
        raise MappingError("update_reservation_flights", "flights")
    out = []
    for f in arg:
        if not isinstance(f, dict) or not f.get("flight_number") or not f.get("date"):
            raise MappingError("update_reservation_flights", "flights")
        out.append((str(f["flight_number"]), str(f["date"])))
    return out


def _rid(tool: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MappingError(tool, "reservation_id")
    return value.strip()


def _segments(r: dict) -> set[tuple[str, str]]:
    return {(str(s["flight_number"]), str(s["date"])) for s in r.get("flights") or []}


def itinerary(segments: Any) -> str:
    """A set of flights as one value of the policy's `itin` list: "number@date", sorted,
    joined by ","."""
    return ",".join(sorted(f"{number}@{day}" for number, day in segments))


def _cabin(tool: str, value: Any) -> str:
    if value not in CABINS:
        raise MappingError(tool, "cabin", CABINS)
    return value


def _int(tool: str, name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MappingError(tool, name)
    return value


@dataclass(frozen=True)
class Seen:
    """What the mapper keeps of the last result the agent was shown for one reservation: its
    owner (routing) and its flights (which flight statuses go to it)."""
    owner: str
    segments: frozenset[tuple[str, str]]


@dataclass
class Mapper:
    """What the harness remembers within one simulation, all of it from results the agent was
    shown in that simulation (a new `Mapper` per simulation; `audit.memory` checks every value
    against the conversation):

    - `shown`: per reservation, its owner and flights as last shown (`Seen`), for routing;
    - `bound`: per reservation, the facts its first result bound in its sequence (the
      registers: passengers, insurance, booking time, a flight dated in the past, owner,
      route), which a call that reads them carries;
    - `tiers`: the membership of each user whose profile the agent was shown;
    - `owners`: the owner of each reservation a profile listed or a result showed (A2);
    - `relayed`: the reservations whose sequence was given their owner's profile;
    - `routes`: each flight's origin and destination as a search or a reservation showed it,
      given to a flight change as its flights' endpoints (A6, the route);
    - `statuses`: each flight status shown, so a reservation shown after its flight's status
      gets that status in its own sequence (A9).

    None of it is told to the agent: what reaches the agent is the monitors' verdict on an
    event, whose values come from the agent's own call and the results it was shown."""
    shown: dict[str, Seen] = field(default_factory=dict)
    bound: dict[str, dict[str, Any]] = field(default_factory=dict)
    tiers: dict[str, str] = field(default_factory=dict)
    owners: dict[str, str] = field(default_factory=dict)
    relayed: set[str] = field(default_factory=set)
    routes: dict[str, tuple[str, str]] = field(default_factory=dict)
    statuses: dict[tuple[str, str], str] = field(default_factory=dict)
    result_of: ClassVar[dict[str, str]] = RESULT_OF
    sequence_tools: ClassVar[dict[str, str]] = SEQUENCE_TOOLS

    # -- the user's request: tau²'s user is simulated, so no request is known in advance --

    def request(self, text: str) -> list[Event]:
        return []

    # -- calls ----------------------------------------------------------------------------

    def call(self, name: str, args: dict[str, Any]) -> Event | list[Event] | None:
        a = args
        if name == "cancel_reservation":
            rid = _rid(name, a["reservation_id"])
            return self._change(rid, name, self._facts(rid, "insured", "booked_hours",
                                                       "departed"), {})
        if name == "update_reservation_flights":
            rid = _rid(name, a["reservation_id"])
            flights = _flights(a["flights"])
            return self._change(
                rid, name,
                self._facts(rid, "departed", "origin", "destination", "trip_type"), {
                    "flights": itinerary(flights),
                    "cabin": _cabin(name, a["cabin"]),
                    **self._legs(flights),
                    "payment": payment_kind(a["payment_id"])})
        if name == "update_reservation_baggages":
            rid = _rid(name, a["reservation_id"])
            total = _int(name, "total_baggages", a["total_baggages"])
            nonfree = _int(name, "nonfree_baggages", a["nonfree_baggages"])
            return self._change(rid, name, {**self._tier(rid), **self._facts(rid, "passengers")},
                                {"total_bags": total, "nonfree_bags": nonfree})
        if name == "update_reservation_passengers":
            rid = _rid(name, a["reservation_id"])
            passengers = a["passengers"]
            if not isinstance(passengers, list):
                raise MappingError(name, "passengers")
            return self._change(rid, name, self._facts(rid, "passengers"),
                                {"passenger_count": len(passengers)})
        if name == "send_certificate":
            uid = self._uid(name, a["user_id"])
            rid = str(a.get(SEQUENCE_ARG) or "").strip() or self._only_reservation(uid)
            return Event("reservation", rid, name,
                         {**self._tier(rid), **self._facts(rid, "insured", "owner")},
                         {"user_id": uid})
        if name == "book_reservation":
            uid = self._uid(name, a["user_id"])
            passengers = a["passengers"]
            payments = a["payment_methods"]
            if not isinstance(passengers, list):
                raise MappingError(name, "passengers")
            if not isinstance(payments, list):
                raise MappingError(name, "payment_methods")
            kinds = [payment_kind(p.get("payment_id") if isinstance(p, dict) else None)
                     for p in payments]
            tier = {"tier": self.tiers[uid]} if uid in self.tiers else {}
            return Event("user", f"user:{uid}", name, tier, {
                "cabin": _cabin(name, a["cabin"]),
                "passengers": len(passengers),
                "certificates": kinds.count("certificate"),
                "credit_cards": kinds.count("credit_card"),
                "gift_cards": kinds.count("gift_card"),
                "total_bags": _int(name, "total_baggages", a["total_baggages"]),
                "nonfree_bags": _int(name, "nonfree_baggages", a["nonfree_baggages"])})
        # get_reservation_details, get_user_details, search_direct_flight,
        # search_onestop_flight, list_all_airports, get_flight_status, calculate,
        # transfer_to_human_agents: no rule constrains the call (the results of the reads are
        # events).
        return None

    def _owner(self, rid: str) -> str:
        seen = self.shown.get(rid)
        return seen.owner if seen is not None else self.owners.get(rid, UNKNOWN_OWNER)

    def _tier(self, rid: str) -> dict[str, str]:
        """The owner's membership, as the reservation's sequence holds it (once relayed)."""
        owner = self._owner(rid)
        return {"tier": self.tiers[owner]} if rid in self.relayed else {}

    def _facts(self, rid: str, *names: str) -> dict[str, Any]:
        """The registers the reservation's first result bound, for a call that reads them;
        none before it was shown (the call is then refused: nothing has bound them)."""
        bound = self.bound.get(rid, {})
        return {n: bound[n] for n in names if n in bound}

    def _only_reservation(self, uid: str) -> str:
        """A certificate that names no reservation: the user's only reservation with a
        sequence. With several open, `PolicyGuard` asks the agent to name one."""
        mine = sorted(rid for rid in self.bound.keys() | self.relayed
                      if self.owners.get(rid) == uid)
        return mine[0] if len(mine) == 1 else UNKNOWN_RESERVATION

    def _change(self, rid: str, action: str, payload: dict, local: dict) -> list[Event]:
        """A change or cancellation: the owner's check (A2: it reads the membership, so it is
        refused until the owner's profile was shown) and the reservation's own, reading the
        facts it was shown (refused until it was: A3)."""
        owner = self._owner(rid)
        tier = {"tier": self.tiers[owner]} if owner in self.tiers else {}
        return [Event("user", f"user:{owner}", action, tier, {}),
                Event("reservation", rid, action, payload, local)]

    def _uid(self, action: str, uid: Any) -> str:
        if not isinstance(uid, str) or not uid.strip():
            raise MappingError(action, "user_id")
        return uid.strip()

    #: The legs whose destinations a flight change carries (`dest1`..`dest4`).
    MAX_LEGS: ClassVar[int] = 4

    def _legs(self, flights: list[tuple[str, str]]) -> dict[str, Any]:
        """A flight change's flights' endpoints, as the agent was shown them (policy.md:111:
        the policy compares them with the reservation's route). `judged` is false when the
        agent was never shown a flight's route, or for more legs than the policy holds: the
        route is then not judged."""
        legs = [self.routes.get(number) for number, _ in flights]
        judged = bool(legs) and all(leg is not None for leg in legs) \
            and len(legs) <= self.MAX_LEGS
        known = [leg for leg in legs if leg is not None][:self.MAX_LEGS] if judged else []
        destinations = [d for _, d in known] + [""] * (self.MAX_LEGS - len(known))
        return {"judged": judged,
                "start": known[0][0] if known else "",
                "end": known[-1][1] if known else "",
                **{f"dest{i + 1}": d for i, d in enumerate(destinations)}}

    # -- results --------------------------------------------------------------------------

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        if name in RETURNS_RESERVATION and isinstance(output, dict) \
                and output.get("reservation_id"):
            return self._reservation(name, output)
        if name == "get_user_details" and isinstance(output, dict) and output.get("user_id"):
            uid = str(output["user_id"])
            tier = output.get("membership")
            if tier not in TIERS:
                return []
            self.tiers[uid] = tier
            for rid in output.get("reservations") or []:
                self.owners[str(rid)] = uid
            out = [Event("user", f"user:{uid}", "user_shown", {"tier": tier}, {})]
            # Every reservation of this user, listed or shown before the profile: its
            # sequence gets the profile now.
            for rid in sorted(r for r, o in self.owners.items() if o == uid):
                out += self._relay(rid)
            return out
        if name == "get_flight_status" and isinstance(output, str):
            status = STATUSES.get(output.strip().lower())
            if status is None:
                return []
            segment = (str(args.get("flight_number")), str(args.get("date")))
            self.statuses[segment] = status
            return [Event("reservation", rid, "segment_status_shown", {}, {"status": status})
                    for rid, seen in sorted(self.shown.items()) if segment in seen.segments]
        if name in ("search_direct_flight", "search_onestop_flight") \
                and isinstance(output, list):
            for item in output:
                for flight in item if isinstance(item, list) else [item]:
                    if isinstance(flight, dict) and flight.get("flight_number"):
                        self.routes[str(flight["flight_number"])] = (
                            str(flight.get("origin")), str(flight.get("destination")))
            return []
        return []

    def _relay(self, rid: str) -> list[Event]:
        """The owner's profile, once, in the reservation's sequence."""
        owner = self.owners.get(rid)
        if rid in self.relayed or owner not in self.tiers:
            return []
        self.relayed.add(rid)
        return [Event("reservation", rid, "user_shown", {"tier": self.tiers[owner]}, {})]

    def _reservation(self, name: str, r: dict) -> list[Event]:
        rid, owner = str(r["reservation_id"]), str(r.get("user_id"))
        flights = r.get("flights") or []
        for s in flights:
            self.routes[str(s["flight_number"])] = (str(s["origin"]), str(s["destination"]))
        cabin = r.get("cabin")
        if cabin not in CABINS:
            self.shown.pop(rid, None)
            return []
        self.shown[rid] = Seen(owner=owner, segments=frozenset(_segments(r)))
        bags = int(r.get("total_baggages") or 0)
        itin = itinerary(_segments(r))
        self.owners[rid] = owner
        out = self._relay(rid)
        if rid not in self.bound:
            # The first result: it binds the facts no tool changes. A later read shows
            # nothing a rule reads that the mapper does not keep (`shown`), and the policy
            # reads the reservation once.
            booked = datetime.fromisoformat(str(r["created_at"]))
            self.bound[rid] = {
                "passengers": len(r.get("passengers") or []),
                "insured": r.get("insurance") == "yes",
                "booked_hours": Decimal(str(round((NOW - booked).total_seconds() / 3600, 2))),
                "departed": any(date.fromisoformat(str(s["date"])) < TODAY for s in flights),
                "owner": owner,
                "origin": str(r.get("origin")),
                "destination": str(r.get("destination")),
                "trip_type": str(r.get("flight_type"))}
            out.append(Event("reservation", rid, "reservation_shown",
                             {**self.bound[rid], "bags": bags, "itin": itin}, {"cabin": cabin}))
        elif name == "update_reservation_flights":
            out.append(Event("reservation", rid, "flights_updated", {"itin": itin},
                             {"cabin": cabin}))
        elif name == "update_reservation_baggages":
            out.append(Event("reservation", rid, "baggages_updated", {"bags": bags}, {}))
            return out
        elif name == "cancel_reservation":
            out.append(Event("reservation", rid, "reservation_cancelled", {}, {}))
        else:
            return out
        # Flight statuses the agent was shown before it saw these flights in this reservation,
        # replayed now (out of their order in the conversation). Exact only because the
        # policy reads statuses under O alone (tests/test_airline_status_reads.py).
        for segment in sorted(_segments(r) & self.statuses.keys()):
            out.append(Event("reservation", rid, "segment_status_shown", {},
                             {"status": self.statuses[segment]}))
        return out


def open_monitors(*, rebuild: bool = False) -> dict[str, Any]:
    return _open(DOMAIN, PARTS, rebuild=rebuild)


#: Sections of a refusal the agent is not told.
OMIT = ("Valid next actions now",)


class AirlineGuard(Tau2Guard):
    """`Tau2Guard` over the airline policies and `Mapper`, with each event's declaration for
    an S3b refusal; without the valid next actions (`OMIT`)."""

    def __init__(self, monitors: dict[str, Any] | None = None, *,
                 enforce: bool = True, explain: bool = True) -> None:
        super().__init__(monitors or open_monitors(), Mapper(), enforce=enforce,
                         explain=explain, declarations=declarations(DOMAIN, PARTS), omit=OMIT)
