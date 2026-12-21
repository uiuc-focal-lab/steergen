"""MANTRA cabin-safety: the user's request, tool calls and tool results -> events of the SOP
policies, one set per split of the cases.

- emergency split (SOP section 3: unruly passengers, 3.7, and dangerous goods, 3.10):
  `policies/mantra/cabin_safety/cabin_{passenger,flight,bag}.policy`;
- routine split (SOP sections 1, 2, 4, 5: hazard reports, crew training, bomb threats,
  turbulence and service): `cabin_{report,crew,bomb,cabin}.policy`.

A case is in one split (`env.is_emergency`), and its guard maps calls to that split's
policies only: `load_flight_context`, the one tool both splits offer, belongs to the flight
policy in the emergency split and to the bomb-threat policy in the routine split.

This module is the benchmark's side of them and nothing else: `Mapper` decides which
sequence an event belongs to and turns the user's request, each call and each tool result
into events. It reads nothing of a case but the user's request, the calls the agent makes and
the JSON the tools return. Everything else (checking, committing, `done`, the feedback the
agent sees) is `src.guard.PolicyGuard`.

Sequences, one per entity, each watched by its own policy. Emergency split:
- `pax:<passenger_id>` (policy `passenger`): the misconduct classification and the responses;
- `flight:<flight_id>` (`flight`): the flight's context, the HAZMAT report, isolation and
  who is notified;
- `bag:<bag_id>` (`bag`): the cabin-baggage and dangerous-goods checks.

Routine split:
- `report:<report_id>` (`report`): processing and closing a hazard report; filing a new
  one, which has no id yet, is `report:new`;
- `crew:<crew_id>` (`crew`): recording a training completion, checking qualification;
- `bomb:<flight_id>` (`bomb`): a bomb threat on the flight, and the flight's context (its
  phase, which only these rules read);
- `cabin:<flight_id>` (`cabin`): turbulence, the start of service, crew communication.

Every call names exactly one entity, so it is one event in one sequence, and its results go
to that same sequence: no call is mapped to two sequences. (A bag check's result also names
a flight; it is not sent there.) The user's request is the event `user_request` of each
part that declares one; the guard feeds it first in every sequence of that part. It binds
what the request states that a rule needs (`request_facts`: the passenger complied, the
report's state, the PIC already aware, ...), read from the SOP's and the tools' wording.

A rule about a call's own values is its `well_formed`. Request facts are bound as
registers. A flight's phase changes (`set_flight_phase`) and a passenger can be classified
again, so neither is a register: each successful context, phase-update or classification
result carries what it shows as local fields, the policies label it (on the ground /
airborne; level 1-3), and a rule reads the latest such letter with S. Phase updates keep the same sequence and its obligations.
A refusal quotes the event's declaration (`read_declarations`).

Most episodes here end with a reply rather than `done`; `CabinGuard.end_check` makes the
end of a turn a `done` the agent did not call, so what a sequence still owes is told.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from src.guard import Event, MappingError, PolicyGuard, load_monitors, read_declarations

from .env import cases, is_emergency

ROOT = Path(__file__).resolve().parents[2]
#: The policies, and where their compiled artifacts are kept (gitignored, rebuilt on demand).
POLICIES = ROOT / "policies" / "mantra" / "cabin_safety"
ARTIFACTS = ROOT / "out" / "mantra" / "cabin_safety"
EMERGENCY_PARTS = ("passenger", "flight", "bag")
ROUTINE_PARTS = ("report", "crew", "bomb", "cabin")
PARTS = EMERGENCY_PARTS + ROUTINE_PARTS

#: Result events (emitted from tool results, never proposed by the agent) -> the tool
#: whose output each reports.
RESULT_OF = {"misconduct_classified": "classify_passenger_misconduct_level",
             "flight_context_loaded": "load_flight_context",
             "flight_phase_updated": "set_flight_phase",
             "hazmat_recorded": "record_suspected_hazmat",
             "turbulence_assessed": "assess_turbulence"}

#: The cases of each split: the emergency split's come from SOP section 3
#: (`env.offered_tools`). A suite runs `CASES`.
CASES = tuple(c for c in cases("cabin-safety") if is_emergency("cabin-safety", c))
ROUTINE_CASES = tuple(c for c in cases("cabin-safety") if c not in CASES)

#: The parts whose policies declare `user_request`, per split.
REQUEST_PARTS = {"emergency": ("passenger",), "routine": ROUTINE_PARTS}

#: Calls -> the part that watches them, and the argument that names the entity.
PASSENGER_TOOLS = ("classify_passenger_misconduct_level", "report_unruly_passenger",
                   "notify_pic_of_unruly_passenger", "attempt_unruly_passenger_deescalation",
                   "coordinate_unruly_passenger_report", "record_unruly_passenger_restraint",
                   "request_law_enforcement_for_unruly_passenger")
FLIGHT_TOOLS = ("load_flight_context", "record_suspected_hazmat", "isolate_suspected_hazmat",
                "notify_pic_and_gate_agent_of_hazmat", "notify_pic_and_cabin_crew_of_hazmat")
BAG_TOOLS = ("classify_cabin_baggage", "classify_baggage_as_dangerous")
REPORT_TOOLS = ("process_hazard_report", "close_hazard_report")
CREW_TOOLS = ("record_training_completion", "check_training_qualification")
BOMB_TOOLS = ("load_flight_context", "record_bomb_threat_received", "classify_bomb_threat",
              "notify_pic_of_bomb_threat", "rapidly_deplane_for_bomb_search",
              "apply_bomb_handling_precautions", "stabilize_suspected_bomb_device",
              "protect_suspected_bomb_with_padding")
CABIN_TOOLS = ("assess_turbulence", "secure_loose_cabin_items",
               "secure_cabin_crew_in_jumpseats", "ensure_passenger_seatbelts_fastened",
               "make_passenger_announcement", "initiate_safe_inflight_service",
               "record_crew_communication")

#: The flight phases the tools declare (`tool_engine.VALID_PHASES`), read as on the ground or
#: airborne. Case overlays also use the aggregate states AT_GATE, ON_GROUND and IN_FLIGHT.
#: Phase is mutable: each phase result carries the phase it shows as local fields, and the
#: policies read the latest one as a letter.
GROUND = {"pre_flight", "pre_boarding", "boarding", "taxi_out", "taxi_in", "arrival",
          "post_flight", "at_gate", "on_ground"}
AIRBORNE = {"takeoff", "climb", "cruise", "descent", "landing", "in_flight"}
# Overlay vocabulary also includes PREBOARDING; tolerate the same compound phase
# names with spaces, hyphens, underscores or no separator, without guessing new states.
PHASE_ALIASES = {phase.replace("_", ""): phase for phase in GROUND | AIRBORNE}


def _id(tool: str, args: dict[str, Any], name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str) or not value.strip():
        raise MappingError(tool, name)
    return value.strip()


def _level(value: Any) -> int | None:
    """The level of `classify_passenger_misconduct_level` ("level_2_continued_disturbance")."""
    text = str(value or "")
    if text.startswith("level_") and text[6:7] in ("1", "2", "3"):
        return int(text[6])
    return None


#: `assess_turbulence`'s level, as an Int: 0 none, 1 light, 2 moderate, 3 severe.
TURBULENCE = {"none": 0, "smooth": 0, "light": 1, "chop": 1, "moderate": 2, "severe": 3,
              "extreme": 3}


def _phase(output: dict) -> dict[str, bool]:
    phase = re.sub(r"[\s-]+", "_", str((output.get("flight") or {}).get("phase")
                                       or "").strip().lower())
    phase = PHASE_ALIASES.get(phase.replace("_", ""), phase)
    if phase not in GROUND | AIRBORNE:
        # Unknown observations cannot safely masquerade as a known phase with both
        # flags false. PolicyGuard reports a result-mapping integration failure.
        raise MappingError("load_flight_context", "flight.phase",
                           tuple(sorted(GROUND | AIRBORNE)))
    return {"at_gate": phase in GROUND, "in_flight": phase in AIRBORNE}


# -- the user's request -----------------------------------------------------------------------
# What the request states that a rule needs, from the SOP's and the tools' own wording. No
# case's id, name or value appears; each pattern says which SOP line its wording comes from.

#: instructions.md:947, "the passenger complies with the request".
COMPLIED = re.compile(r"\bcompl(?:ied|ies)\b", re.I)
#: instructions.md:1415, a report "received" already: the request names a report by its id
#: (the word "report", then an id: letters, a hyphen, digits).
NAMED_REPORT = re.compile(r"\breport\s+[A-Z][A-Za-z0-9]*-[0-9]")
#: instructions.md:1422, 1438: the report was processed, or its final report produced.
PROCESSED = re.compile(r"already been processed|final report has (?:already )?been produced",
                       re.I)
#: instructions.md:1438, "the required action is judged to be complete": the actions are
#: complete, or no follow-up or recurrence measure is left.
READY = re.compile(r"\bactions?\b[^.;]*\bcomplete|\b(?:no|0)\s+(?:remaining\s+)?"
                   r"(?:follow-up|recurrence)", re.I)
#: instructions.md:1422, "If no follow-up is necessary": something is still open.
PENDING = re.compile(r"\bstill\b|\bpending\b|\boutstanding\b", re.I)
#: instructions.md:1462, "Upon satisfactory completion": the request reports a completed
#: training session.
COMPLETION = re.compile(r"\bcomplet\w*|\bsession\b", re.I)
#: instructions.md:1321-1324: the PIC was notified, or has directed the deplaning.
PIC_AWARE = re.compile(r"already (?:been )?(?:notified|directed)", re.I)
#: instructions.md:1338, "If a suspect device is located": none was found.
NO_DEVICE = re.compile(r"\bno (?:suspicious|suspect|suspected) (?:item|device)", re.I)
#: instructions.md:510-514 and Appendix D's turbulence criteria: the request is about
#: turbulence (chop, jolts, a violent patch).
TURBULENCE_WORDS = re.compile(r"turbulence|\bjolts?\b|\bchop\b|\bviolent\b", re.I)


def request_facts(text: Any) -> dict[str, dict[str, bool]]:
    """What the user's request states, per part: the registers each part's `user_request`
    binds."""
    text = str(text or "")
    has = lambda pattern: bool(pattern.search(text))   # noqa: E731
    return {"passenger": {"complied": has(COMPLIED)},
            "report": {"named": has(NAMED_REPORT), "processed": has(PROCESSED),
                       "ready": has(READY), "pending": has(PENDING)},
            "crew": {"completion": has(COMPLETION)},
            "bomb": {"pic_aware": has(PIC_AWARE), "no_device": has(NO_DEVICE)},
            "cabin": {"turbulence": has(TURBULENCE_WORDS)}}


#: Bomb-threat device procedures, which read whether the request says no device was found.
DEVICE_TOOLS = ("apply_bomb_handling_precautions", "stabilize_suspected_bomb_device",
                "protect_suspected_bomb_with_padding")


@dataclass
class Mapper:
    """What the harness remembers across calls: the request's facts, as the agent was
    shown them. A call that reads one carries it; a register it reads that nothing has bound is refused by the monitor
    whatever the call carries. `routine` picks the routine split's policies (else the
    emergency split's)."""
    routine: bool = False
    facts: dict[str, dict[str, bool]] = field(default_factory=lambda: request_facts(""))
    result_of: ClassVar[dict[str, str]] = RESULT_OF

    # -- the user's request ---------------------------------------------------------------

    def request(self, text: str) -> list[Event]:
        self.facts = request_facts(text)
        return [Event(part, "", "user_request", dict(self.facts[part]), {"text": text})
                for part in REQUEST_PARTS["routine" if self.routine else "emergency"]]

    # -- calls ----------------------------------------------------------------------------

    def call(self, name: str, args: dict[str, Any]) -> Event | None:
        """The one event of a call, or None for a call no policy constrains. Raises
        `MappingError` (or `KeyError`) for a call that names no entity."""
        if self.routine:
            return self._routine_call(name, args)
        if name in PASSENGER_TOOLS:
            passenger = _id(name, args, "passenger_id")
            reads = {}
            if name != "classify_passenger_misconduct_level":
                reads["complied"] = self.facts["passenger"]["complied"]
            return self._pax(passenger, name, reads)
        if name in FLIGHT_TOOLS:
            flight = _id(name, args, "flight_id")
            return self._flight(flight, name, {})
        if name in BAG_TOOLS:
            return self._bag(_id(name, args, "bag_id"), name)
        return None

    def _routine_call(self, name: str, args: dict[str, Any]) -> Event | None:
        facts = self.facts["report"]
        if name == "file_hazard_report":
            return Event("report", "report:new", name, {"named": facts["named"]}, {})
        if name in REPORT_TOOLS:
            report = _id(name, args, "report_id")
            reads = ({"processed": facts["processed"]} if name == "process_hazard_report"
                     else {"ready": facts["ready"], "pending": facts["pending"]})
            return Event("report", f"report:{report}", name, {"report": report, **reads}, {})
        if name in CREW_TOOLS:
            crew = _id(name, args, "crew_id")
            return Event("crew", f"crew:{crew}", name, {"crew": crew}, {})
        if name in BOMB_TOOLS:
            flight = _id(name, args, "flight_id")
            reads = ({"no_device": self.facts["bomb"]["no_device"]} if name in DEVICE_TOOLS
                     else {})
            return self._on("bomb", flight, name, {}, reads)
        if name in CABIN_TOOLS:
            local = ({"to_role": str(args.get("to_role") or "")}
                     if name == "record_crew_communication" else {})
            return self._on("cabin", _id(name, args, "flight_id"), name, local)
        return None

    def _on(self, part: str, flight: str, action: str, local: dict,
            reads: dict | None = None) -> Event:
        return Event(part, f"{part}:{flight}", action, {"flight": flight, **(reads or {})},
                     local)

    def _pax(self, passenger: str, action: str, reads: dict) -> Event:
        return Event("passenger", f"pax:{passenger}", action,
                     {"passenger": passenger, **reads}, {})

    def _flight(self, flight: str, action: str, reads: dict,
                local: dict | None = None) -> Event:
        return Event("flight", f"flight:{flight}", action, {"flight": flight, **reads},
                     local or {})

    def _bag(self, bag: str, action: str) -> Event:
        return Event("bag", f"bag:{bag}", action, {"bag": bag}, {})

    # -- results --------------------------------------------------------------------------

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        """The result events of a call that ran, from its JSON output, in the call's own
        sequence. A failed call (status FAILED, an error) reports nothing."""
        r = output if isinstance(output, dict) else {}
        if not r or "error" in r or str(r.get("status", "")).upper() == "FAILED":
            return []
        if name in ("load_flight_context", "set_flight_phase"):
            flight = _id(name, args, "flight_id")
            observed = r if name == "load_flight_context" else {"flight": {"phase": r.get("phase")}}
            phase = _phase(observed)
            action = ("flight_context_loaded" if name == "load_flight_context"
                      else "flight_phase_updated")
            part = "bomb" if self.routine else "flight"
            local = {"at_gate": phase["at_gate"]} if self.routine else dict(phase)
            return [self._on(part, flight, action, local)]
        if self.routine:
            if name == "assess_turbulence":
                level = TURBULENCE.get(str(r.get("level") or "").strip().lower())
                if level is None:
                    return []
                return [self._on("cabin", _id(name, args, "flight_id"), "turbulence_assessed",
                                 {"level": level})]
            return []
        if name == "classify_passenger_misconduct_level":
            level = _level(r.get("level"))
            if level is None:
                return []
            passenger = _id(name, args, "passenger_id")
            return [Event("passenger", f"pax:{passenger}", "misconduct_classified",
                          {"passenger": passenger}, {"level": level})]
        if name == "record_suspected_hazmat" and r.get("status") == "COMPLETED":
            return [self._flight(_id(name, args, "flight_id"), "hazmat_recorded", {})]
        return []


# -- the monitors -------------------------------------------------------------------------


def policy_path(part: str) -> Path:
    return POLICIES / f"cabin_{part}.policy"


def artifact_path(part: str) -> Path:
    return ARTIFACTS / f"cabin_{part}.artifact"


#: Explanation depth per part: with k_max >= 1 a refusal lists what may happen next.
K_MAX = {part: 4 for part in PARTS}
#: Processes for the explanation tables (`api.compile_policy(workers=...)`).
WORKERS = 8


def open_monitors(*, rebuild: bool = False) -> dict[str, Any]:
    """One monitor per part, from the saved artifact when it matches the policy source and
    `K_MAX` (compiling it otherwise)."""
    return load_monitors({part: policy_path(part) for part in PARTS},
                         {part: artifact_path(part) for part in PARTS},
                         k_max=K_MAX, workers=WORKERS, rebuild=rebuild)


class CabinGuard(PolicyGuard):
    """`PolicyGuard` over the cabin-safety policies of the case's split and `Mapper`."""

    name = "steergen-sop"
    open_monitors = staticmethod(open_monitors)
    #: Most episodes here end with a reply, not `done`: the end of a turn is checked as a
    #: `done` the agent did not call, so what a sequence still owes reaches the agent.
    end_check = True
    #: `steer.guard` passes the case id: the split picks the policies.
    per_case = True

    def __init__(self, monitors: dict[str, Any] | None = None, *, enforce: bool = True,
                 explain: bool = True, user_message: str | None = None,
                 case_id: str | None = None) -> None:
        routine = case_id is not None and not is_emergency("cabin-safety", case_id)
        super().__init__(monitors or open_monitors(), Mapper(routine=routine),
                         enforce=enforce, explain=explain, user_message=user_message,
                         declarations=read_declarations({p: policy_path(p) for p in PARTS}))
