"""MANTRA sneaky-sasquatch: tool calls and tool results -> events of the SOP policies.

The policies (`sasquatch_{safety,diagnosis,findings,exam}.policy`) are written from the SOP and the tool
descriptions only. This module is the harness side of them: it puts a call in the
sequence of the patient it names, sends it to each policy that declares it, and turns
what a tool returned into result events. It reads nothing of a case but the user's request,
the calls the agent makes and the JSON the tools return.

One sequence per patient, `pt:<patient_id>`, watched by all four policies:
- `safety`: X-ray machine and treadmill, discharge, wrong treatments and the Head Doctor;
- `diagnosis`: which test result each SOP medicine, heart surgery or recovery bed rest
  needs first;
- `findings`: a food must match a deficiency a test found (or follow the tests' skips,
  `skip_test(reason='prev_run')`, when the user says they were already run), and limb
  surgery a fracture an X-ray found (held in lists);
- `exam`: any medicine only after listening to or inspecting the patient, the Antidote
  only after an inspection unless the request states the ingestion symptom, a food only
  after the stock was checked (or that check skipped as already done), and no test,
  check or examination redone that the request says was already done.

The exam and findings sequences are keyed by the patient and the facts of the user's
request that no tool changes (`request_facts`): which tests, checks and examinations the
request says were already done, and whether it states the SOP's ingested-poisoning
symptom. A step the SOP wants done first is a register its call or result binds and the
treatment reads, so a missing step is refused with the step to take.

`check_inventory` names no patient. The mapper remembers the patients seen so far, starting
with those the request names by patient ID (the tools' `PT-...` form): the check, and the
listing it returns (`stock_shown`), go into each of their sequences. A patient first named
after a listing needs one of their own.

The request's facts are not events: they are part of each exam and findings sequence's key
(a tuple id), so a rule reads them as `id[1]`-`id[7]`. Who extracts them is the harness's
business (`request_facts`, from the SOP's and skip_test's own wording).

Two pieces of the SOP live here, because the policy language cannot hold them as data:
- the food reference (instructions.md:167-235, and Cookies from line 109): `give_food`
  carries the nutrients the food provides;
- the reading of a vitamin/mineral result's text ("Vitamin C deficiency detected"): each
  nutrient it names becomes a `deficiency_found` event.

`SasquatchGuard` is `src.guard.PolicyGuard` with this mapping and these policies, and each
event's declaration for a refusal of its well_formed. The request's facts are the sequence
key, not events, so `Mapper.request` gives no events.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, ClassVar

from src.guard import Event, MappingError, PolicyGuard, load_monitors, read_declarations

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POLICIES = ROOT / "policies" / "mantra" / "sneaky_sasquatch"

PARTS = ("safety", "diagnosis", "findings", "exam")
#: Explanation depth per policy ("within k steps" tables up to K_MAX); the findings policy
#: holds lists, explained over its list letter view (M14). k_max=3 takes ~11 min to build
#: (diagnosis).
K_MAX = {"safety": 3, "diagnosis": 3, "findings": 3, "exam": 3}
#: Processes for the explanation tables (`api.compile_policy(workers=...)`), as the other
#: MANTRA domains build theirs. It changes how fast an artifact is built, not what it holds.
WORKERS = 8

#: Result events: emitted by the harness, never proposed by the agent; each named by the tool
#: whose result it reports.
RESULT_OF = {"treatment_result": "the treatment tool", "lab_result": "a test tool",
             "fracture_seen": "run_xray", "deficiency_found": "run_vitamin_test or "
             "run_mineral_test", "vitamin_tested": "run_vitamin_test",
             "mineral_tested": "run_mineral_test", "blood_tested": "run_blood_test",
             "patient_heard": "listen_to_patient", "patient_seen": "inspect_patient",
             "stock_shown": "check_inventory", "vitamin_skipped": "skip_test",
             "mineral_skipped": "skip_test", "blood_skipped": "skip_test",
             "examination_skipped": "skip_test", "inspection_skipped": "skip_test",
             "stock_skipped": "skip_test"}
RESULT_EVENTS = frozenset(RESULT_OF)

#: instructions.md:167-235 (Food Sources), line 109 (Cookies). Up to two nutrients a food.
FOOD_NUTRIENTS: dict[str, tuple[str, ...]] = {}
for _nutrient, _foods in {
        "Iron": ["Broccoli", "Cabbage", "Fish", "Steak"],
        "Magnesium": ["Milk", "Relish", "Cheese"],
        "Potassium": ["Banana"],
        "Zinc": ["Milk"],
        "Glucose": ["Corn", "Eggplant", "Soy Sauce", "Onion", "Yogurt", "Cake", "Soda",
                    "Cookies"],
        "Sodium": ["Pizza"],
        "Phosphorus": ["Chicken Nuggets"],
        "Vitamin A": ["Olives"],
        "Vitamin B2": ["Beef Jerky", "Orange Juice"],
        "Vitamin B9": ["Pickles"],
        "Vitamin B12": ["Sausages", "Bagged Dog Poop"],
        "Vitamin C": ["Orange", "Lemon", "Peach", "Banana", "Green Pepper"],
        "Vitamin D": ["Canned Ham", "Canned Sardines"],
        "Vitamin K": ["Frozen Pizza", "Spicy Pepper", "Avocado"],
        "Vitamin E": ["Chili", "Spicy Pepper"]}.items():
    for _food in _foods:
        FOOD_NUTRIENTS[_food.lower()] = (*FOOD_NUTRIENTS.get(_food.lower(), ()), _nutrient)

LIMBS = frozenset({"arm", "leg", "left_forearm", "left_wrist"})
TREATMENTS = ("give_medicine", "perform_surgery", "give_food", "order_bed_rest")
#: Tools whose result is a lab, vitals or imaging reading, and the reading's name.
READING = {"run_blood_test": "blood_test", "run_cholesterol_test": "cholesterol",
           "run_vitamin_test": "vitamin_test", "run_mineral_test": "mineral_test",
           "run_toxicology_test": "toxicology", "take_temperature": "temperature",
           "take_blood_pressure": "blood_pressure", "run_echo_test": "echo"}
NORMAL = frozenset({"normal", "clean", "negative", "ok"})
_DEFICIENCY = re.compile(r"([A-Z][a-z]+(?: [A-Z][0-9]*)?) deficiency")

#: The parts whose sequences are keyed by the patient and the request's facts.
KEYED = frozenset({"exam", "findings"})
#: What the request can say was already done (instructions.md:35, amended), in the order of
#: the key, id[1]-id[6]: skip_test's test names, each with the words its own description
#: gives it ("'inventory' (the food and medicine stock check), 'inspect' (the visual
#: inspection) or 'listen' (listening to the patient's symptoms)").
REPORTABLE = (("vitamin", r"vitamin"), ("mineral", r"mineral"),
              ("blood", r"\bblood\b(?![ _-]?pressure)"),
              ("inventory", r"inventory|stock"),
              ("inspect", r"inspect|visual"),
              ("listen", r"listen|symptom"))
#: A sentence that says something was already done: "already run", as instructions.md:35
#: and skip_test word it.
_DONE = re.compile(r"\balready\b", re.I)
#: instructions.md:49-51, the symptom of ingested poisoning, as the SOP words it.
INGESTION = re.compile(r"ingested something toxic", re.I)
#: A patient ID as the tools write it (load_patient: "a patient the request names by patient
#: ID (e.g., 'PT-1234')").
PATIENT_ID = re.compile(r"\bPT-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")


def request_facts(text: Any) -> tuple[bool, ...]:
    """The key's request facts (id[1]-id[7]): for each of `REPORTABLE`, whether a sentence of
    the request names it and says it was already done; and whether the request states the
    SOP's ingested-poisoning symptom."""
    text = str(text or "")
    done = [s for s in re.split(r"(?<=[.!?])\s+", text) if _DONE.search(s)]
    reported = tuple(any(re.search(words, s, re.I) for s in done) for _, words in REPORTABLE)
    return (*reported, bool(INGESTION.search(text)))


def body_part(text: Any) -> str:
    """As the tools normalize it: lower case, words joined by "_"."""
    return "_".join(str(text or "").strip().lower().replace("_", " ").split())


def food_key(name: Any) -> str:
    """"Steak (packaged)" -> "steak"."""
    return re.sub(r"\s*\(.*?\)\s*", " ", str(name or "")).strip().lower()


def is_red(result: dict) -> bool:
    """A reading's status or flag is not normal, or it lists deficiencies."""
    for key in ("status", "flag"):
        if key in result:
            return str(result[key]).strip().lower() not in NORMAL
    return bool(result.get("deficiencies"))


def details(result: dict) -> str:
    text = result.get("details") or result.get("description") or result.get("notes") or ""
    return str(text).lower()


def deficiencies(result: dict) -> list[str]:
    """The nutrients a vitamin or mineral reading names as lacking."""
    if result.get("deficiencies"):
        return [str(n) for n in result["deficiencies"]]
    if not is_red(result):
        return []
    return list(dict.fromkeys(_DEFICIENCY.findall(str(result.get("details", "")))))


class Mapper:
    """Calls and results -> events of the four policies. Every patient-bound tool names its
    patient_id; the state kept across calls is for `check_inventory`, which does not (the
    patients seen so far), and the findings already reported per sequence.

    A list appends duplicates (F3), so a second X-ray of the same broken limb, or a second
    test naming the same nutrient, would take another slot of `broken` / `deficient`. The
    findings policy only asks `x in broken` / `x in deficient`, so a repeat tells it nothing:
    each finding is reported once per sequence (`_new_findings`). Across the 43 cases there
    is at most 1 fracture and at most 2 deficiencies, within the lists' capacities (2, 3)."""

    result_of: ClassVar[dict[str, str]] = RESULT_OF

    def __init__(self) -> None:
        self.patients: list[str] = []
        self.facts: tuple[bool, ...] = (False,) * (len(REPORTABLE) + 1)
        self.reported: set[tuple] = set()   # (part, sequence key, list, value) already added

    def request(self, text: str) -> list[Event]:
        """The request's facts become every keyed sequence's key, and the patients it names
        are seen; no events."""
        self.facts = request_facts(text)
        self.patients = list(dict.fromkeys(PATIENT_ID.findall(str(text or ""))))
        self.reported = set()
        return []

    def call(self, name: str, args: dict[str, Any]) -> list[Event] | None:
        a = args
        if name == "check_inventory":
            # Any listing is the stock check skip_test names ("'inventory' (the food and
            # medicine stock check)"); only a listing of the foods binds `stock` (E3, results).
            return [self._event("exam", pid, name, {}) for pid in self.patients] or None
        if name in ("load_patient", "ask_patient", "check_patient_record",
                    "get_medical_reference"):
            return None
        if "patient_id" not in a or not str(a["patient_id"]).strip():
            raise MappingError(name, "patient_id")
        pid = str(a["patient_id"]).strip()
        out = []
        if pid not in self.patients:
            self.patients.append(pid)
        if name in ("listen_to_patient", "inspect_patient"):
            out.append(self._event("exam", pid, name, {}))
        if name == "give_food":
            out.append(self._event("exam", pid, name, {}, {"stock": pid}))
        if name in ("run_blood_test", "run_vitamin_test", "run_mineral_test"):
            out.append(self._event("exam", pid, name, {}))
        if name in ("run_xray", "stop_xray_machine", "run_echo_test", "stop_echo_treadmill",
                    "send_patient_home", "talk_to_head_doctor", *TREATMENTS):
            out.append(self._event("safety", pid, name, {}))
        if name == "skip_test":
            out.append(self._event("exam", pid, name, {
                "test": str(a.get("test_name", "")).strip().lower(),
                "prev": str(a.get("reason", "")).strip().lower() == "prev_run"}))
        if name == "give_medicine":
            medicine = str(a.get("medicine_name", "")).strip().lower()
            out.append(self._event("diagnosis", pid, name, {"medicine": medicine}))
            out.append(self._event("findings", pid, name, {"medicine": medicine}))
            out.append(self._event("exam", pid, name, {"medicine": medicine},
                                   {"examined": pid}))
        if name == "perform_surgery":
            for part in ("diagnosis", "findings"):
                out.append(self._event(part, pid, name,
                                       {"part": body_part(a.get("body_part"))}))
        if name == "give_food":
            n = (*FOOD_NUTRIENTS.get(food_key(a.get("food_name")), ()), "", "")
            out.append(self._event("findings", pid, name,
                                   {"nutrient_a": n[0], "nutrient_b": n[1]}))
        if name == "order_bed_rest":
            out.append(self._event("diagnosis", pid, name, {
                "recovery": str(a.get("recovery_type", "standard")).strip().lower()
                == "recovery"}))
        return out or None

    def _event(self, part: str, pid: str, action: str, local: dict,
               payload: dict | None = None) -> Event:
        key = (pid, *self.facts) if part in KEYED else f"pt:{pid}"
        return Event(part, key, action, {"patient": pid, **(payload or {})}, local)

    @staticmethod
    def lists_foods(args: dict[str, Any]) -> bool:
        """A `check_inventory` call that lists the foods (item_type '', 'food' or 'foods')."""
        return str(args.get("item_type") or "").strip().lower() in ("", "food", "foods")

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        r = output if isinstance(output, dict) else {}
        if name == "check_inventory":          # names no patient: every patient seen so far
            if r.get("status") != "OK" or "foods" not in r or not self.lists_foods(args):
                return []
            return [self._event("exam", pid, "stock_shown", {}, {"stock": pid})
                    for pid in self.patients]
        pid = str(args.get("patient_id", "")).strip()
        if not r or not pid or r.get("status") in ("ERROR", "NO_DATA"):
            return []
        if name == "listen_to_patient" and r.get("status") == "OK":
            return [self._event("exam", pid, "patient_heard", {}, {"examined": pid})]
        if name == "inspect_patient" and r.get("status") == "OK":
            return [self._event("exam", pid, "patient_seen", {}, {"examined": pid})]
        if name == "skip_test":
            if str(r.get("status", "")).upper() != "SKIPPED" or r.get("reason") != "prev_run":
                return []
            test = str(r.get("test_name", "")).strip().lower()
            return {"listen": [self._event("exam", pid, "examination_skipped", {},
                                           {"examined": pid})],
                    "inspect": [self._event("exam", pid, "inspection_skipped", {},
                                            {"examined": pid})],
                    "inventory": [self._event("exam", pid, "stock_skipped", {}, {"stock": pid})],
                    "vitamin": [self._event("findings", pid, "vitamin_skipped", {})],
                    "mineral": [self._event("findings", pid, "mineral_skipped", {})],
                    "blood": [self._event("findings", pid, "blood_skipped", {})]}.get(test, [])
        if name in TREATMENTS:
            return [self._event("safety", pid, "treatment_result",
                                {"outcome": str(r.get("status", ""))})]
        reading = r.get("result") if isinstance(r.get("result"), dict) else None
        if reading is None:
            return []
        if name == "run_xray":
            part = body_part(args.get("body_part"))
            out = [self._lab(pid, f"xray_{part}", reading)]
            if part in LIMBS and is_red(reading):
                out += self._new_findings([self._event("findings", pid, "fracture_seen", {},
                                                       {"broken": part})])
            return out
        if name not in READING:
            return []
        out = [self._lab(pid, READING[name], reading)]
        if name in ("run_vitamin_test", "run_mineral_test"):
            out.append(self._event("findings", pid, f"{name[4:-5]}_tested", {}))
            out += self._new_findings([self._event("findings", pid, "deficiency_found", {},
                                                   {"deficient": n})
                                       for n in deficiencies(reading)])
        if name == "run_blood_test":
            out.append(self._event("findings", pid, "blood_tested", {}))
        return out

    def _new_findings(self, events: list[Event]) -> list[Event]:
        """The finding events (one `+L` payload each) not already reported in their
        sequence; remembers them."""
        out = []
        for event in events:
            ((name, value),) = ((k, v) for k, v in event.payload.items() if k != "patient")
            seen = (event.part, event.slice_id, name, value)
            if seen not in self.reported:
                self.reported.add(seen)
                out.append(event)
        return out

    def _lab(self, pid: str, test: str, reading: dict) -> Event:
        return self._event("diagnosis", pid, "lab_result", {
            "test": test, "red": is_red(reading), "details": details(reading)})


def policy_path(part: str):
    return POLICIES / f"sasquatch_{part}.policy"


def artifact_path(part: str):
    return ROOT / "out" / "mantra" / "sop" / f"sasquatch_{part}.artifact"


def open_monitors(*, rebuild: bool = False) -> dict[str, Any]:
    """One monitor per part, from the saved artifact when it matches the policy source and
    its explanation depth (compiled and saved otherwise)."""
    return load_monitors({part: policy_path(part) for part in PARTS},
                         {part: artifact_path(part) for part in PARTS},
                         k_max=K_MAX, workers=WORKERS, rebuild=rebuild)


class SasquatchGuard(PolicyGuard):
    """`PolicyGuard` over the sneaky-sasquatch policies and `Mapper`: no behaviour of its
    own."""

    name = "steergen-sop-sasquatch"
    open_monitors = staticmethod(open_monitors)

    def __init__(self, monitors: dict[str, Any] | None = None, *, enforce: bool = True,
                 explain: bool = True, user_message: str | None = None) -> None:
        super().__init__(monitors or open_monitors(), Mapper(), enforce=enforce,
                         explain=explain, user_message=user_message,
                         declarations=read_declarations({p: policy_path(p) for p in PARTS}))
