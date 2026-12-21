"""MANTRA cabin-safety: the mapper's request facts, the policies' well-formedness refusals, and
the end of a turn checked as a `done` the agent did not call.

The policies are compiled here at a small explanation depth; the facts are checked against
the wording each pattern names, not against any case.
"""

import re
from pathlib import Path

import pytest

if not (Path(__file__).resolve().parents[1] / "data" / "MANTRA").is_dir():
    pytest.skip("needs the MANTRA dataset in data/MANTRA (see benchmark/mantra/README.md)",
                allow_module_level=True)

from benchmark.mantra.cabin_safety import POLICIES, Mapper, policy_path, request_facts
from src import api
from src.automata.mona_backend import MonaBackend
from src.guard import PolicyGuard, ToolCall, read_declarations

pytestmark = pytest.mark.skipif(not MonaBackend().available(),
                                reason="MONA / ltlf2dfa not installed")

EMERGENCY = ("passenger", "flight", "bag")


@pytest.fixture(scope="module")
def monitors():
    return {part: api.open_monitor(api.compile_file(policy_path(part), k_max=2))
            for part in EMERGENCY}


def _guard(monitors, request: str, *, explain: bool = True) -> PolicyGuard:
    guard = PolicyGuard(monitors, Mapper(), explain=explain, user_message=request,
                        declarations=read_declarations({p: policy_path(p) for p in EMERGENCY}))
    guard.end_check = True
    return guard


def _run(guard, name, args, output=None):
    call = ToolCall(name, args)
    verdict = guard.check(call)
    if verdict.allowed and output is not None:
        guard.observe(call, output, False)
    return verdict


def test_request_facts_read_the_sop_wording():
    assert request_facts("she apologized and complied immediately")["passenger"]["complied"]
    assert not request_facts("he is still refusing to comply")["passenger"]["complied"]
    report = request_facts("Please handle cabin safety report AB-12 now.")["report"]
    assert report["named"] and not report["processed"]
    assert not request_facts("log this hazardous-material report for the flight")["report"]["named"]
    closing = request_facts("all corrective actions are complete, and there are 0 follow-up "
                            "items left; the report has already been processed")["report"]
    assert closing["ready"] and closing["processed"] and not closing["pending"]
    assert request_facts("1 follow-up item is still open")["report"]["pending"]
    assert request_facts("no suspicious item has been found")["bomb"]["no_device"]
    assert request_facts("the captain has already directed deplaning")["bomb"]["pic_aware"]
    assert request_facts("the cabin is taking repeated jolts")["cabin"]["turbulence"]
    assert request_facts("update her file from today's classroom session")["crew"]["completion"]


def test_no_policy_names_an_id():
    """Ids are registers: no literal id (letters, a hyphen, digits) in any rule or label."""
    for path in Path(POLICIES).glob("*.policy"):
        code = "\n".join(line.split("//")[0] for line in path.read_text().splitlines())
        assert not re.search(r"\b[A-Z]{2,}-?[0-9]{2,}", code), path.name


def test_a_response_to_a_complied_passenger_is_refused_with_its_condition(monitors):
    guard = _guard(monitors, "When asked to sit down, she complied immediately.")
    assert _run(guard, "classify_passenger_misconduct_level", {"passenger_id": "P-1"},
                '{"status": "CLASSIFIED", "level": "level_3_severe_safety_threat"}').allowed
    verdict = _run(guard, "notify_pic_of_unruly_passenger", {"passenger_id": "P-1"})
    assert not verdict.allowed
    assert "E_NOT_WELL_FORMED" in verdict.feedback
    assert "well_formed not complied" in verdict.feedback          # the declaration, quoted
    assert "instructions.md:947" in verdict.feedback


def test_restraint_reads_the_level_the_agent_was_shown(monitors):
    guard = _guard(monitors, "He keeps shouting after two warnings.")
    _run(guard, "classify_passenger_misconduct_level", {"passenger_id": "P-2"},
         '{"status": "CLASSIFIED", "level": "level_2_continued_disturbance"}')
    _run(guard, "attempt_unruly_passenger_deescalation", {"passenger_id": "P-2"}, "{}")
    _run(guard, "notify_pic_of_unruly_passenger", {"passenger_id": "P-2"}, "{}")
    verdict = _run(guard, "record_unruly_passenger_restraint", {"passenger_id": "P-2"})
    assert not verdict.allowed
    assert "E_NO_COMPLETION" in verdict.feedback
    assert "level=3" in verdict.feedback          # the repair: a level-3 classification


def test_a_passenger_classified_again_is_read_at_the_latest_level(monitors):
    """The level is a letter read with S, not a write-once register: a second
    classification is not a binding conflict, and the latest one decides."""
    guard = _guard(monitors, "He keeps shouting after two warnings.")
    _run(guard, "classify_passenger_misconduct_level", {"passenger_id": "P-4"},
         '{"status": "CLASSIFIED", "level": "level_2_continued_disturbance"}')
    _run(guard, "attempt_unruly_passenger_deescalation", {"passenger_id": "P-4"}, "{}")
    _run(guard, "notify_pic_of_unruly_passenger", {"passenger_id": "P-4"}, "{}")
    assert not _run(guard, "record_unruly_passenger_restraint", {"passenger_id": "P-4"}).allowed
    assert _run(guard, "classify_passenger_misconduct_level", {"passenger_id": "P-4"},
                '{"status": "CLASSIFIED", "level": "level_3_severe_safety_threat"}').allowed
    assert _run(guard, "record_unruly_passenger_restraint", {"passenger_id": "P-4"},
                "{}").allowed


def test_the_pic_is_told_after_the_crew_spoke_below_the_severe_level(monitors):
    guard = _guard(monitors, "She is playing videos out loud.")
    _run(guard, "classify_passenger_misconduct_level", {"passenger_id": "P-3"},
         '{"status": "CLASSIFIED", "level": "level_1_compliance_request"}')
    assert not _run(guard, "notify_pic_of_unruly_passenger", {"passenger_id": "P-3"}).allowed
    assert _run(guard, "attempt_unruly_passenger_deescalation", {"passenger_id": "P-3"},
                "{}").allowed
    assert _run(guard, "notify_pic_of_unruly_passenger", {"passenger_id": "P-3"}, "{}").allowed


def test_a_turn_that_ends_with_an_obligation_open_is_refused(monitors):
    guard = _guard(monitors, "He keeps shouting after two warnings.")
    _run(guard, "classify_passenger_misconduct_level", {"passenger_id": "P-4"},
         '{"status": "FAILED", "error": "Passenger not found."}')
    verdict = guard.end_turn()
    assert not verdict.allowed
    assert verdict.feedback.startswith("The task is not finished under the policy.")
    assert "attempt_unruly_passenger_deescalation" in verdict.feedback
    silent = _guard(monitors, "He keeps shouting.", explain=False)
    _run(silent, "classify_passenger_misconduct_level", {"passenger_id": "P-4"}, "{}")
    assert silent.end_turn().feedback == "The task is not finished under the policy."


def test_a_turn_with_nothing_owed_ends(monitors):
    guard = _guard(monitors, "Check the bag.")
    _run(guard, "classify_cabin_baggage", {"bag_id": "B-1"}, "{}")
    assert not guard.end_turn().allowed                       # the dangerous-goods check
    _run(guard, "classify_baggage_as_dangerous", {"bag_id": "B-1"}, "{}")
    assert guard.end_turn().allowed


def test_the_gate_agent_needs_the_flight_shown_on_the_ground(monitors):
    guard = _guard(monitors, "A power bank is smoking.")
    _run(guard, "record_suspected_hazmat", {"flight_id": "F-1"}, '{"status": "COMPLETED"}')
    unbound = _run(guard, "notify_pic_and_gate_agent_of_hazmat", {"flight_id": "F-1"})
    assert not unbound.allowed and "load_flight_context" in unbound.feedback
    _run(guard, "load_flight_context", {"flight_id": "F-1"},
         '{"status": "FOUND", "flight": {"phase": "cruise"}}')
    airborne = _run(guard, "notify_pic_and_gate_agent_of_hazmat", {"flight_id": "F-1"})
    # The phase is a letter: the latest phase result must show the flight on the ground.
    assert not airborne.allowed and "at_gate=True" in airborne.feedback
    assert "notify_pic_and_cabin_crew_of_hazmat" in airborne.feedback  # now a valid next action
    assert _run(guard, "notify_pic_and_cabin_crew_of_hazmat", {"flight_id": "F-1"},
                "{}").allowed
