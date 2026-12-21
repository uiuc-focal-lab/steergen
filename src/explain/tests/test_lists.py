"""M14: explanations for policies with list persistent variables.

The differentials over generated list policies live beside their list-free twins
(`test_counterfactual`, `test_cascade_paths`, `test_obligations_core`). Here: the moves the
search sees, and a named policy whose advice must name a value the list already holds.
"""

from __future__ import annotations

import pytest
from tests.list_policy_generator import generate
from tests.test_lists_offline import BANK

from src.core.events import RawEvent
from src.explain.cascade import NOW, WITHIN
from src.explain.tests.support import after, setup
from src.offlineProcessor.list_step_relation import ListStepRelation
from src.offlineProcessor.step_relation import StepRelation
from src.onlineProcessor.result import Decision

# --- the moves ----------------------------------------------------------------------------


def test_a_list_event_has_one_fresh_move():
    """Seed 3: `E1[+seen]` and `E2[+seen]` into `seen : Color[2]`. An append always takes the
    next slot (F3): one move from each fill level, none from a full list."""
    _, compiled, explainer = setup(generate(3))
    stepper = explainer.stepper
    assert isinstance(stepper.relation, ListStepRelation)

    def afters(mask, action):
        return {frozenset(m.after) for m in stepper.moves(compiled.dfa.initial, mask)
                if m.action == action}

    empty, one, two = frozenset(), frozenset({"seen#0"}), frozenset({"seen#0", "seen#1"})
    for action in ("E1", "E2"):
        assert afters(empty, action) == {one}
        assert afters(one, action) == {two}
        assert afters(two, action) == set()
    assert afters(empty, "E0") == {empty}


def test_a_set_event_has_a_present_and_a_fresh_move():
    """The same policy with `set seen : Color[2]`: with nothing stored only the fresh move
    exists; with one value both do; full, only the present one."""
    _, compiled, explainer = setup(generate(3, sets=True))
    stepper = explainer.stepper

    def afters(mask, action):
        return {frozenset(m.after) for m in stepper.moves(compiled.dfa.initial, mask)
                if m.action == action}

    empty, one, two = frozenset(), frozenset({"seen#0"}), frozenset({"seen#0", "seen#1"})
    for action in ("E1", "E2"):
        assert afters(empty, action) == {one}
        assert afters(one, action) == {one, two}
        assert afters(two, action) == {two}
    assert afters(empty, "E0") == {empty}


def test_the_plain_relation_refuses_a_list_event_rather_than_dropping_it():
    policy, compiled, _ = setup(generate(3))
    relation = StepRelation(policy, compiled.dfa)
    with pytest.raises(TypeError, match="extends a list"):
        relation.successor_mask(policy.event_table["E1"], frozenset())


# --- advice that reads the list -----------------------------------------------------------


def test_a_transfer_is_offered_to_the_one_destination_checked():
    """`transfer` needs `dest in checked`. After `login(alice)` and `check(bob)`, the only
    transfer that works now goes to bob."""
    policy, compiled, explainer = setup(BANK)
    state = after(policy, compiled.dfa, [("login", {"user": "alice"}, {}),
                                         ("check", {"checked": "bob"}, {})])
    outcome = explainer.outlook(state, "transfer")
    assert outcome.kind == NOW
    assert outcome.now.event.payload["user"] == "alice"
    assert outcome.now.event.locals["dest"] == "bob"


def test_with_nothing_checked_a_transfer_is_two_events_away():
    """With `checked` empty no transfer fits now; a `check` must come first, and the path's
    transfer goes to the destination that `check` added."""
    policy, compiled, explainer = setup(BANK)
    state = after(policy, compiled.dfa, [("login", {"user": "alice"}, {})])
    outcome = explainer.outlook(state, "transfer")
    assert outcome.kind == WITHIN and outcome.deadline == 2
    assert outcome.paths
    for path in outcome.paths:
        check, transfer = (step.event for step in path.steps)
        assert check.action == "check" and transfer.action == "transfer"
        assert transfer.locals["dest"] == check.payload["checked"]


def test_no_check_is_offered_when_the_list_is_full():
    """`checked` holds bob and carol (full). Every `check` appends (F3), so none fits."""
    policy, compiled, explainer = setup(BANK)
    state = after(policy, compiled.dfa, [("check", {"checked": "bob"}, {}),
                                         ("check", {"checked": "carol"}, {})])
    assert not [a for a in explainer.guidance(state).alternatives if a.action == "check"]


def test_a_second_check_of_a_held_value_is_offered_when_the_set_is_full():
    """With `set checked`, full with bob and carol, a `check` still fits, but only of a value
    already held: the present move, since a fresh one has no slot left."""
    bank = BANK.replace("list checked", "set checked")
    policy, compiled, explainer = setup(bank)
    state = after(policy, compiled.dfa, [("check", {"checked": "bob"}, {}),
                                         ("check", {"checked": "carol"}, {})])
    checks = [a for a in explainer.guidance(state).alternatives if a.action == "check"]
    assert checks and all(a.event.payload["checked"] in ("bob", "carol") for a in checks)


PANTRY = """policy Pantry {
  id : String
  sort Food = { Rice, Beans, Salt }
  list stock : Food[1]
  event add[+stock]() well_formed true
  eventLabel Add[+stock] matches add when true
  event serve[](local dish : Food)
    well_formed dish in stock and dish != Salt
  eventLabel Serve[] matches serve when true
  formula F Serve[]
}"""


def test_a_list_artifact_explains_a_temporal_rejection(tmp_path):
    """One slot, and only a stocked food other than Salt can be served. Adding Salt fills
    the slot with something unservable: rejected at S5, the value this event set is what
    blocks, and the feedback offers adding a servable food instead."""
    from src.api import open_monitor
    from src.artifact.build import build as build_artifact
    from src.artifact.bundle import load, save
    from src.explain.core_extract import THIS_EVENT

    artifact = build_artifact(PANTRY, explain=True, k_max=3)
    where = tmp_path / "pantry.json"
    save(artifact, where)
    monitor = open_monitor(load(where, source=PANTRY))
    rejected = monitor.check_event(RawEvent("s", "add", {"stock": "Salt"}, {}))
    assert rejected.decision == Decision.REJECT_TEMPORAL and rejected.stage == "S5"
    feedback = rejected.feedback
    assert feedback is not None and not feedback.omitted
    assert [(b.register, b.value, b.origin) for b in feedback.blocking.values] == \
        [("stock#0", "Salt", THIS_EVENT)]
    adds = [a for a in feedback.alternatives if a.action == "add"]
    assert adds and {a.event.payload["stock"] for a in adds} <= {"Rice", "Beans"}
    assert all(monitor.would_accept(a.event).accepted for a in adds)
    assert not any(a.action == "serve" for a in feedback.alternatives)   # nothing stocked
