"""M9c.7: the monitor's temporal rejections, explained — as data, JSON and prose."""

from __future__ import annotations

import json

import pytest
from tests.explain_policies import COUNTDOWN, OWNER_RELEASE, SMALL_CONFIRM, load

from src.core.events import RawEvent
from src.explain import to_dict, to_json, to_prose
from src.explain.cascade import IMPOSSIBLE, NOW, WITHIN
from src.explain.core_extract import CORE, THIS_EVENT, CoreResult
from src.onlineProcessor.monitor import build
from src.onlineProcessor.result import Decision

BIG = '{"id": "t", "action": "Transfer", "payload": {"amount": 5000}, "locals": {"limit": 1}}'


@pytest.fixture(scope="module")
def small():
    policy, compiled = load(SMALL_CONFIRM)
    return policy, compiled


def explaining(policy, compiled, **kwargs):
    return build(policy, compiled, explain=True, **kwargs)


def test_no_explainer_no_feedback(small):
    rejected = build(*small).check_candidate(BIG)
    assert rejected.decision == Decision.REJECT_TEMPORAL and rejected.feedback is None


def test_small_confirm(small):
    monitor = explaining(*small)
    history, table = list(monitor.history), monitor.table
    rejected = monitor.check_candidate(BIG)
    assert monitor.table is table and monitor.history == history      # nothing committed
    fb = rejected.feedback
    assert fb.stage == "S5" and fb.labels == {"Transfer", "Big"}
    assert fb.blocking.status == CORE and fb.blocking.minimal
    assert [(b.register, b.origin) for b in fb.blocking.values] == [("amount", THIS_EVENT)]
    assert fb.owed_after.required_actions == ("Confirm",)
    assert fb.outcome.kind == NOW and fb.outcome.now.event.action == "Transfer"
    prose = to_prose(fb)
    assert "## Rejected event\nTransfer(amount=5000, limit=1) [labels: Big, Transfer]" in prose
    assert ("## Why\nWith amount = 5000 (set by this event), no compliant completion "
            "exists.") in prose
    assert "## This event would oblige\n- Confirm" in prose
    assert "## When Transfer can still happen\nTransfer is still possible now, e.g. " \
        "Transfer(" in prose
    assert prose in rejected.render()


def test_countdown_structural_rejection_with_a_path():
    policy, compiled = load(COUNTDOWN)
    monitor = explaining(policy, compiled)
    assert monitor.check_candidate(
        '{"id": "s", "action": "Start", "payload": {"c": "G"}, "locals": {}}').accepted
    rejected = monitor.check_candidate(
        '{"id": "s", "action": "Fire", "payload": {"c": "G"}, "locals": {}}')
    fb = rejected.feedback
    assert fb.stage == "S4" and fb.blocking is None and not fb.owed_after.can_end
    assert fb.outcome.kind == WITHIN and fb.outcome.deadline == 4
    # The rejected call itself (Fire with c='G') is accepted after three Steps: the
    # feedback says so, and shows the sequence ending in that very call.
    assert fb.outcome.exact_deadline == 4
    assert all((s.action, dict(s.payload), dict(s.locals))
               == (fb.event.action, dict(fb.event.payload), dict(fb.event.locals))
               for s in (p.steps[-1].event for p in fb.outcome.exact))
    prose = to_prose(fb)
    assert "## Why\nThis call is not allowed yet: 3 other steps must come first." in prose
    assert "## To make this call acceptable, do first (each sequence ends in your call)\n" \
        in prose
    assert ("1. Step() [labels: Step] -> Step() [labels: Step] -> Step() [labels: Step] "
            "-> Fire(c='G') [labels: Fire]") in prose


def test_owner_release_names_the_slice():
    policy, compiled = load(OWNER_RELEASE)
    monitor = explaining(policy, compiled)
    rejected = monitor.check_candidate(
        '{"id": "alice", "action": "claim", "payload": {"owner": "bob"}, "locals": {}}')
    fb = rejected.feedback
    assert {b.register for b in fb.blocking.values} == {"owner", "id"}
    assert fb.outcome.kind == NOW and fb.outcome.now.event.payload["owner"] == "alice"
    assert "id = 'alice'" in to_prose(fb)


def test_json_carries_the_same_facts(small):
    fb = explaining(*small).check_candidate(BIG).feedback
    data = json.loads(to_json(fb))
    assert data == json.loads(json.dumps(to_dict(fb)))
    assert data["rejected"]["event"]["payload"] == {"amount": 5000}
    assert data["rejected"]["labels"] == ["Big", "Transfer"]
    assert data["blocking_values"]["values"] == [
        {"register": "amount", "value": 5000, "origin": THIS_EVENT}]
    assert data["owed_after_this_event"]["must_still_happen"]["actions"] == ["Confirm"]
    assert data["action_outlook"]["kind"] == NOW
    assert all("labels" in a for a in data["alternatives"])


def test_automaton_states_and_edges_are_never_shown(small):
    """They are the monitor's implementation: the model sees events, labels and values."""
    import re
    policy, compiled = load(COUNTDOWN)
    monitor = explaining(policy, compiled)
    monitor.check_candidate('{"id": "s", "action": "Start", "payload": {"c": "G"}, '
                            '"locals": {}}')
    rejections = [
        explaining(*small).check_candidate(BIG),                          # S5, with a core
        monitor.check_candidate('{"id": "s", "action": "Fire", "payload": {"c": "G"}, '
                                '"locals": {}}'),                           # S4, with paths
    ]
    for rejected in rejections:
        text = rejected.render()
        assert not re.search(r"\bq\d|\bedge\b|\bstate\b", text), text
        data = json.dumps(to_dict(rejected.feedback))
        assert '"edge"' not in data and '"state"' not in data
        assert rejected.feedback.edge is not None      # still on the value, for inspection


def test_hidden_labels_are_never_shown():
    from tests.explain_policies import QUIET
    policy, compiled = load(QUIET)
    monitor = explaining(policy, compiled)
    assert monitor.check_candidate(
        '{"id": "s", "action": "Ping", "payload": {"c": "R"}, "locals": {}}').accepted
    assert monitor.check_candidate(
        '{"id": "s", "action": "Pong", "payload": {"c": "R"}, "locals": {}}').accepted
    fb = monitor.explainer.explain("REJECT_TEMPORAL", "S5", monitor.state_of("s"),
                                   RawEvent("s", "Ping", {"c": "R"}, {}), None)
    assert "@" not in to_json(fb) and "@" not in to_prose(fb)


# --- budget and UNKNOWN -------------------------------------------------------------------


def test_an_exhausted_budget_omits_rather_than_guesses(small):
    rejected = explaining(*small, explain_budget_ms=0).check_candidate(BIG)
    fb = rejected.feedback
    assert fb.outcome is None and fb.alternatives == ()
    assert "where the action can still go" in fb.omitted
    assert "## Not determined\n" in to_prose(fb)
    assert "- where the action can still go" in to_prose(fb)
    assert "no action can be taken" not in to_prose(fb)


def test_an_unknown_core_is_omitted(small, monkeypatch):
    import src.explain.feedback as feedback
    monkeypatch.setattr(feedback, "blocking_values",
                        lambda *a, **k: CoreResult("UNKNOWN"))
    fb = explaining(*small).check_candidate(BIG).feedback
    assert fb.blocking is None and "blocking values" in fb.omitted
    assert "## Why" not in to_prose(fb)


def test_an_unknown_answer_leaves_the_outlook_out(monkeypatch):
    policy, compiled = load(COUNTDOWN)
    monitor = explaining(policy, compiled)
    monitor.check_candidate('{"id": "s", "action": "Start", "payload": {"c": "G"}, '
                            '"locals": {}}')
    monkeypatch.setattr(monitor.explainer, "ask", lambda *a, **k: "UNKNOWN")
    fb = monitor.check_candidate(
        '{"id": "s", "action": "Fire", "payload": {"c": "G"}, "locals": {}}').feedback
    assert fb.outcome is None and "where the action can still go" in fb.omitted


# --- dry runs -----------------------------------------------------------------------------


def test_would_accept_commits_nothing(small):
    monitor = build(*small)
    ok = ('{"id": "t", "action": "Transfer", "payload": {"amount": 5}, '
          '"locals": {"limit": 100}}')
    from src.ingest import decode_event
    event = decode_event(ok, monitor.ctx.policy)
    table = monitor.table
    assert monitor.would_accept(event).accepted
    assert monitor.table is table and monitor.history == []
    end = RawEvent("t", "End", {}, {})
    assert monitor.would_accept(end).accepted
    assert monitor.table is table and monitor.history == []


def test_impossible_is_reported():
    policy, compiled = load(COUNTDOWN)
    monitor = explaining(policy, compiled)
    monitor.check_candidate('{"id": "s", "action": "Start", "payload": {"c": "R"}, '
                            '"locals": {}}')
    state = monitor.state_of("s")
    fb = monitor.explainer.explain("REJECT_TEMPORAL", "S4", state,
                                   RawEvent("s", "Fire", {"c": "R"}, {}), None)
    assert fb.outcome.kind == IMPOSSIBLE
    assert "Fire can no longer happen in this sequence." in to_prose(fb)
