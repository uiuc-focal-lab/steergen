"""A refused `End` (the paper's `eog`): the shortest ways to finish the sequence, each replayed
concretely, then `End`."""

from __future__ import annotations

import json

import pytest
from src import api
from src.core.events import RawEvent
from src.explain.feedback import EndFeedback

ORDER = """policy Order { id : String
  register price  : Real
  register wprice : Real
  event order[↓price]()         well_formed price > 0
  event warranty[↓wprice]()     well_formed wprice > 0 and wprice <= 100
  event finalize[↑price, ↑wprice](local total : Real, local p : Real, local w : Real)
    well_formed p == price and w == wprice and total == p + w
  event browse[]()              well_formed true
  eventLabel Order[↓price]                matches order when true
  eventLabel Warranty[↓wprice]            matches warranty when true
  eventLabel Finalize[↑price, ↑wprice]    matches finalize when true
  formula G(Order[↓price] implies F Warranty[↓wprice])
      and G(Order[↓price] implies F Finalize[↑price, ↑wprice])
}"""


def _ev(action, payload=None):
    return RawEvent("s", action, payload or {}, {})


@pytest.fixture(scope="module")
def artifact():
    return api.compile_policy(ORDER, k_max=3)


def _ordered(artifact, **options):
    session = api.Session(artifact, **options)
    assert session.check(_ev("order", {"price": 500})).accepted
    return session


def test_a_refused_end_gives_the_shortest_completion(artifact):
    session = _ordered(artifact)
    result = session.end("s")
    assert not result.accepted
    fb = result.feedback
    assert isinstance(fb, EndFeedback)
    assert fb.depth == 2
    assert {p.actions for p in fb.paths} == {("warranty", "finalize")}
    prose = api.render(result)
    assert "## Shortest ways to end this sequence (2 event(s), then End)" in prose
    assert "-> End" in prose
    assert "Finish the sequence before ending it: warranty(" in prose
    data = api.result_to_dict(result)
    assert data["end"]["within_events"] == 2
    assert [s["event"]["action"] for s in data["end"]["paths"][0]] == ["warranty", "finalize"]
    json.dumps(data)


def test_every_path_shown_really_ends(artifact):
    """Replaying a shown path through the monitor and then ending is accepted."""
    session = _ordered(artifact)
    (path,) = session.end("s").feedback.paths
    for step in path.steps:
        assert session.check(step.event).accepted
    assert session.end("s").accepted


def test_nothing_found_within_k_max_falls_back():
    artifact = api.compile_policy(ORDER, k_max=1)
    result = _ordered(artifact).end("s")
    fb = result.feedback
    assert fb.depth is None and fb.paths == ()
    prose = api.render(result)
    assert "No way to end this sequence within 1 events was found." in prose
    assert "Finish what this sequence started before ending it" in prose


def test_without_explanations_the_refusal_is_unchanged(artifact):
    result = _ordered(artifact, explain=False).end("s")
    assert result.feedback is None
    assert "Shortest ways" not in api.render(result)


def test_an_end_that_is_allowed_is_still_accepted(artifact):
    session = api.Session(artifact)
    assert session.check(_ev("browse")).accepted
    assert session.end("s").accepted
