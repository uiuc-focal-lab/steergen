"""A call refused at S3a for reading a register nothing stored yet also gets where it can
still go: the shortest sequences ending in the refused call itself when its values can hold,
else the fixed-depth answer for its action. Every path shown replays."""

from __future__ import annotations

import json

import pytest
from src import api
from src.core.events import RawEvent
from src.explain.feedback import BindingFeedback

SHOP = """policy Shop { id : String
  register price  : Real
  register wprice : Real
  event order[↓price]()         well_formed price > 0
  event warranty[↓wprice]()     well_formed wprice > 0 and wprice <= 100
  event finalize[↑price, ↑wprice](local p : Real, local w : Real)
    well_formed p == price and w == wprice
  event close[]()               well_formed true
  eventLabel Order[↓price]                matches order when true
  eventLabel Warranty[↓wprice]            matches warranty when true
  eventLabel Finalize[↑price, ↑wprice]    matches finalize when true
  eventLabel Close[]                      matches close when true
  formula G(Order[↓price] implies F Warranty[↓wprice])
      and G(Order[↓price] implies F Finalize[↑price, ↑wprice])
      and G((Order[↓price] or Warranty[↓wprice]) implies not O Close[])
}"""


def _ev(action, payload=None, locals=None):
    return RawEvent("s", action, payload or {}, locals or {})


def _finalize(wprice):
    return _ev("finalize", {"price": 500, "wprice": wprice}, {"p": 500, "w": wprice})


@pytest.fixture(scope="module")
def artifact():
    return api.compile_policy(SHOP, k_max=3)


def _ordered(artifact, **options):
    session = api.Session(artifact, **options)
    assert session.check(_ev("order", {"price": 500})).accepted
    return session


def test_values_that_cannot_hold_give_the_fixed_depth_path(artifact):
    session = _ordered(artifact)
    result = session.check(_finalize(500))          # no warranty costs more than 100
    assert result.stage == "S3a"
    fb = result.feedback
    assert isinstance(fb, BindingFeedback) and fb.register == "wprice"
    assert not fb.exact
    assert fb.outcome.kind == "WITHIN" and fb.outcome.deadline == 2
    (path,) = fb.outcome.paths
    assert path.actions == ("warranty", "finalize")
    assert path.steps[-1].event.payload["price"] == 500          # the call's own value kept
    prose = api.render(result)
    assert "## When finalize can happen" in prose
    assert "Do this first: warranty(" in prose and "(wprice is then stored)" in prose
    assert "An event binding wprice must come first: warranty(wprice)" in prose  # kept
    for step in path.steps:                          # the path replays through the monitor
        assert session.check(step.event).accepted


def test_values_that_can_hold_give_the_same_call_again(artifact):
    session = _ordered(artifact)
    result = session.check(_finalize(40))
    fb = result.feedback
    assert fb.exact and fb.exact_deadline == 2
    assert all(p.steps[-1].event == _finalize(40) for p in fb.exact)
    assert "then make the same finalize call again, with the same values" in api.render(result)
    for step in fb.exact[0].steps[:-1]:
        assert session.check(step.event).accepted
    assert session.check(_finalize(40)).accepted


def test_a_register_nothing_can_store_any_more_is_impossible(artifact):
    session = api.Session(artifact)
    assert session.check(_ev("close")).accepted
    result = session.check(_finalize(40))
    fb = result.feedback
    assert fb.register == "price" and fb.outcome.kind == "IMPOSSIBLE"
    assert "nothing can store price any more" in api.render(result)


def test_json(artifact):
    data = api.result_to_dict(_ordered(artifact).check(_finalize(500)))
    assert data["binding"]["unbound_register"] == "wprice"
    assert data["binding"]["outlook"]["kind"] == "WITHIN"
    json.dumps(data)


def test_switched_off_the_refusal_is_as_before(artifact):
    result = _ordered(artifact, explain_unbound=False).check(_finalize(500))
    assert result.stage == "S3a" and result.feedback is None
    assert "When finalize can happen" not in api.render(result)


def test_other_binding_refusals_are_unchanged(artifact):
    session = _ordered(artifact)
    result = session.check(_ev("order", {"price": 700}))         # overwrites price
    assert result.stage == "S3a" and result.feedback is None
