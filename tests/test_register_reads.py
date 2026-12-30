"""A read (`↑r`) of a register nothing has bound is refused, online and offline alike, and
the refusal reaches the agent with the events that would bind it.

Online it is S3a's `E_UNBOUND_USE`; offline the event cannot fire from a mask without `r`,
so no table entry counts on it. A false `well_formed` and a read of the wrong value are
refused at S3 too, each with the fix.
"""

from __future__ import annotations

from src import api
from src.automata.compile import compile_policy
from src.core.events import RawEvent
from src.guard import Event, PolicyGuard, ToolCall
from src.offlineProcessor.step_relation import StepRelation
from src.onlineProcessor.concrete_step import E_UNBOUND_USE
from src.onlineProcessor.result import Decision
from src.parser.parse import parse
from src.parser.typecheck import check

PAY = """
policy Pay {
  id : String
  register amount : Int
  event shown[↓amount]()
    well_formed true
  eventLabel Shown[↓amount] matches shown when true
  event pay[↑amount](local paid : Int)
    well_formed paid >= 0 and paid <= amount
  eventLabel Pay[↑amount] matches pay when true
  formula G(Pay[↑amount] implies O Shown[↓amount])
}
"""


def pay(paid: int, amount: int = 10) -> RawEvent:
    return RawEvent("s", "pay", {"amount": amount}, {"paid": paid})


def test_a_read_before_any_bind_is_refused_and_names_the_binders():
    monitor = api.open_monitor(api.compile_policy(PAY, k_max=2))
    result = api.check(monitor, pay(5))
    assert result.decision is Decision.REJECT_BINDING and result.codes == (E_UNBOUND_USE,)
    assert result.repairs == ("an event binding amount must come first: shown(amount)",)
    assert api.check(monitor, RawEvent("s", "shown", {"amount": 10}, {})).accepted
    assert api.check(monitor, pay(5)).accepted


def test_an_unbound_read_is_refused_even_without_a_value_offered():
    """The caller may not know a value yet: the read is still what is refused, not the
    missing field."""
    monitor = api.open_monitor(api.compile_policy(PAY, k_max=2))
    result = api.check(monitor, RawEvent("s", "pay", {}, {"paid": 5}))
    assert result.codes == (E_UNBOUND_USE,)


def test_offline_the_read_cannot_fire_from_an_unbound_mask():
    checked = check(parse(PAY))
    relation = StepRelation(checked, compile_policy(checked).dfa)
    schema = checked.event_table["pay"]
    assert relation.successor_mask(schema, frozenset()) is None
    assert relation.successor_mask(schema, frozenset({"amount"})) == frozenset({"amount"})


class _Mapper:
    result_of = {"shown": "show_amount"}

    def request(self, text):
        return []

    def call(self, name, args):
        return Event("p", "s", "pay", {"amount": args["amount"]}, {"paid": args["paid"]}) \
            if name == "pay" else None

    def results(self, name, args, output):
        return [Event("p", "s", "shown", {"amount": output["amount"]}, {})] \
            if name == "show_amount" else []


def test_every_s3_refusal_reaches_the_agent_with_its_fix():
    guard = PolicyGuard({"p": api.open_monitor(api.compile_policy(PAY, k_max=2))}, _Mapper())
    unbound = guard.check(ToolCall("pay", {"paid": 5, "amount": 10}, "1"))
    assert not unbound.allowed and "E_UNBOUND_USE" in unbound.feedback
    # the binding result event is named by the tool that shows it
    assert "a show_amount result showing (amount)" in unbound.feedback
    guard.observe(ToolCall("show_amount", {}, "2"), '{"amount": 10}', False)
    too_much = guard.check(ToolCall("pay", {"paid": 50, "amount": 10}, "3"))
    assert not too_much.allowed and "REJECT_LOCAL" in too_much.feedback
    assert "Make `paid <= amount` true" in too_much.feedback
    wrong = guard.check(ToolCall("pay", {"paid": 5, "amount": 99}, "4"))
    assert not wrong.allowed and "Pass 10 for amount" in wrong.feedback
    assert guard.check(ToolCall("pay", {"paid": 5, "amount": 10}, "5")).allowed
