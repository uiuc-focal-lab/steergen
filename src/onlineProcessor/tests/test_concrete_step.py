"""S3 and S4: register update, well-formedness, exact labels, the automaton step."""

from __future__ import annotations

from decimal import Decimal

import pytest

from src.automata.compile import compile_policy
from src.ingest import decode_event
from src.onlineProcessor.concrete_step import (
    StepContext,
    concrete_step,
    conjuncts,
    environment,
    replay,
)
from src.onlineProcessor.result import Decision
from src.onlineProcessor.slice_state import RegisterStore, SliceState
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

POLICY_SRC = """
policy Wire {
  id : String
  sort Channel = { Wire, ACH, Internal }

  register amount : Real
  register path   : String

  event Transfer[↓amount, ↓path](local limit : Real, local ch : Channel)
    well_formed amount > 0 and ch in [Wire, ACH]
  eventLabel Transfer[↓amount, ↓path] matches Transfer when true
  eventLabel BigTransfer[↓amount] matches Transfer when amount > limit

  event Confirm[↑amount]()
    well_formed true
  eventLabel Confirm[↑amount] matches Confirm when true

  formula G(BigTransfer[↓amount] implies F Confirm[↑amount])
}
"""


@pytest.fixture(scope="module")
def policy():
    return check(parse_policy(POLICY_SRC))


@pytest.fixture(scope="module")
def ctx(policy):
    return StepContext(policy, compile_policy(policy).dfa)


@pytest.fixture
def start(ctx):
    return SliceState(ctx.dfa.initial)


def transfer(policy, amount=5000, path="/a/1", limit=1000, ch="Wire", sid="t"):
    return decode_event(
        f'{{"id": "{sid}", "action": "Transfer", '
        f'"payload": {{"amount": {amount}, "path": "{path}"}}, '
        f'"locals": {{"limit": {limit}, "ch": "{ch}"}}}}', policy)


def confirm(policy, amount=5000, sid="t"):
    return decode_event(
        f'{{"id": "{sid}", "action": "Confirm", "payload": {{"amount": {amount}}}}}', policy)


# --- the ordering that makes the semantics right ----------------------------------


def test_registers_are_updated_before_conditions_are_evaluated(policy, ctx, start):
    """`well_formed` and `when` read nu', so a fresh bind is visible inside its own event."""
    result = concrete_step(start, transfer(policy, amount=5000, limit=1000), ctx)
    assert result.accepted
    assert result.state.store["amount"] == Decimal(5000)
    assert result.labels == {"Transfer", "BigTransfer"}


def test_labels_are_exact_not_approximated(policy, ctx, start):
    """BigTransfer fires only when its condition holds; nothing over- or under-fires."""
    small = concrete_step(start, transfer(policy, amount=10, limit=1000), ctx)
    assert small.labels == {"Transfer"}


def test_port_order_does_not_matter(policy, ctx, start):
    """`↑r` is checked against the pre-state, so binds and uses cannot race."""
    first = concrete_step(start, transfer(policy), ctx)
    assert first.accepted
    assert concrete_step(first.state, confirm(policy), ctx).accepted


# --- S3a: binding -----------------------------------------------------------------


def test_a_write_once_conflict_is_rejected_with_the_stored_value(policy, ctx, start):
    committed = concrete_step(start, transfer(policy, amount=5000), ctx).state
    result = concrete_step(committed, transfer(policy, amount=77), ctx)
    assert result.decision is Decision.REJECT_BINDING
    assert "already bound to 5000" in result.render()
    assert "5000" in result.repairs[0]


def test_rebinding_the_same_value_is_allowed(policy, ctx, start):
    committed = concrete_step(start, transfer(policy, amount=5000), ctx).state
    assert concrete_step(committed, transfer(policy, amount=5000), ctx).accepted


def test_using_an_unbound_register_is_rejected(policy, ctx, start):
    result = concrete_step(start, confirm(policy), ctx)
    assert result.decision is Decision.REJECT_BINDING
    assert "nothing has bound" in result.render()


def test_using_a_register_with_a_different_value_is_rejected(policy, ctx, start):
    committed = concrete_step(start, transfer(policy, amount=5000), ctx).state
    result = concrete_step(committed, confirm(policy, amount=1), ctx)
    assert result.decision is Decision.REJECT_BINDING


def test_the_mask_only_grows(policy, ctx, start):
    first = concrete_step(start, transfer(policy), ctx).state
    second = concrete_step(first, confirm(policy), ctx).state
    assert start.bound <= first.bound <= second.bound


# --- S3b: well-formedness ---------------------------------------------------------


def test_a_false_conjunct_is_named_in_policy_syntax(policy, ctx, start):
    result = concrete_step(start, transfer(policy, amount=0), ctx)
    assert result.decision is Decision.REJECT_LOCAL
    assert "`amount > 0`" in result.render()
    assert "amount=0" in result.render()


def test_every_failing_conjunct_is_reported(policy, ctx, start):
    result = concrete_step(start, transfer(policy, amount=-1, ch="Internal"), ctx)
    assert len(result.diagnostics) == 2
    assert "`amount > 0`" in result.render()
    assert "`ch in [Wire, ACH]`" in result.render()


def test_a_failure_points_at_the_field_in_the_models_reply(policy, ctx, start):
    """The span survives four stages: a *semantic* failure still indexes the model's text."""
    event = transfer(policy, amount=0)
    result = concrete_step(start, event, ctx)
    assert result.diagnostics[0].span == event.where("amount")
    assert result.diagnostics[0].span.column > 1


def test_conjuncts_flattens_nested_ands(policy):
    formula = policy.event_table["Transfer"].well_formed
    assert len(conjuncts(formula)) == 2


# --- nothing commits early ---------------------------------------------------------


@pytest.mark.parametrize("make,kwargs", [
    ("transfer", {"amount": 0}),            # S3b
    ("transfer", {"ch": "Internal"}),       # S3b
    ("confirm", {}),                        # S3a
])
def test_a_rejection_leaves_the_state_identical(policy, ctx, start, make, kwargs):
    event = (transfer if make == "transfer" else confirm)(policy, **kwargs)
    result = concrete_step(start, event, ctx)
    assert not result.accepted
    assert start is start and start.store.bound == frozenset()


def test_end_is_not_an_event(policy, ctx, start):
    from src.core.events import RawEvent
    result = concrete_step(start, RawEvent("t", "End", {}, {}), ctx)
    assert result.decision is Decision.REJECT_SHAPE
    assert "End is not an event" in result.render()


# --- replay -----------------------------------------------------------------------


def test_replay_of_a_prefix_yields_one_configuration(policy, ctx, start):
    events = (transfer(policy), confirm(policy))
    first = replay(events, ctx, start)
    second = replay(events, ctx, start)
    assert first.accepted
    assert first.state == second.state


def test_replay_stops_at_the_first_invalid_event(policy, ctx, start):
    result = replay((transfer(policy), transfer(policy, amount=1)), ctx, start)
    assert result.decision is Decision.REJECT_BINDING


def test_environment_binds_registers_to_post_update_values(policy, ctx):
    formula = policy.event_table["Transfer"].well_formed
    event = transfer(policy, amount=7)
    env = environment(formula, event, RegisterStore().bind("amount", Decimal(7)))
    assert {var.name: value for var, value in env.items()}["amount"] == Decimal(7)
