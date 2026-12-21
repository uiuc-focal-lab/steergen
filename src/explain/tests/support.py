"""Shared setup for the M9c explanation tests."""

from __future__ import annotations

from functools import lru_cache

from tests.explain_policies import load

from src.core.events import RawEvent
from src.core.policy import uses_lists
from src.explain import Explainer
from src.offlineProcessor.baseline import ExplicitOracle, configurations
from src.offlineProcessor.channel import coreach_for, with_hidden_labels_for
from src.offlineProcessor.list_baseline import ListExplicitOracle, list_configurations
from src.onlineProcessor.concrete_step import concrete_step
from src.onlineProcessor.monitor import build
from src.onlineProcessor.slice_state import RegisterStore, SliceState


@lru_cache(maxsize=64)
def setup(source: str, k_max: int = 3):
    """(policy, compiled, explainer) — one explainer per policy, its tables shared."""
    policy, compiled = load(source)
    table = coreach_for(policy, compiled.dfa)
    return policy, compiled, Explainer(policy, compiled.dfa, table, k_max=k_max)


def monitor_at(policy, compiled, state: SliceState):
    """A fresh monitor whose slice `state.slice_id` is already in `state`."""
    monitor = build(policy, compiled)
    monitor.table = monitor.table.with_slice(state.slice_id, state)
    return monitor


def after(policy, dfa, events, slice_id: str = "s") -> SliceState:
    """The configuration reached by `(action, payload, locals)` triples."""
    from src.onlineProcessor.concrete_step import StepContext
    ctx = StepContext(policy, dfa)
    state = SliceState(dfa.initial, RegisterStore(), slice_id)
    for action, payload, locals_ in events:
        result = concrete_step(state, RawEvent(slice_id, action, payload, locals_), ctx)
        assert result.accepted, result
        state = result.state
    return state


def oracle_for(policy, dfa, **kw) -> ExplicitOracle:
    """The explicit oracle of the policy's channel: a list policy's offers `+L` values."""
    return (ListExplicitOracle if uses_lists(policy) else ExplicitOracle)(policy, dfa, **kw)


def configurations_for(oracle: ExplicitOracle, slice_ids) -> list[SliceState]:
    if isinstance(oracle, ListExplicitOracle):
        return list_configurations(oracle, slice_ids)
    return configurations(oracle, slice_ids)


def action_oracle(explainer, action: str, k: int | None = None):
    """The explicit oracle for "`action` within k" / "eventually", reading action names."""
    from src.offlineProcessor.letters import action_objective
    policy = with_hidden_labels_for(explainer.policy)
    objective = action_objective(policy, action, k)
    return oracle_for(policy, explainer.dfa, objective=objective)


__all__ = ["action_oracle", "after", "configurations_for", "monitor_at", "oracle_for",
           "setup"]
