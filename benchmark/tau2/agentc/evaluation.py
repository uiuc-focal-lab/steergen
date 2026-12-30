"""Keep tau2's full judge input; filter only replay of calls that never executed.

This is a sequential-run adapter around the upstream EnvironmentEvaluator. Scoring and
reward aggregation remain tau2's evaluate_simulation; no local reward formula is introduced.
"""

from __future__ import annotations

from collections import Counter
from unittest.mock import patch

from .gate import strip_blocked_calls


def verify_judge_coverage(reward, task):
    """Validate the native judge's prescribed one-result-per-assertion contract.

    No score is recomputed. Premature terminations have no reward_basis and no judging.
    """
    from tau2.data_model.tasks import RewardType
    if reward.reward_basis is None or RewardType.NL_ASSERTION not in reward.reward_basis:
        return
    expected = (task.evaluation_criteria.nl_assertions or [])
    actual = [a.nl_assertion for a in (reward.nl_assertions or [])]
    if Counter(expected) != Counter(actual):
        raise RuntimeError("tau2 NL judge did not grade every prescribed assertion exactly once")


def evaluate(simulation, task, orchestrator, blocked_ids):
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    from tau2.orchestrator.modes import CommunicationMode
    from tau2.registry import registry

    for identifier in blocked_ids:
        occurrences = sum(c.id == identifier for m in simulation.messages
                          for c in (getattr(m, "tool_calls", None) or []))
        if occurrences != 1:
            raise RuntimeError(f"blocked call id {identifier!r} has {occurrences} attempts; "
                               "cannot reconstruct execution unambiguously")
    executed = strip_blocked_calls(simulation.messages, blocked_ids)
    # Check the reconstruction against what actually happened, including initial-state data.
    replay = registry.get_env_constructor(orchestrator.environment.get_domain_name())(
        solo_mode=getattr(orchestrator, "solo_mode", False))
    initial = task.initial_state
    replay.set_state(
        initialization_data=initial.initialization_data if initial else None,
        initialization_actions=initial.initialization_actions if initial else None,
        message_history=executed,
        strict=True,
    )
    actual = orchestrator.environment
    if (replay.get_db_hash() != actual.get_db_hash()
            or replay.get_user_db_hash() != actual.get_user_db_hash()):
        raise RuntimeError("tau2 replay differs from the live final database")

    calculate = EnvironmentEvaluator.calculate_reward

    def environment_reward(**kwargs):
        kwargs["full_trajectory"] = executed
        return calculate(**kwargs)

    with patch.object(EnvironmentEvaluator, "calculate_reward", side_effect=environment_reward):
        reward = evaluate_simulation(
            simulation=simulation, task=task, evaluation_type=EvaluationType.ALL,
            solo_mode=getattr(orchestrator, "solo_mode", False),
            domain=actual.get_domain_name(), mode=CommunicationMode.HALF_DUPLEX,
        )
    verify_judge_coverage(reward, task)
    return reward, executed
