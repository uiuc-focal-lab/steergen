"""`strip_blocked_calls`, verbatim from the earlier study's gate (`examples/tau2/gate.py` on
`codex/tau2-agentc-comparison`), the one function of it the Agent-C arm's evaluation
(`evaluation.py`, also verbatim) imports. Nothing else of that gate is used.
"""

from __future__ import annotations

from typing import Any


def strip_blocked_calls(messages: list[Any], blocked_call_ids: set[str]) -> list[Any]:
    """Remove blocked tool calls, and their results, from a trajectory before evaluation.

    This is **required for the enforcement arm to be scored correctly**, not a cosmetic
    cleanup. tau^2-bench reconstructs the final database by replaying the trajectory's
    mutating tool calls into a fresh environment and comparing each response with the
    recorded one (`Environment.set_state`). A blocked call never ran, so:

    * its recorded result is steergen's rejection, which cannot match what a replay returns,
      and `strict_replay` raises on the mismatch; and — much worse —
    * the replay would *execute the very write the gate refused*, so the database the
      enforcement arm is scored against would contain the write that never happened.

    tau^2-bench already does exactly this for a hallucinated tool name, with the same
    justification given in its own comment: the live environment returned an error and made no
    state change, so the call is replayed as a no-op. A blocked call is that case.

    A message whose every tool call was blocked is dropped with its results; one with a mix
    keeps the calls that ran. This function is only for database replay; other evaluators
    receive the unmodified original history through `evaluation.py`.
    """
    if not blocked_call_ids:
        return messages
    kept: list[Any] = []
    for message in messages:
        nested = getattr(message, "tool_messages", None)
        if nested is not None:
            surviving_results = [m for m in nested if m.id not in blocked_call_ids]
            if surviving_results:
                kept.append(message.model_copy(update={"tool_messages": surviving_results}))
            continue
        identifier = getattr(message, "id", None)
        if getattr(message, "role", None) == "tool" and identifier in blocked_call_ids:
            continue
        calls = getattr(message, "tool_calls", None)
        if calls:
            surviving = [c for c in calls if c.id not in blocked_call_ids]
            if not surviving:
                continue
            if len(surviving) != len(calls):
                message = message.model_copy(update={"tool_calls": surviving})
        kept.append(message)
    return kept
