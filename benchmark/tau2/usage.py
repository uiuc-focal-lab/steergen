"""API calls, tokens and cost, counted the same way in every arm.

Two sides of each simulation call a model:

- **the agent**: in the baseline and SteerGen arms `GuardedAgent` calls our `OpenAIModel`,
  wrapped here in `CountingModel`; in the Agent-C arm the author's closed-model routine calls
  `litellm.completion`, and the bridge keeps every raw response (`AgentCBridge.requests`),
  re-sampled ones included. A refused SteerGen call costs the model call that proposed it, and
  every Agent-C resample is a call, so the counts include what each framework spends on
  refusals;
- **the user simulator**: tau²'s own, through LiteLLM, in every arm. Each user message keeps
  its raw response (`raw_data`), so it is counted from the simulation record.

Cost is computed from tokens with one price table (`PRICES`, USD per million tokens: input,
cached input, output; the repository's convention, `benchmark/mantra/baseline.py`), so the arms
are priced identically whatever client made the call. Where a client also reports a cost
(LiteLLM, for the user simulator and Agent-C), it is kept beside it as `reported_cost_usd`.
"""

from __future__ import annotations

from typing import Any

#: USD per million tokens: (input, cached input, output).
PRICES = {"gpt-4.1": (2.00, 0.50, 8.00), "gpt-4.1-2025-04-14": (2.00, 0.50, 8.00),
          "gpt-4.1-mini": (0.40, 0.10, 1.60), "gpt-4.1-mini-2025-04-14": (0.40, 0.10, 1.60),
          # OpenAI's model page for GPT-5.4 mini (snapshot 2026-03-17); its hidden reasoning
          # tokens are billed, and counted, as output tokens
          "gpt-5.4-mini": (0.75, 0.075, 4.50), "gpt-5.4-mini-2026-03-17": (0.75, 0.075, 4.50),
          "gpt-5.6-luna": (0.20, 0.02, 1.20), "gpt-5.6-sol": (2.00, 0.20, 10.00),
          "gpt-6-luna": (0.10, 0.01, 0.50),
          # open weights served on the lab's own GPUs (vLLM): no API charge
          "qwen3-8b": (0.0, 0.0, 0.0), "qwen3.5-9b": (0.0, 0.0, 0.0)}


def price(model: str, input_tokens: int, cached: int, output_tokens: int) -> float | None:
    # a reasoning effort named in the id (`gpt-5.4-mini+medium`) is billed as the model
    p = PRICES.get(model.split("/")[-1].split("+")[0])
    if p is None:
        return None
    return round(((input_tokens - cached) * p[0] + cached * p[1] + output_tokens * p[2]) / 1e6,
                 6)


def tally(model: str, calls: int, input_tokens: int, cached: int, output_tokens: int,
          reported: float | None = None) -> dict[str, Any]:
    return {"model": model, "api_calls": calls, "input_tokens": input_tokens,
            "cached_input_tokens": cached, "output_tokens": output_tokens,
            "cost_usd": price(model, input_tokens, cached, output_tokens),
            "reported_cost_usd": None if reported is None else round(reported, 6)}


class CountingModel:
    """A `Model` that counts its API calls and tokens; everything else is the wrapped model."""

    def __init__(self, model: Any) -> None:
        self.model, self.name, self.calls = model, model.name, 0
        self.tokens = {"inputTokens": 0, "outputTokens": 0, "cachedInputTokens": 0,
                       "reasoningTokens": 0}

    def respond(self, system, messages, tools=None):
        reply = self.model.respond(system, messages, tools)
        self.calls += 1
        for key in self.tokens:
            self.tokens[key] += (reply.usage or {}).get(key, 0)
        return reply

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)

    def tally(self) -> dict[str, Any]:
        t = self.tokens
        # the part of the output tokens the model spent reasoning (billed as output)
        return {**tally(self.name, self.calls, t["inputTokens"], t["cachedInputTokens"],
                        t["outputTokens"]), "reasoning_tokens": t["reasoningTokens"]}


def _response_tokens(usage: dict | None) -> tuple[int, int, int]:
    usage = usage or {}
    details = usage.get("prompt_tokens_details") or {}
    return (usage.get("prompt_tokens") or 0, details.get("cached_tokens") or 0,
            usage.get("completion_tokens") or 0)


def user_tally(simulation: dict, model: str) -> dict[str, Any]:
    """The user simulator's calls in one tau² simulation: one per user message it generated."""
    calls, inp, cached, out, reported = 0, 0, 0, 0, 0.0
    for m in simulation.get("messages") or []:
        if m.get("role") != "user" or m.get("usage") is None:
            continue
        raw = (m.get("raw_data") or {}).get("usage") or m.get("usage")
        i, c, o = _response_tokens(raw)
        calls, inp, cached, out = calls + 1, inp + i, cached + c, out + o
        reported += m.get("cost") or 0
    return tally(model, calls, inp, cached, out, reported)


def requests_tally(requests: list[dict], model: str) -> dict[str, Any]:
    """Agent-C's calls: every raw response the bridge recorded."""
    inp = cached = out = 0
    for r in requests:
        i, c, o = _response_tokens((r.get("response") or {}).get("usage"))
        inp, cached, out = inp + i, cached + c, out + o
    return tally(model, len(requests), inp, cached, out,
                 sum(r.get("cost") or 0 for r in requests))


def total(*parts: dict[str, Any]) -> dict[str, Any]:
    """The sum of several tallies (agent and user)."""
    out = {k: sum(p[k] or 0 for p in parts)
           for k in ("api_calls", "input_tokens", "cached_input_tokens", "output_tokens")}
    costs = [p["cost_usd"] for p in parts]
    out["cost_usd"] = None if any(c is None for c in costs) else round(sum(costs), 6)
    return out
