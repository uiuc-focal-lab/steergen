"""One Agent-C simulation per process: the earlier study's Agent-C arm, unchanged.

    $AGENTC_PYTHON -m benchmark.tau2.agentc.worker --domain airline --task 1 --seed 0 \
        --model gpt-4.1-2025-04-14 --user-model gpt-4.1-2025-04-14 \
        --max-steps 100 --max-errors 10 --max-fn-iters 3 --out rec.json

This is the Agent-C path of the earlier study's worker (`examples/tau2/agentc/worker.py` on
`codex/tau2-agentc-comparison`), step for step: tau²'s own `build_orchestrator` from the same
run configuration (`llm_agent`, `user_simulator`, temperature 0, budgets, seed); the authors'
confirmation tool installed on the orchestrator (`bridge.install_confirmation`, airline); the
authors' closed-model routine installed as the agent's generation (`bridge.install_agentc`);
`orchestrator.run()`; the earlier study's evaluation (`evaluation.evaluate`, with the
confirmation calls left out of the database replay only); and Agent-C's own end-of-trace check.
`native.py` and `evaluation.py` are byte-identical to the earlier study's; `bridge.py` is too,
but for one added shim for an Agent-C author-code gap (a proposal naming an argument the tool
does not have crashed the authors' routine; it is now re-sampled as the authors' code re-samples
any malformed proposal: `AgentCBridge._extra_arguments_are_incomplete`).

What is added only reads: the record fields the report shares with the other arms, and the
API calls, tokens and cost (`usage.py`), from the responses the bridge already records and the
user simulator's messages.

One process per simulation, under the Agent-C runtime: the authors' checker resets Z3's global
memory, and imports NLTK and Gensim. `steer.run_one` starts it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .bridge import install_agentc, install_confirmation


def make_config(domain: str, model: str, user_model: str, max_steps: int, max_errors: int,
                seed: int) -> Any:
    """The earlier study's `examples/tau2/run.make_config`, for the plan's settings."""
    from tau2.data_model.simulation import TextRunConfig

    args = SimpleNamespace(domain=domain, model=model, user_model=user_model, temperature=0.0,
                           max_steps=max_steps, max_errors=max_errors, seed=seed)
    return TextRunConfig(
        domain=args.domain,
        agent="llm_agent",
        user="user_simulator",
        llm_agent=args.model,
        llm_args_agent={"temperature": args.temperature},
        llm_user=args.user_model,
        llm_args_user={"temperature": args.temperature},
        max_steps=args.max_steps,
        max_errors=args.max_errors,
        seed=args.seed,
        num_trials=1,
    )


def prompt_hash(orchestrator: Any) -> str:
    """The earlier study's `examples/tau2/run.prompt_hash`."""
    import hashlib

    prompt = getattr(orchestrator.agent, "system_prompt", "")
    tools = [t.openai_schema for t in orchestrator.agent.tools]
    return hashlib.sha256(json.dumps({"prompt": prompt, "tools": tools},
                                     sort_keys=True).encode()).hexdigest()


def run(domain: str, task_id: str, seed: int, *, model: str, user_model: str,
        max_steps: int, max_errors: int, completion=None,
        max_fn_iters: int = 5) -> dict[str, Any]:
    from tau2.run import get_tasks
    from tau2.runner.build import build_orchestrator

    from ..usage import requests_tally, total, user_tally
    from .evaluation import evaluate

    config = make_config(domain, model, user_model, max_steps, max_errors, seed)
    task = next(t for t in get_tasks(domain) if t.id == task_id)
    orchestrator = build_orchestrator(config, task, seed=seed)
    auxiliary_ids = install_confirmation(orchestrator, domain)
    bridge = install_agentc(orchestrator, domain, completion, max_fn_iters)
    start = time.perf_counter()
    simulation = None
    executed = []
    record: dict[str, Any] = {"prompt_hash": prompt_hash(orchestrator), "error": "",
                              "max_fn_iters": max_fn_iters}
    try:
        simulation = orchestrator.run()
        simulation.policy = orchestrator.environment.get_policy()
        # Confirmations are real, DB-neutral auxiliary calls, not policy rejections.
        # Native business-DB replay cannot execute this extra tool, so omit it there
        # only. The shared evaluator checks exact live/reconstructed DB parity.
        simulation.reward_info, executed = evaluate(simulation, task, orchestrator,
                                                    auxiliary_ids)
        import z3

        checker = bridge.engine.checker
        if checker.set_trace(bridge.trace) != z3.sat:
            raise RuntimeError("Agent-C final trace is not satisfiable")
        end_result = checker.can_end()
        record["agentc_end"] = str(end_result)
        if end_result == z3.unknown:
            raise RuntimeError("Agent-C end-of-trace solver returned UNKNOWN")
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    reward = simulation.reward_info if simulation else None
    sim = simulation.model_dump(mode="json") if simulation else {}
    agent_usage = requests_tally(bridge.requests, f"openai/{model}")
    user_usage = user_tally(sim, f"openai/{user_model}")
    record.update(
        stop=str(sim.get("termination_reason", "")),
        reward=reward.reward if reward else None,
        db=reward.db_check.db_reward if reward and reward.db_check else None,
        db_match=reward.db_check.db_match if reward and reward.db_check else None,
        # Agent-C's own refusals: every proposal its checker found unsatisfiable (dropped and
        # re-sampled; the model is not told why). The earlier report's `own_refusals`.
        refused=[{"tool": d["candidate"].get("name"), "args": d["candidate"].get("arguments"),
                  "feedback": "Agent-C: unsat"} for d in bridge.decisions
                 if d["result"] == "unsat"],
        monitor_refusals=[], monitor_log=[],
        usage={"agent": agent_usage, "user": user_usage, "total": total(agent_usage,
                                                                         user_usage)},
        seconds=round(time.perf_counter() - start, 2),
        execution_messages=[m.model_dump(mode="json") for m in executed],
        auxiliary_call_ids=sorted(auxiliary_ids),
        agentc_decisions=bridge.decisions,
        agentc_requests=bridge.requests,
        agentc_turns=bridge.turns,
        agentc_trace=bridge.trace,
        # proposals naming an argument the tool does not have, re-sampled (an Agent-C
        # author-code gap; `bridge.AgentCBridge._extra_arguments_are_incomplete`)
        agentc_unknown_arguments=bridge.unknown_arguments,
        simulation=sim)
    return record


def main() -> None:
    from loguru import logger

    from benchmark.common.secrets import load_secrets

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", required=True, choices=["airline", "retail", "telecom"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--model", required=True, help="LiteLLM id, e.g. gpt-4.1-2025-04-14")
    ap.add_argument("--user-model", required=True)
    ap.add_argument("--max-steps", required=True, type=int)
    ap.add_argument("--max-errors", required=True, type=int)
    ap.add_argument("--max-fn-iters", type=int, default=5,
                    help="Agent-C's attempts per turn: the first proposal and its re-samples")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("refusing to overwrite a record")
    load_secrets()
    logger.remove()
    record = run(args.domain, args.task, args.seed, model=args.model,
                 user_model=args.user_model, max_steps=args.max_steps,
                 max_errors=args.max_errors, max_fn_iters=args.max_fn_iters)
    with args.out.open("x") as stream:
        json.dump(record, stream, indent=1, default=str)
    raise SystemExit(1 if record["error"] else 0)


if __name__ == "__main__":
    main()
