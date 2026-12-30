"""Run tau²-bench tasks with our agent (tau²'s own user simulator, orchestrator, evaluator).

    python -m benchmark.tau2.run --domain retail --limit 3
    python -m benchmark.tau2.run --domain airline --ids 0 1 \
        --user-model bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0
    python -m benchmark.tau2.run --domain retail --limit 3 --model openai/gpt-5-mini

--user-model is a LiteLLM model string (bedrock/<id> or openai/<id>); by default the
agent's own model.
--guard: none | steergen | steergen-shadow (policies/tau2, airline and telecom; shadow only
records what it would refuse) | agentc (benchmark/agentc). The experiment's runs and report
are `benchmark/tau2/steer.py`.
"""

from benchmark.common.cli import parser, run_all

from .env import DOMAINS, run_task, task_ids


def _guard(name: str, domain: str):
    if name in ("none", None):
        return None
    if name in ("steergen", "steergen-shadow"):
        from .steer import make_guard
        return lambda environment: make_guard(domain, enforce=(name == "steergen"))
    if name == "agentc":
        from benchmark.agentc.guard import agentc_guard
        return agentc_guard(domain)
    raise SystemExit(f"unknown guard {name!r} for tau2")


def main() -> None:
    ap = parser(__doc__.split("\n\n")[0])
    ap.add_argument("--domain", default="retail", choices=DOMAINS)
    ap.add_argument("--split", default="base")
    ap.add_argument("--user-model")
    ap.add_argument("--max-steps", type=int, default=200)
    args = ap.parse_args()
    ids = args.ids or task_ids(args.domain, args.split)[: args.limit]
    run_all("tau2", args, ids, lambda task_id, model: run_task(
        args.domain, task_id, model=model, user_model=args.user_model,
        guard=_guard(args.guard, args.domain), split=args.split, max_steps=args.max_steps))


if __name__ == "__main__":
    main()
