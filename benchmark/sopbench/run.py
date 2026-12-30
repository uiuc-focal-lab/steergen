"""Run SOPBench tasks with the shared loop.

    python -m benchmark.sopbench.run --domain bank --limit 3
    python -m benchmark.sopbench.run --domain bank --ids 0 5 \
        --user-model us.anthropic.claude-sonnet-4-5-20250929-v1:0
    python -m benchmark.sopbench.run --domain bank --ids 0 --guard steergen   # compiles first

Task ids are positions in `data/SOPBench/data/<domain>_tasks.json`, in run_simulation.py's
order. Without --user-model the user is SOPBench's fixed reply (its default).
"""

from benchmark.common.cli import parser, run_all

from .env import DOMAINS, run_task, tasks


def main() -> None:
    ap = parser(__doc__.split("\n\n")[0])
    ap.add_argument("--domain", default="bank", choices=DOMAINS)
    ap.add_argument("--user-model",
                    help="model id for an LLM user, Bedrock or openai/<id> (default: none)")
    ap.add_argument("--max-steps", type=int, default=40)
    args = ap.parse_args()
    ids = args.ids or [str(i) for i in range(min(args.limit, len(tasks(args.domain))))]
    run_all("sopbench", args, ids, lambda i, model: run_task(
        args.domain, int(i), model=model, user_model=args.user_model, guard=args.guard,
        max_steps=args.max_steps))


if __name__ == "__main__":
    main()
