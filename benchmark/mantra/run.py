"""Run MANTRA cases with the shared loop.

    python -m benchmark.mantra.run --domain operations --limit 3
    python -m benchmark.mantra.run --domain tau2-retail --ids case_001 case_002 --guard steergen
    python -m benchmark.mantra.run --domain cabin-safety --guard steergen-lifted

--guard: none | steergen (the case's checks, faithful) | steergen-lifted (examples/mantra/lift.py)
"""

from benchmark.common.cli import parser, run_all

from .env import DOMAINS, cases, run_case


def main() -> None:
    ap = parser(__doc__.split("\n\n")[0])
    ap.add_argument("--domain", default="operations", choices=DOMAINS)
    ap.add_argument("--max-steps", type=int, default=40)
    args = ap.parse_args()
    ids = args.ids or cases(args.domain)[: args.limit]
    run_all("mantra", args, ids, lambda case_id, model: run_case(
        args.domain, case_id, model=model, guard=args.guard, max_steps=args.max_steps))


if __name__ == "__main__":
    main()
