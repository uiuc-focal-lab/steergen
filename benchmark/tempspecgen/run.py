"""Run TempSpecGen cases: one program per prompt, scored by TempSpecGen's evaluator.

    python -m benchmark.tempspecgen.run --scenario bank_manager --limit 3
    python -m benchmark.tempspecgen.run --scenario teladoc --mode workflow \
        --guard steergen --rounds 3

--guard steergen: dry-run each draft behind the scenario's verified rules and ask for a
revision on a refusal (see env.py). --policy none: the released code's prompt without the
(missing) policy file.
"""

from benchmark.common.cli import parser, run_all

from .env import SCENARIOS, case_ids, run_case


def main() -> None:
    ap = parser(__doc__.split("\n\n")[0])
    ap.add_argument("--scenario", default="bank_manager", choices=list(SCENARIOS))
    ap.add_argument("--mode", default="goal", choices=("goal", "workflow"))
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--policy", default="reconstructed", choices=("reconstructed", "none"))
    args = ap.parse_args()
    ids = args.ids or case_ids(args.scenario)[: args.limit]
    run_all("tempspecgen", args, ids, lambda trace_id, model: run_case(
        args.scenario, trace_id, mode=args.mode, model=model, guard=args.guard,
        rounds=args.rounds, policy=args.policy))


if __name__ == "__main__":
    main()
