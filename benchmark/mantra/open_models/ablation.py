"""A small steered ablation: chosen cases, several attempts each, into a folder of its own.

    VLLM_BASE_URL=http://127.0.0.1:8012/v1 python -m benchmark.mantra.open_models.ablation \
        sneaky-sasquatch vllm/qwen3.5-9b results/mantra-ablation/<name> 3 case_008 case_010

Each attempt is `steer.run_steered` (with the monitors' feedback, or `--no-explain`), as a
suite run records it; the folder's `output.json` holds every attempt. `--reasoning-effort=X`
is passed to the API (an OpenAI reasoning model), as the baseline's `--reasoning-effort`.
"""

import sys
from pathlib import Path

from benchmark.common.secrets import load_secrets
from benchmark.mantra.steer import run_steered


def main() -> None:
    explain = "--no-explain" not in sys.argv
    effort = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--reasoning-effort=")),
                  None)
    domain, model, folder, attempts, *cases = [a for a in sys.argv[1:] if a != "--no-explain"
                                               and not a.startswith("--reasoning-effort=")]
    load_secrets()
    folder = Path(folder)
    for case_id in cases:
        for _ in range(int(attempts)):
            r = run_steered(domain, case_id, model=model, folder=folder, explain=explain,
                            reasoning_effort=effort)
            print(f"  {domain} {case_id} #{r['attempt']}: {'PASS' if r['passed'] else 'fail'} "
                  f"{r['checks_passed']}/{r['checks']} refused={len(r['refusals'])}", flush=True)


if __name__ == "__main__":
    main()
