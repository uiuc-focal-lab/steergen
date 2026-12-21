"""Which cases a policy change can reach: replay recorded attempts through the current
monitors (record-only, `steer.replay_baseline`) and list the cases where they would refuse
something; add the cases where the recorded steered runs were refused.

    python -m benchmark.mantra.analysis.impacted sneaky-sasquatch [--shard i/n] results/.../output.json ...
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from benchmark.mantra.analysis.replay_audit import guard
from benchmark.mantra.steer import _sop, replay_baseline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("domain")
    ap.add_argument("outputs", nargs="+", type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: replay only attempts i, i+n, ...")
    args = ap.parse_args()
    domain, (module, _) = args.domain, _sop(args.domain)
    shard, shards = map(int, args.shard.split("/"))
    now: dict[str, set[str]] = defaultdict(set)      # case -> runs the new monitors refuse in
    then: dict[str, set[str]] = defaultdict(set)     # case -> steered runs that were refused
    k = -1
    for output in args.outputs:
        run = json.loads(output.read_text())
        name = "/".join(output.parts[-5:-1:3])
        for attempt in run["attempts"]:
            k += 1
            if k % shards != shard or not isinstance(attempt.get("steps"), list):
                continue
            g = guard(module, tuple(module.PARTS), attempt["request"])
            if replay_baseline(domain, attempt, g):
                now[attempt["case"]].add(name)
            if attempt.get("refusals"):
                then[attempt["case"]].add(name)
    cases = sorted(set(now) | set(then))
    for case in cases:
        print(f"{case}: new monitors refuse in {len(now[case])} run(s); "
              f"steered runs were refused in {len(then[case])}")
    print(" ".join(cases))


if __name__ == "__main__":
    main()
