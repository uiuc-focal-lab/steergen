"""Check that a tau² domain's policies cannot produce conflicting future extensions: MANTRA's
`benchmark.mantra.analysis.cross_policy` (checks 0-4, read from the policy sources, the
compiled artifacts and the mapper) on each tau² domain's parts, all active together in a
simulation; with record folders, also check 5, routing (no event was sent to a policy that
does not declare it), and which sequence ids each part received.

    python -m benchmark.tau2.cross_policy [domain ...] [--records FOLDER ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from benchmark.mantra.analysis.cross_policy import check_group

from .guard import artifact_path, policy_path
from .steer import _domain


def shim(domain: str) -> SimpleNamespace:
    """What `check_group` reads of a MANTRA domain module, for a tau² domain."""
    module, _ = _domain(domain)
    return SimpleNamespace(PARTS=module.PARTS, RESULT_OF=module.RESULT_OF,
                           policy_path=lambda part: policy_path(domain, part),
                           artifact_path=lambda part: artifact_path(domain, part))


def routing(domain: str, folders: list[str]) -> int:
    """Check 5 on recorded simulations, and the sequence ids each part received."""
    unknown, ids = 0, defaultdict(set)
    records = [p for f in folders for p in Path(f).glob(f"{domain}-*.json")]
    for path in records:
        for e in json.loads(path.read_text()).get("monitor_log") or []:
            unknown += "E_UNKNOWN_ACTION" in str(e.get("feedback", ""))
            # an entry for one event names its sequence; one for a call refused across
            # several policies names only the first event's, so it is not attributed
            ev, sid = e.get("event"), e.get("slice")
            if isinstance(ev, dict) and sid:
                ids[ev["part"]].add(str(sid).split(":", 1)[0] + ":" if ":" in str(sid)
                                    else "<" + ev["part"] + "_id>")
    print(f"== 5. routing: events sent to a policy that does not declare them")
    print(f"   {unknown} in {len(records)} simulation(s) {'ok' if not unknown else 'CONFLICT'}")
    print("   sequence ids per part: " + "; ".join(f"{p} {sorted(v)}" for p, v in ids.items()))
    return unknown


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("domains", nargs="*", default=["airline", "retail", "telecom"])
    ap.add_argument("--records", nargs="*", default=[])
    args = ap.parse_args()
    problems = 0
    for domain in args.domains:
        M = shim(domain)
        print(f"#### {domain}: {len(M.PARTS)} polic{'y' if len(M.PARTS) == 1 else 'ies'}")
        problems += check_group(domain, M, tuple(M.PARTS))
        if args.records:
            problems += routing(domain, args.records)
    print(f"== {problems} conflict(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
