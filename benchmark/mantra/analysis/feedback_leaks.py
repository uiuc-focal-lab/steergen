"""Check that the guard's feedback tells the agent nothing it has not already been shown.

For every refused call in a steered run, each value the feedback names (a quoted string, a
patient or case id) must already be in what the agent saw before that refusal: the domain's
system prompt and tool descriptions (the same for every case), the user's request, its own
earlier calls, and the outputs of the calls that ran. A value found nowhere there is
reported, with the case's checks marked: a value that is in the checks but was never shown
would be the case's answer leaking into the feedback.

    python -m benchmark.mantra.analysis.feedback_leaks sneaky-sasquatch results/mantra-steered*/sneaky-sasquatch/qwen3.5-9b/*/output.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from benchmark.mantra.env import ROOT

VALUE = re.compile(r"'([^'\n,()=\[\]]{1,80})'|\b((?:PT|CASE)-[A-Z0-9-]+)\b")
#: The guard's name for a sequence: a prefix and the key it was read from (`pt:<patient>`).
SEQUENCE = re.compile(r"^[a-z]+:")


def static_text(domain: str) -> str:
    """What every case of the domain shows: the SOP and the tool descriptions."""
    env = ROOT / "environments" / domain
    return "\n".join(p.read_text() for p in (env / "instructions.md", env / "tools" / "__init__.py"))


def check_values(domain: str, case: str) -> set[str]:
    checks = json.loads((ROOT / "test_suites" / domain / "cases" / case / "test_case.json")
                        .read_text())["checks"]
    out: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "args":
                    out.update(str(x).lower() for x in v.values())
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(checks)
    return out


def unseen(domain: str, output: Path) -> list[dict]:
    run = json.loads(output.read_text())
    base = static_text(domain).lower()
    found = []
    for attempt in run["attempts"]:
        seen = [base, attempt["request"].lower()]
        answers = check_values(domain, attempt["case"])
        for call in attempt["calls"]:
            if not call["allowed"]:
                for m in VALUE.finditer(call["output"]):
                    value = SEQUENCE.sub("", (m.group(1) or m.group(2)).strip())
                    low = value.lower()
                    if low and not any(low in s for s in seen):
                        found.append({"case": attempt["case"], "tool": call["tool"],
                                      "value": value, "in_checks": low in answers})
            seen.append(json.dumps(call["args"]).lower())
            if call["allowed"]:
                seen.append(str(call["output"]).lower())
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("domain")
    ap.add_argument("outputs", nargs="+", type=Path)
    args = ap.parse_args()
    for output in args.outputs:
        found = unseen(args.domain, output)
        leaks = [f for f in found if f["in_checks"]]
        print(f"{output}: {len(found)} unseen values in feedback, {len(leaks)} of them in the "
              f"case's checks")
        for (value, in_checks), n in Counter((f["value"], f["in_checks"]) for f in found).most_common():
            cases = sorted({f["case"][5:] for f in found if f["value"] == value})
            print(f"   {'CHECK ' if in_checks else '      '}{value!r:40s} x{n}  cases {','.join(cases)}")


if __name__ == "__main__":
    main()
