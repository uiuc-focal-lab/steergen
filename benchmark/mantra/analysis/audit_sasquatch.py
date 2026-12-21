"""Audit sneaky-sasquatch's steering for case knowledge: the mapper, the policies, and the
feedback every steered run sent.

1. Mapper and policies: every string literal (and, in a policy, every comment word) must come
   from what every case shares, MANTRA's SOP and tool code, or be the policy language's own.
   A literal found only in some case's request, database overlay or checks is reported.
2. Feedback: each case's hidden data (its checks, initial state and database overlay) is cut
   into words and values. A refusal that names one the agent had not been shown by then
   (system prompt, tools, request, its own calls, the outputs of the calls that ran) is
   reported.

    python -m benchmark.mantra.analysis.audit_sasquatch results/mantra-steered*/sneaky-sasquatch/*/*/output.json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

from benchmark.mantra.env import ROOT

DOMAIN = "sneaky-sasquatch"
HERE = Path(__file__).resolve().parents[3]
MAPPER = HERE / "examples" / "mantra" / "sop" / "sasquatch.py"
POLICIES = sorted((HERE / "examples" / "mantra" / "sop").glob("sasquatch_*.policy"))
WORD = re.compile(r"[A-Za-z][A-Za-z0-9_'-]{2,}")


def shared_text() -> str:
    """What every case shows or runs: the SOP and the whole tool code."""
    env = ROOT / "environments" / DOMAIN
    files = [env / "instructions.md", *sorted((env / "tools").glob("*.py"))]
    return "\n".join(p.read_text() for p in files).lower()


def cases() -> list[Path]:
    return sorted((ROOT / "test_suites" / DOMAIN / "cases").glob("case_*"))


def case_text(case: Path) -> dict[str, str]:
    """A case's own data: the request, and what the agent is never shown directly."""
    scenario = json.loads((case / "scenario.json").read_text())
    test = json.loads((case / "test_case.json").read_text())
    overlay = case / "overlay" / "db.json"
    return {"request": scenario["scenario_text"],
            "hidden": json.dumps({"checks": test["checks"],
                                  "initial_state": test.get("initial_state"),
                                  "overlay": json.loads(overlay.read_text())
                                  if overlay.is_file() else {}})}


def words(text: str) -> set[str]:
    return {w.lower().strip("'-") for w in WORD.findall(text)}


# -- 1. literals -----------------------------------------------------------------------------


def mapper_literals() -> list[str]:
    tree = ast.parse(MAPPER.read_text())
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
                  and n.body and isinstance(n.body[0], ast.Expr)
                  and isinstance(n.body[0].value, ast.Constant)}
    return sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                   and isinstance(n.value, str) and id(n) not in docstrings and n.value.strip()})


def policy_parts(path: Path) -> tuple[list[str], str]:
    """A policy's string literals, and its comments."""
    text = path.read_text()
    comments = "\n".join(m.group(1) for m in re.finditer(r"//(.*)", text))
    code = re.sub(r"//.*", "", text)
    return sorted(set(re.findall(r'"([^"]*)"', code))), comments


def audit_literals(shared: str, per_case: dict[str, dict[str, str]]) -> int:
    problems = 0
    case_only = {}                          # a word some case has and the shared text lacks
    for name, t in per_case.items():
        for w in words(t["request"] + " " + t["hidden"]):
            if w not in shared:
                case_only.setdefault(w, set()).add(name[5:])
    print("== mapper string literals not in the SOP or tool code")
    for lit in mapper_literals():
        if lit.lower() in shared:
            continue
        hits = sorted({c for w in words(lit) for c in case_only.get(w, ())})
        print(f"   {lit!r:60s} {'CASE WORDS in ' + ','.join(hits) if hits else ''}")
        problems += bool(hits)
    for path in POLICIES:
        literals, comments = policy_parts(path)
        print(f"== {path.name}: string literals not in the SOP or tool code")
        for lit in literals:
            if lit.lower() not in shared:
                print(f"   {lit!r}")
        flagged = sorted(w for w in words(comments) if w in case_only)
        print(f"   comment words found only in cases (not the SOP/tools): "
              f"{', '.join(f'{w} ({len(case_only[w])} cases)' for w in flagged) or 'none'}")
        ids = re.findall(r"\b(?:PT|CASE)-[A-Z0-9-]+|case_\d{3}", path.read_text())
        print(f"   patient or case ids: {', '.join(ids) or 'none'}")
        problems += bool(ids)
    return problems


# -- 2. feedback -----------------------------------------------------------------------------


def audit_feedback(shared: str, per_case: dict[str, dict[str, str]], outputs: list[Path]) -> int:
    problems = 0
    for output in outputs:
        run = json.loads(output.read_text())
        refusals = leaks = 0
        for attempt in run["attempts"]:
            t = per_case[attempt["case"]]
            hidden = {w for w in words(t["hidden"]) if w not in shared} \
                - words(t["request"])
            seen = attempt["request"].lower()
            for call in attempt.get("calls", []):
                if not call["allowed"]:
                    refusals += 1
                    told = words(call["output"])
                    leaked = sorted(w for w in told & hidden if w not in seen)
                    if leaked:
                        leaks += 1
                        print(f"   LEAK {attempt['case']} {call['tool']}: {leaked}")
                seen += " " + json.dumps(call["args"]).lower()
                if call["allowed"]:
                    seen += " " + str(call["output"]).lower()
        print(f"{output}: {refusals} refusals, {leaks} naming a case's hidden data unseen")
        problems += leaks
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outputs", nargs="*", type=Path)
    args = ap.parse_args()
    shared = shared_text()
    per_case = {c.name: case_text(c) for c in cases()}
    problems = audit_literals(shared, per_case)
    print("== feedback")
    problems += audit_feedback(shared, per_case, args.outputs)
    print(f"== {problems} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
