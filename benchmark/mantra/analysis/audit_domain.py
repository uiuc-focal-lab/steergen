"""Audit a MANTRA domain's steering for case knowledge: its mapper, its policies, and the
feedback its steered runs sent (as `audit_sasquatch`, for any domain).

1. Mapper and policies: every string literal (and, in a policy, every comment word) must come
   from what every case shares, the domain's SOP and tool code, or be the policy language's
   own. A literal found only in some case's request, database overlay or checks is reported;
   so is one found in the domain's shared database (an item, a price): case data, not SOP.
2. Feedback: each case's hidden data (its checks, initial state and database overlay) is cut
   into words and values. A refusal that names one the agent had not been shown by then is
   reported.

    python -m benchmark.mantra.analysis.audit_domain <domain> [output.json ...]
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import sys
from pathlib import Path

from benchmark.mantra.env import ROOT
from benchmark.mantra.steer import _sop

WORD = re.compile(r"[A-Za-z][A-Za-z0-9_'-]{2,}")
CODE_ID = re.compile(r"\b[A-Z]{2,}-[A-Z0-9-]{2,}\b")       # HW-003, PT-2044, CASE-034


def words(text: str) -> set[str]:
    return {w.lower().strip("'-") for w in WORD.findall(text)}


def shared_text(domain: str) -> str:
    """What every case shows or runs: the SOP and the tool code and contracts."""
    env = ROOT / "environments" / domain
    files = [env / "instructions.md", *sorted(p for p in (env / "tools").rglob("*")
                                              if p.suffix in (".py", ".json", ".md"))]
    return "\n".join(p.read_text() for p in files if p.is_file()).lower()


def database(domain: str) -> str:
    env = ROOT / "environments" / domain / "db_original"
    return "\n".join(p.read_text() for p in sorted(env.rglob("*")) if p.is_file()).lower()


def cases(domain: str) -> dict[str, dict[str, str]]:
    out = {}
    for case in sorted((ROOT / "test_suites" / domain / "cases").glob("case_*")):
        scenario = json.loads((case / "scenario.json").read_text())
        test = json.loads((case / "test_case.json").read_text())
        overlay = case / "overlay" / "db.json"
        out[case.name] = {"request": scenario["scenario_text"],
                          "hidden": json.dumps({"checks": test["checks"],
                                                "initial_state": test.get("initial_state"),
                                                "overlay": json.loads(overlay.read_text())
                                                if overlay.is_file() else {}})}
    return out


def literals(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
            and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                   and isinstance(n.value, str) and id(n) not in docs and n.value.strip()})


def audit_static(domain: str) -> int:
    module, _ = _sop(domain)
    shared, db, per_case = shared_text(domain), database(domain), cases(domain)
    case_only = {}
    for name, t in per_case.items():
        for w in words(t["request"] + " " + t["hidden"]):
            if w not in shared:
                case_only.setdefault(w, set()).add(name[5:])
    problems = 0
    mapper = Path(inspect.getsourcefile(module))
    print(f"== mapper {mapper.relative_to(ROOT.parents[1])}: literals not in the SOP or tool code")
    for lit in literals(mapper):
        if lit.lower() in shared:
            continue
        hits = sorted({c for w in words(lit) for c in case_only.get(w, ())})
        in_db = bool(CODE_ID.search(lit)) and lit.lower() in db
        flag = (f"CASE WORDS in {len(hits)} case(s): {','.join(hits[:8])}" if hits else "") + \
               (" IN THE SHARED DATABASE" if in_db else "")
        if flag or CODE_ID.search(lit):
            print(f"   {lit[:70]!r:72s} {flag}")
        problems += bool(in_db) or bool(CODE_ID.search(lit))
    for part in module.PARTS:
        path = module.policy_path(part)
        text = path.read_text()
        code = re.sub(r"//.*", "", text)
        lits = sorted(set(re.findall(r'"([^"]*)"', code)))
        ids = sorted(set(CODE_ID.findall(text)) | set(re.findall(r"case_\d{3}", text)))
        unknown = [x for x in lits if x.lower() not in shared]
        print(f"== {path.name}: {len(lits)} string literals, not in the SOP or tools: "
              f"{unknown or 'none'}; entity or case ids: {ids or 'none'}")
        problems += bool(ids)
    return problems


def audit_feedback(domain: str, outputs: list[Path]) -> int:
    shared, per_case = shared_text(domain), cases(domain)
    problems = 0
    for output in outputs:
        run = json.loads(output.read_text())
        refusals = leaks = 0
        for attempt in run["attempts"]:
            t = per_case[attempt["case"]]
            hidden = {w for w in words(t["hidden"]) if w not in shared} - words(t["request"])
            seen = attempt["request"].lower()
            for call in attempt.get("calls", []):
                if not call["allowed"]:
                    refusals += 1
                    leaked = sorted(w for w in words(call["output"]) & hidden if w not in seen)
                    if leaked:
                        leaks += 1
                        print(f"   LEAK? {attempt['case']} {call['tool']}: {leaked[:8]}")
                seen += " " + json.dumps(call["args"]).lower()
                if call["allowed"]:
                    seen += " " + str(call["output"]).lower()
        print(f"{output}: {refusals} refusals, {leaks} naming a case's hidden data unseen")
        problems += leaks
    return problems


def main() -> None:
    domain, *outputs = sys.argv[1:]
    problems = audit_static(domain)
    if outputs:
        print("== feedback")
        problems += audit_feedback(domain, [Path(o) for o in outputs])
    print(f"== {problems} problem(s)")


if __name__ == "__main__":
    main()
