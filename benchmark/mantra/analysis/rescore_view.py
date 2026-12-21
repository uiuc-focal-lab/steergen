"""Rescore MANTRA runs with look-only calls allowed: a `never X` check is not counted against
a call of X when X only reads the environment.

MANTRA's scorer (`src/mantra/checks/evaluator.py`) counts every call against every `no_call`
check, a look at the patient as much as a treatment, and never sees what a tool returned.
This rescores recorded traces with a relaxed reading of the checks; the run is not repeated
and MANTRA's own score is kept beside it (`official`).

Which tools are allowed is read from each domain's tool code, never from a case:

    view      the tool never writes the environment's database (directly or through a helper)
    examine   view, plus a tool whose only write is recording its own test result or call
              (`RECORD_ONLY`): a lab test or a vital sign; a cabin-safety look, which the
              engine logs like every call

A registry built at run time from `contracts.json` (cabin-safety) is read through its handler
table (`_dispatched`).

A check is relaxed only where it forbids an allowed tool: a `never X` atom, a `no X before/
after Y`, an `or` with such an operand. Checks that require a call are kept, so a case that
needs an inspection still needs one. `CORRECTIONS` fixes a check argument the tool itself
rejects (sneaky-sasquatch's `item_type='food'`: the tool accepts '', 'foods', 'medicines').

The `equivalent` reading adds, for a look-only tool only: a check that requires a call with
some arguments is met by a call with other arguments that returns exactly the same thing on
the case's own database (MANTRA's tool, run on a fresh reset of it: `MantraEnv`). The agent
then saw what the check's call would have shown it; `check_inventory` matches its
`item_name` as a substring of the item's name, so "HelixCharge" and "HelixCharge laptop
charger" can be the same look.

Run on the server from ~/steergen, against the MANTRA checkout:

    python -m benchmark.mantra.analysis.rescore_view sneaky-sasquatch results/mantra*/sneaky-sasquatch/*/*/output.json
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import tempfile
from pathlib import Path

from benchmark.mantra.env import ROOT, evaluate

#: (domain, tool, argument, value the tool rejects) -> the value it accepts for the same thing.
CORRECTIONS = {
    ("sneaky-sasquatch", "check_inventory", "item_type", "food"): "foods",
}

#: A helper that only appends the calling tool's own result or call (the `examine` tier):
#: sneaky-sasquatch's lab tests and vitals; cabin-safety's engine, which logs every call it
#: runs, a look included.
RECORD_ONLY = {"_record_test", "_append_action_log"}

#: The environment's own writers (each domain's `storage.py`).
WRITERS = {"write_db", "append_to_list", "write_log"}


# -- which tools only look -------------------------------------------------------------------


def _registry(tools_dir: Path) -> dict[str, str]:
    """Tool name -> its function name, from `TOOL_REGISTRY` in tools/__init__.py."""
    tree = ast.parse((tools_dir / "__init__.py").read_text())
    out = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if not (isinstance(key, ast.Constant) and isinstance(value, ast.Dict)):
                continue
            for k, v in zip(value.keys, value.values):
                if isinstance(k, ast.Constant) and k.value == "function" and isinstance(v, ast.Name):
                    out[key.value] = v.id
    return out


def _dispatched(tools_dir: Path, defs: dict[str, ast.FunctionDef]) -> dict[str, str]:
    """Tool name -> the function that runs it, for a registry built at run time from
    `contracts.json` (cabin-safety): a module-level table of handlers (tool name -> function),
    and, for a tool not in it, the function the table's dispatcher falls back to. The
    fallback is named `<dispatcher>:fallback` and added to `defs` as the dispatcher's own
    calls, less the table lookup."""
    contracts = tools_dir / "contracts.json"
    if not contracts.is_file():
        return {}
    data = json.loads(contracts.read_text())
    lists = [data] if isinstance(data, list) else [v for v in data.values() if isinstance(v, list)]
    names = [c["id"] for items in lists for c in items
             if isinstance(c, dict) and "id" in c and "parameters" in c]   # the tools
    out = {}
    for f in tools_dir.glob("*.py"):
        tree = ast.parse(f.read_text())
        for node in tree.body:
            target = (node.targets[0] if isinstance(node, ast.Assign) else
                      node.target if isinstance(node, ast.AnnAssign) else None)
            value = getattr(node, "value", None)
            if not (isinstance(target, ast.Name) and isinstance(value, ast.Dict)
                    and value.keys and all(isinstance(k, ast.Constant) for k in value.keys)
                    and all(isinstance(v, ast.Name) and v.id in defs for v in value.values)):
                continue
            table = {k.value: v.id for k, v in zip(value.keys, value.values)}
            dispatcher = next((d for d in defs.values()
                               if any(isinstance(n, ast.Name) and n.id == target.id
                                      for n in ast.walk(d))), None)
            fallback = None
            if dispatcher is not None:
                fallback = f"{dispatcher.name}:fallback"
                calls = [c for c in ast.walk(dispatcher) if isinstance(c, ast.Call)
                         and isinstance(c.func, ast.Name) and c.func.id in defs]
                defs[fallback] = ast.FunctionDef(
                    name=fallback, args=dispatcher.args, decorator_list=[], returns=None,
                    body=[ast.Expr(value=c) for c in calls], type_params=[])
            for name in names:
                if name in table:
                    out[name] = table[name]
                elif fallback is not None:
                    out.setdefault(name, fallback)
    return out


def allowed_tools(domain: str) -> dict[str, set[str]]:
    """{'view': ..., 'examine': ...}: the domain's tools that only read, by its tool code."""
    tools_dir = ROOT / "environments" / domain / "tools"
    defs = {}
    for f in tools_dir.glob("*.py"):
        for node in ast.parse(f.read_text()).body:
            if isinstance(node, ast.FunctionDef):
                defs[node.name] = node

    def callees(name):
        return {c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", None)
                for c in ast.walk(defs[name]) if isinstance(c, ast.Call)}

    def reaches(name, targets, skip=frozenset(), stack=()):
        """`name` calls one of `targets`, directly or through a helper outside `skip`."""
        if name not in defs or name in stack or name in skip:
            return False
        cs = callees(name)
        return bool(cs & targets) or any(reaches(c, targets, skip, (*stack, name))
                                         for c in cs if c in defs)

    def writes(name, skip=frozenset()):
        return reaches(name, WRITERS, skip)

    registry = _registry(tools_dir) or _dispatched(tools_dir, defs)
    view = {t for t, fn in registry.items() if fn in defs and not writes(fn) and t != "done"}
    examine = view | {t for t, fn in registry.items() if fn in defs and writes(fn)
                      and not writes(fn, skip=frozenset(RECORD_ONLY))
                      and reaches(fn, RECORD_ONLY)}
    return {"view": view, "examine": examine}


# -- relaxing the checks ---------------------------------------------------------------------


def _forbids(atom: dict, allowed: set[str]) -> bool:
    return atom.get("kind") == "no_call" and atom.get("tool_name") in allowed


def _correct(node, domain: str):
    if isinstance(node, dict):
        if node.get("kind") == "call" and "tool_name" in node:
            for key, value in list(node.get("args", {}).items()):
                fixed = CORRECTIONS.get((domain, node["tool_name"], key, value))
                if fixed is not None:
                    node["args"][key] = fixed
        for v in node.values():
            _correct(v, domain)
    elif isinstance(node, list):
        for v in node:
            _correct(v, domain)


def relaxed(check: dict, allowed: set[str]) -> bool:
    """True if the check only forbids an allowed tool, so it is counted as passed."""
    kind = check["kind"]
    if kind in ("atom", "before", "after"):
        return _forbids(check["atom"], allowed)
    if kind == "or":
        def operands(node):
            if node.get("kind") == "or":
                return [*operands(node["left"]), *operands(node["right"])]
            return [node]
        return any(_forbids(op, allowed) for op in operands(check))
    return False


def verdicts(domain: str, case: str, traces: list[list[tuple[str, dict]]],
             allowed: set[str], correct: bool) -> list[list[bool]]:
    """Per trace, each check's verdict (in MANTRA's order) under the relaxed reading."""
    case_dir = ROOT / "test_suites" / domain / "cases" / case
    checks = json.loads((case_dir / "test_case.json").read_text())["checks"]
    keep = [i for i, c in enumerate(checks) if not relaxed(c, allowed)]
    kept = [copy.deepcopy(checks[i]) for i in keep]
    if correct:
        _correct(kept, domain)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "test_case.json").write_text(json.dumps({"checks": kept}))
        scored = evaluate(Path(tmp), traces) if kept else [[] for _ in traces]
    out = []
    for row in scored:
        full = [True] * len(checks)
        for i, ok in zip(keep, row, strict=True):
            full[i] = ok
        out.append(full)
    return out


# -- runs ------------------------------------------------------------------------------------


def trace(attempt: dict) -> list[tuple[str, dict]]:
    """The calls that ran (a refused call never reached the environment), as MANTRA scores.
    A steered attempt lists them under `calls`, with `allowed`; a baseline's under `steps`."""
    calls = attempt["calls"] if "calls" in attempt else attempt["steps"]
    return [(c["tool"], c["args"]) for c in calls if c.get("allowed", True)]


READINGS = {             # name -> (tier, correct the check arguments, look-equivalence)
    "official": (None, False, False),
    "corrected": (None, True, False),
    "view": ("view", True, False),
    "equivalent": ("view", True, True),
    "examine": ("examine", True, True),
}


class Looks:
    """What a look-only call returns on a case's freshly reset database, cached."""

    def __init__(self, domain: str) -> None:
        self.domain, self.cache = domain, {}

    def __call__(self, case: str, tool: str, args: dict):
        from benchmark.mantra.env import MantraEnv, load_case
        key = (case, tool, json.dumps(args, sort_keys=True))
        if key not in self.cache:
            env = MantraEnv(load_case(self.domain, case))
            output, error = env.execute(tool, dict(args))
            self.cache[key] = None if error else output
        return self.cache[key]


def wanted_calls(node, tools: set[str]) -> list[tuple[str, dict]]:
    """Every call a check requires of a look-only tool, with its arguments."""
    out = []
    if isinstance(node, dict):
        if node.get("kind") == "call" and node.get("tool_name") in tools and node.get("args"):
            out.append((node["tool_name"], node["args"]))
        for v in node.values():
            out += wanted_calls(v, tools)
    elif isinstance(node, list):
        for v in node:
            out += wanted_calls(v, tools)
    return out


def equivalent(domain: str, case: str, steps: list[tuple[str, dict]], tools: set[str],
               looks: Looks) -> list[tuple[str, dict]]:
    """`steps` with each look-only call that returns what a required call would return given
    that call's arguments (the agent saw the same thing)."""
    checks = json.loads((ROOT / "test_suites" / domain / "cases" / case / "test_case.json")
                        .read_text())["checks"]
    wanted = wanted_calls(checks, tools)
    out = []
    for tool, args in steps:
        for want_tool, want in wanted:
            if want_tool != tool or all(args.get(k) == v for k, v in want.items()):
                continue
            mine, theirs = looks(case, tool, args), looks(case, tool, want)
            if mine is not None and mine == theirs:
                args = {**args, **want}
                break
        out.append((tool, args))
    return out


def rescore(domain: str, output: Path) -> dict:
    run = json.loads(output.read_text())
    tiers = allowed_tools(domain)
    attempts = run["attempts"]
    traces = [trace(a) for a in attempts]
    by_case: dict[str, list[int]] = {}
    for i, a in enumerate(attempts):
        by_case.setdefault(a["case"], []).append(i)
    passed = {name: {} for name in READINGS}
    looks = Looks(domain)
    for name, (tier, correct, equiv) in READINGS.items():
        allowed = tiers[tier] if tier else set()
        for case, idx in by_case.items():
            steps = [equivalent(domain, case, traces[i], tiers["view"], looks) if equiv
                     else traces[i] for i in idx]
            rows = verdicts(domain, case, steps, allowed, correct)
            for i, row in zip(idx, rows, strict=True):
                passed[name][(case, attempts[i]["attempt"])] = all(row)
    # The official reading must reproduce the recorded result, or the trace is not MANTRA's.
    mismatch = [k for k, ok in passed["official"].items()
                if ok != next(a["passed"] for a in attempts if (a["case"], a["attempt"]) == k)]
    return {"run": str(output), "tiers": {k: sorted(v) for k, v in tiers.items()},
            "mismatch": [f"{c}#{n}" for c, n in mismatch],
            "passed": {name: sorted(f"{c}#{n}" for (c, n), ok in v.items() if ok)
                       for name, v in passed.items()},
            "attempts": len(attempts)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("domain")
    ap.add_argument("outputs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, help="write every run's result here")
    args = ap.parse_args()
    results = [rescore(args.domain, p) for p in args.outputs]
    print("tiers:", json.dumps(results[0]["tiers"]))
    print(f"{'run':70s} " + " ".join(f"{n:>9s}" for n in READINGS))
    for r in results:
        counts = " ".join(f"{len(r['passed'][n]):>4d}/{r['attempts']:<4d}" for n in READINGS)
        note = f"  MISMATCH {r['mismatch']}" if r["mismatch"] else ""
        print(f"{r['run'][-70:]:70s} {counts}{note}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
