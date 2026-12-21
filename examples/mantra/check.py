"""Translate every MANTRA case and check the translation against MANTRA's own evaluator.

Run from the repository root, inside the steergen environment, with a MANTRA checkout
(https://huggingface.co/datasets/mantra-anon/MANTRA, CC BY 4.0) at `data/MANTRA`:

    python -m examples.mantra.check [--domain D] [--case C] [--traces N]
                                    [--monitor-traces M] [--samples DIR]

For each case:
1. translate it (`translate.py`), compile the whole policy and each check on its own;
2. build a pool of calls around the case's atoms: exact arguments, each key dropped, each
   value replaced by another constant, a fresh value or a differently typed equal value
   (`1.0` for `1`, `1` for `True`), an extra key, and tools no check mentions;
3. score random traces over the pool plus a shortest accepted trace and its mutations,
   both with MANTRA's evaluator (`mantra_oracle.py`, in a child process) and with the
   automata, check by check and as a whole;
4. replay a subset through the exact monitor, one sequence id per trace, ending each with
   a local End: the monitor accepts every call and the End exactly when MANTRA passes the
   whole trace.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.automata.compile import compile_policy
from src.core.dfa import END
from src.core.events import RawEvent
from src.onlineProcessor.concrete_step import StepContext, concrete_step
from src.onlineProcessor.monitor import build
from src.onlineProcessor.slice_state import SliceState
from src.parser.parse import parse
from src.parser.typecheck import check as typecheck

from .translate import Case, cases

HERE = Path(__file__).parent
Call = tuple[str, dict[str, Any]]


@dataclass
class Compiled:
    case: Case
    policy: Any
    whole: Any                     # CompileResult of the whole policy
    parts: list[Any]               # one DFA per check
    seconds: float
    ctx: StepContext = field(init=False)

    def __post_init__(self) -> None:
        self.ctx = StepContext(self.policy, self.whole.dfa)

    def event(self, sid: str, call: Call) -> RawEvent:
        tool, args = call
        return RawEvent(sid, tool, {}, self.case.locals_for(tool, args))

    def letters(self, trace: list[Call]) -> list[frozenset[str]]:
        state = SliceState(self.whole.dfa.initial, slice_id="t")
        out = []
        for call in trace:
            result = concrete_step(state, self.event("t", call), self.ctx)
            assert result.accepted, result
            out.append(result.labels)
            state = result.state
        return out


def accepts(dfa, letters: list[frozenset[str]]) -> bool:
    q = dfa.initial
    for letter in [*letters, frozenset({END})]:
        q = dfa.step(q, letter)
    return q in dfa.accepting


def compile_case(case: Case) -> Compiled:
    start = time.time()
    text = case.policy()
    policy = typecheck(parse(text, f"{case.domain}/{case.case_id}"))
    whole = compile_policy(policy)
    parts = []
    for check in case.checks:
        head, _, _ = text.partition("  formula\n")
        single = typecheck(parse(head + "  formula\n    " + case.formula(check) + "\n}\n"))
        parts.append(compile_policy(single).dfa)
    return Compiled(case, policy, whole, parts, time.time() - start)


# -- traces -------------------------------------------------------------------------------


def pool(case: Case, rng: random.Random) -> list[Call]:
    calls: list[Call] = []
    constants: dict[tuple[str, str], set] = defaultdict(set)
    for atom in case.atoms:
        for key, value in atom.args:
            constants[(atom.tool, key)].add(json.dumps(value))
    for atom in case.atoms:
        args = dict(atom.args)
        calls.append((atom.tool, args))
        calls.append((atom.tool, {**args, "extra_note": "x"}))
        for key, value in atom.args:
            calls.append((atom.tool, {k: v for k, v in args.items() if k != key}))
            for other in constants[(atom.tool, key)] - {json.dumps(value)}:
                calls.append((atom.tool, {**args, key: json.loads(other)}))
            for twist in _twists(value):
                calls.append((atom.tool, {**args, key: twist}))
    mentioned = {atom.tool for atom in case.atoms}
    others = [t for t in case.tools if t not in mentioned]
    for tool in rng.sample(others, min(3, len(others))):
        calls.append((tool, {}))
    return calls


def _twists(value: Any) -> list[Any]:
    """Values that are, or look like but are not, equal to `value` under Python `==`."""
    if isinstance(value, bool):
        return [not value, int(value), float(value), str(value).lower()]
    if isinstance(value, int):
        return [value + 1, float(value), str(value), value + 0.5]
    return [value + " ", value.upper() if value.upper() != value else value.lower(), 7]


def witness(comp: Compiled, calls: list[Call]) -> list[Call] | None:
    """A shortest trace over `calls` the whole policy accepts (breadth first)."""
    dfa = comp.whole.dfa
    by_letter: dict[frozenset[str], Call] = {}
    for call in calls:
        by_letter.setdefault(comp.letters([call])[0], call)
    frontier, seen = [(dfa.initial, [])], {dfa.initial}
    while frontier:
        nxt = []
        for q, path in frontier:
            if dfa.step(q, frozenset({END})) in dfa.accepting:
                return path
            for letter, call in by_letter.items():
                r = dfa.step(q, letter)
                if r not in seen:
                    seen.add(r)
                    nxt.append((r, [*path, call]))
        frontier = nxt
    return None


def traces(comp: Compiled, calls: list[Call], n: int, rng: random.Random) -> list[list[Call]]:
    out: list[list[Call]] = [[]]
    for _ in range(n):
        out.append([rng.choice(calls) for _ in range(rng.randint(1, 7))])
    good = witness(comp, calls)
    if good is not None:
        out.append(good)
        for _ in range(max(10, n // 10)):
            t = list(good)
            move = rng.randrange(5)
            if move == 0 and t:
                del t[rng.randrange(len(t))]
            elif move == 1:
                t.insert(rng.randint(0, len(t)), rng.choice(calls))
            elif move == 2 and len(t) > 1:
                i = rng.randrange(len(t) - 1)
                t[i], t[i + 1] = t[i + 1], t[i]
            elif move == 3 and t:
                i = rng.randrange(len(t))
                t.insert(i, t[i])
            elif t:
                t[rng.randrange(len(t))] = rng.choice(calls)
            out.append(t)
    return out


def oracle(root: Path, requests: dict[str, list[list[Call]]]) -> dict[str, list[list[bool]]]:
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in.json", Path(tmp) / "out.json"
        source.write_text(json.dumps(requests))
        subprocess.run([sys.executable, str(HERE / "mantra_oracle.py"), str(source),
                        str(target)], cwd=root, check=True)
        return json.loads(target.read_text())


# -- the monitor --------------------------------------------------------------------------


def replay(monitor, comp: Compiled, sid: str, trace: list[Call]) -> tuple[bool, int | None]:
    """(accepted to the end, index of the first rejected call or None; len(trace) = End)."""
    for i, call in enumerate(trace):
        if not monitor.check_event(comp.event(sid, call)).accepted:
            return False, i
    if not monitor.check_event(RawEvent(sid, "End", {}, {})).accepted:
        return False, len(trace)
    return True, None


# -- main ---------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/MANTRA"))
    ap.add_argument("--domain")
    ap.add_argument("--case")
    ap.add_argument("--traces", type=int, default=300)
    ap.add_argument("--monitor-traces", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=Path, help="write each case's policy under DIR")
    ap.add_argument("--json", type=Path, help="write per-case results to this file")
    ap.add_argument("--synthetic", type=int, metavar="N",
                    help="also score N random cases over a made-up registry")
    args = ap.parse_args()
    root = args.data.resolve()

    dirs = [d for d in cases(root, args.domain) if args.case in (None, d.name)]
    if args.synthetic:
        scratch = tempfile.TemporaryDirectory()
        dirs += synthetic(Path(scratch.name), args.synthetic, random.Random(args.seed))
    compiled: dict[str, Compiled] = {}
    requests: dict[str, list[list[Call]]] = {}
    rows: dict[str, dict] = {}
    for d in dirs:
        rng = random.Random(f"{args.seed}/{d.parent.parent.name}/{d.name}")
        comp = compile_case(Case.load(d))
        compiled[str(d)] = comp
        calls = pool(comp.case, rng)
        requests[str(d)] = traces(comp, calls, args.traces, rng)
        if args.samples:
            target = args.samples / comp.case.domain / f"{comp.case.case_id}.policy"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(comp.case.policy())
    verdicts = oracle(root, requests)

    for key, comp in compiled.items():
        case = comp.case
        rng = random.Random(f"{args.seed}/monitor/{key}")
        row = rows[key] = {
            "domain": case.domain, "case": case.case_id, "checks": len(case.checks),
            "labels": len(case.atoms), "states": len(comp.whole.dfa.states),
            "seconds": round(comp.seconds, 3), "traces": 0, "passing": 0,
            "check_mismatch": 0, "whole_mismatch": 0, "monitor_mismatch": 0,
            "monitor_traces": 0, "early": 0, "at_end": 0,
            "liveness": any(_positive(c) for c in case.checks),
            "satisfiable": witness(comp, pool(case, random.Random(0))) is not None,
        }
        monitor = build(comp.policy, comp.whole)
        chosen = set(rng.sample(range(len(requests[key])),
                                min(args.monitor_traces, len(requests[key]))))
        chosen.add(len(requests[key]) - 1)
        for i, (trace, expected) in enumerate(zip(requests[key], verdicts[key], strict=True)):
            letters = comp.letters(trace)
            mine = [accepts(dfa, letters) for dfa in comp.parts]
            row["traces"] += 1
            row["passing"] += all(expected)
            row["check_mismatch"] += mine != expected
            row["whole_mismatch"] += accepts(comp.whole.dfa, letters) != all(expected)
            if mine != expected and "first" not in row:
                row["first"] = {"trace": trace, "mantra": expected, "steergen": mine}
            if i in chosen:
                ok, where = replay(monitor, comp, f"trace-{i}", trace)
                row["monitor_traces"] += 1
                row["monitor_mismatch"] += ok != all(expected)
                if where is not None:
                    row["early" if where < len(trace) else "at_end"] += 1

    report(rows.values())
    if args.json:
        args.json.write_text(json.dumps(list(rows.values()), indent=1, default=str))


def synthetic(root: Path, n: int, rng: random.Random) -> list[Path]:
    """Random cases over three tools that share argument names, so that one call can match
    the anchor and the atom of the same check: the data never exercises that for `after`,
    `before`, `follows` or `precedes` with CALL, but the translation must still be right."""
    suite = root / "synthetic"
    (suite / "tools").mkdir(parents=True)
    params = {"x": {"type": "string"}, "n": {"type": "integer"}, "flag": {"type": "boolean"}}
    values = {"x": ["p", "q"], "n": [1, 2], "flag": [True, False]}
    (suite / "tools" / "registry.json").write_text(json.dumps(
        [{"name": t, "params": params} for t in ("a", "b", "c")]))
    def atom(kind: str) -> dict:
        keys = rng.sample(sorted(values), rng.randint(0, 2))
        return {"kind": kind, "tool_name": rng.choice("ab"),
                "args": {k: rng.choice(values[k]) for k in keys}}
    def operand(depth: int) -> dict:
        if depth < 2 and rng.random() < 0.3:
            return {"kind": "or", "left": operand(depth + 1), "right": operand(depth + 1)}
        return atom(rng.choice(["call", "no_call"]))
    out = []
    for i in range(n):
        checks = []
        for _ in range(rng.randint(1, 3)):
            kind = rng.choice(["atom", "or", "after", "before", "follows", "precedes"])
            if kind == "atom":
                checks.append({"kind": kind, "atom": atom(rng.choice(["call", "no_call"]))})
            elif kind == "or":
                checks.append({"kind": "or", "left": operand(1), "right": operand(1)})
            else:
                positive = kind in ("follows", "precedes") or rng.random() < 0.5
                anchor = atom("call")
                target = dict(anchor) if rng.random() < 0.4 else atom("call")
                target = {**target, "kind": "call" if positive else "no_call"}
                checks.append({"kind": kind, "anchor": anchor, "atom": target})
        case_dir = suite / "cases" / f"case_{i:03d}"
        case_dir.mkdir(parents=True)
        (case_dir / "test_case.json").write_text(json.dumps(
            {"id": case_dir.name, "checks": checks}))
        out.append(case_dir)
    return out


def _positive(check: dict) -> bool:
    """Does the check oblige some call to happen (not only forbid)?"""
    if check["kind"] in ("follows", "precedes"):
        return True
    def calls(node: dict) -> bool:
        if node["kind"] == "or":
            return calls(node["left"]) or calls(node["right"])
        return node["kind"] == "call"
    if check["kind"] == "atom":
        return calls(check["atom"])
    return check["kind"] == "or" and calls(check)


def report(rows) -> None:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["domain"]].append(r)
    head = ("domain", "cases", "checks", "labels≤", "states≤", "compile s", "traces",
            "passing", "check≠", "whole≠", "monitor", "monitor≠", "early", "at End",
            "liveness", "unsat")
    print(" | ".join(head))
    total = Counter()
    for domain in sorted(by):
        rs = by[domain]
        vals = {
            "cases": len(rs), "checks": sum(r["checks"] for r in rs),
            "labels≤": max(r["labels"] for r in rs), "states≤": max(r["states"] for r in rs),
            "compile s": round(sum(r["seconds"] for r in rs), 1),
            "traces": sum(r["traces"] for r in rs), "passing": sum(r["passing"] for r in rs),
            "check≠": sum(r["check_mismatch"] for r in rs),
            "whole≠": sum(r["whole_mismatch"] for r in rs),
            "monitor": sum(r["monitor_traces"] for r in rs),
            "monitor≠": sum(r["monitor_mismatch"] for r in rs),
            "early": sum(r["early"] for r in rs), "at End": sum(r["at_end"] for r in rs),
            "liveness": sum(r["liveness"] for r in rs),
            "unsat": sum(not r["satisfiable"] for r in rs),
        }
        for k, v in vals.items():
            total[k] = max(total[k], v) if k in ("labels≤", "states≤") else total[k] + v
        print(" | ".join([domain, *(str(vals[k]) for k in head[1:])]))
    print(" | ".join(["all", *(str(round(total[k], 1)) for k in head[1:])]))
    for r in rows:
        if "first" in r:
            print(f"MISMATCH {r['domain']}/{r['case']}: {json.dumps(r['first'])[:600]}")


if __name__ == "__main__":
    main()
