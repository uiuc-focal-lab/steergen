"""Differential check for performance work on the offline processor: same tables, faster?

    python -m bench.table_fingerprint [POLICY ...] --save DIR       # record (old code)
    python -m bench.table_fingerprint [POLICY ...] --against DIR    # compare (new code)

With no POLICY, it runs the paper's steergen policies. Each policy runs in a fresh process
(earlier Z3 work in a process can change how an equivalent formula prints) and builds its
plain CoReach table, recording every entry `(state, mask) -> sexpr` and the build time.

`--against` compares each table with the recorded one, entry by entry:

* `same`: every entry prints identically (byte-identical table);
* `equiv`: some entries print differently, and Z3 proves each of them equivalent to the
  recorded one (typically the same disjuncts in another order: Z3 orders the arguments of
  `and`/`or` by node id, so any change in what a process allocates can reorder them);
* `DIFFERENT`: an entry is missing, extra, or not proved equivalent. Exit status 1.

To record the old code, run this module from a copy of the old tree (`cd OLD && python -m
bench.table_fingerprint ABSOLUTE_POLICY_PATHS --save DIR`).
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = "paper-setups/**/steergen/policies/steergen/*.policy"


def _name(path: str) -> str:
    parts = Path(path).resolve().parts
    tail = parts[parts.index("paper-setups") + 1:] if "paper-setups" in parts else parts[-1:]
    return "/".join(p for p in tail if p not in ("steergen", "policies")).removesuffix(".policy")


def _build(path: str):
    import time

    from src.automata.compile import compile_policy
    from src.offlineProcessor.channel import coreach_for, relation_for
    from src.parser.parse import parse
    from src.parser.typecheck import check

    checked = check(parse(Path(path).read_text(), path))
    dfa = compile_policy(checked).dfa
    started = time.perf_counter()
    table = coreach_for(checked, dfa)
    seconds = time.perf_counter() - started
    return relation_for(checked, dfa), table, seconds


def _key(q, mask) -> str:
    return f"{q}|{','.join(sorted(mask))}"


def _equivalent(relation, table, recorded: dict[str, str], entries: dict[str, str]):
    """(proved equivalent, not proved) over the keys whose text differs."""
    import z3
    from src.core import theory_ast as T
    from src.offlineProcessor.symbolic import Z3Steps

    steps = Z3Steps(relation, table.ctx)
    variables = [steps.x(r) for r in relation.registers]
    variables += [table.ctx.var(T.Var(n, s, T.SLICE)) for n, s in relation.slice_sorts.items()]
    decls = {str(v): v.decl() for v in variables}
    sorts = {str(v.sort()): v.sort() for v in variables}
    proved, failed = 0, []
    for key, text in entries.items():
        if recorded[key] == text:
            continue
        old = z3.parse_smt2_string(f"(assert {recorded[key]})", decls=decls, sorts=sorts)[0]
        new = z3.parse_smt2_string(f"(assert {text})", decls=decls, sorts=sorts)[0]
        solver = z3.Solver()
        solver.set("timeout", 60_000)
        solver.add(old != new)
        if solver.check() == z3.unsat:
            proved += 1
        else:
            failed.append(key)
    return proved, failed


def _one(path: str, save: str | None, against: str | None) -> dict:
    relation, table, seconds = _build(path)
    entries = {_key(q, m): e.sexpr() for (q, m), e in table.entries.items()}
    row = {"entries": len(entries), "seconds": round(seconds, 3)}
    file = f"{_name(path).replace('/', '__')}.json"
    if save:
        Path(save, file).write_text(json.dumps({"seconds": row["seconds"], "entries": entries}))
    if against:
        before = json.loads(Path(against, file).read_text())
        recorded = before["entries"]
        row["before"] = before["seconds"]
        if set(recorded) != set(entries):
            row["verdict"] = "DIFFERENT"
            row["detail"] = (f"missing {sorted(set(recorded) - set(entries))[:3]}, "
                             f"extra {sorted(set(entries) - set(recorded))[:3]}")
        elif recorded == entries:
            row["verdict"] = "same"
        else:
            proved, failed = _equivalent(relation, table, recorded, entries)
            row["verdict"] = "DIFFERENT" if failed else "equiv"
            row["detail"] = f"{proved} reordered" + (f", not proved: {failed[:3]}"
                                                     if failed else "")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="*")
    parser.add_argument("--save")
    parser.add_argument("--against")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        print(json.dumps(_one(args.one, args.save, args.against)))
        return
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)
    paths = args.policies or sorted(set(glob.glob(str(ROOT / PAPER), recursive=True)))
    bad = []
    total_before = total_now = 0.0
    for path in paths:
        command = [sys.executable, "-m", "bench.table_fingerprint", "--one",
                   str(Path(path).resolve())]
        for flag in ("save", "against"):
            if getattr(args, flag):
                command += [f"--{flag}", str(Path(getattr(args, flag)).resolve())]
        done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
        if done.returncode:
            bad.append(_name(path))
            print(f"{_name(path):45} ERROR\n{done.stderr[-2000:]}", flush=True)
            continue
        row = json.loads(done.stdout.strip().splitlines()[-1])
        line = f"{_name(path):45} {row['entries']:6d} {row['seconds']:8.2f}s"
        if "verdict" in row:
            total_before += row["before"]
            total_now += row["seconds"]
            bad += [_name(path)] if row["verdict"] == "DIFFERENT" else []
            line += (f"  {row['verdict']:9} {row['before']:8.2f}s -> {row['seconds']:8.2f}s"
                     f"  x{row['before'] / max(row['seconds'], 1e-3):.1f}"
                     f"  {row.get('detail', '')}")
        print(line, flush=True)
    if args.against:
        print(f"{'total':45} {'':6} {'':9}  {total_before:8.2f}s -> {total_now:8.2f}s"
              f"  x{total_before / max(total_now, 1e-3):.1f}")
    if bad:
        print(f"{len(bad)} table(s) differ or failed: {bad}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
