"""Differential check for the explanation tables: same answers, faster?

    python -m bench.explain_fingerprint [POLICY ...] --save DIR       # record (old code)
    python -m bench.explain_fingerprint [POLICY ...] --against DIR    # compare (new code)
        [--k-max 5] [--jobs N] [--cap SECONDS]

With no POLICY, it runs the paper's steergen policies. Each policy runs in a fresh process
that builds the plain table, then every explanation table an artifact holds, in the order
`Explainer.prepare` builds them: for each action A (sorted), `Eventually(@A)` and
`WithinK(@A, k)` for k = 1..k_max. It records each table's build time and what a query
reads from it: for every *policy* state q and every mask B of the plain table, the entry
`table.template(q, B)`. That is the table's meaning as the monitor and the explainer use it,
and it does not depend on how product states are numbered.

`--against` compares every table with the recorded one:

* `same`: every entry a query reads prints identically;
* `equiv`: some print differently, and Z3 proves each of them equivalent to the recorded one.
  An entry may keep variables elimination could not remove — an event's locals
  (`l@S@n#tag`) or fresh values (`y@r#tag`) — which are implicitly existential; such
  entries are compared closed, `∃ old's. old  =  ∃ new's. new`, since the renaming tags of
  those variables may legitimately differ;
* `DIFFERENT`: a table or entry is missing, or an entry is not proved equivalent (exit 1).

A policy that does not finish within `--cap` seconds is reported as `timeout` with the tables
it did finish; only finished tables are compared. Policies run `--jobs` at a time, so build
times are only comparable between runs made with the same `--jobs`.

To record the old code, run this module from a copy of the old tree (`cd OLD && python -m
bench.explain_fingerprint ABSOLUTE_POLICY_PATHS --save DIR`).
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = "paper-setups/**/steergen/policies/steergen/*.policy"


def _name(path: str) -> str:
    parts = Path(path).resolve().parts
    tail = parts[parts.index("paper-setups") + 1:] if "paper-setups" in parts else parts[-1:]
    return "/".join(p for p in tail if p not in ("steergen", "policies")).removesuffix(".policy")


def _file(path: str) -> str:
    return f"{_name(path).replace('/', '__')}.json"


def _one(path: str, k_max: int, out: str) -> None:
    """Build every table of one policy, writing the record after each table (so a policy
    killed at the cap still leaves the tables it finished)."""
    from src.automata.compile import compile_policy
    from src.explain import Explainer
    from src.offlineProcessor.channel import coreach_for, with_hidden_labels_for
    from src.parser.parse import parse
    from src.parser.typecheck import check

    checked = check(parse(Path(path).read_text(), path))
    dfa = compile_policy(checked).dfa
    started = time.perf_counter()
    plain = coreach_for(checked, dfa)
    record = {"plain_seconds": round(time.perf_counter() - started, 3), "tables": {},
              "done": False}
    masks = sorted({mask for _, mask in plain.entries}, key=lambda m: (-len(m), sorted(m)))
    prepared = with_hidden_labels_for(checked)
    explainer = Explainer(prepared, dfa, plain, k_max=k_max)
    started_all = time.perf_counter()
    for action in sorted(prepared.event_table):
        for k in (None, *range(1, k_max + 1)):
            started = time.perf_counter()
            table = explainer.objective_table(action, k)
            seconds = time.perf_counter() - started
            entries = {f"{q}|{','.join(sorted(m))}": table.template(q, m).sexpr()
                       for q in sorted(dfa.states) for m in masks}
            record["tables"][table.objective] = {"seconds": round(seconds, 3),
                                                 "entries": entries}
            Path(out).write_text(json.dumps(record))
    record["explain_seconds"] = round(time.perf_counter() - started_all, 3)
    record["done"] = True
    Path(out).write_text(json.dumps(record))


def _entry_parser(path: str):
    """A function from a recorded entry (an SMT-LIB term) to a Z3 formula, with the variables
    the entry keeps existential bound by an `Exists`."""
    import re

    import z3
    from src.automata.compile import compile_policy
    from src.core import theory_ast as T
    from src.offlineProcessor.channel import relation_for, with_hidden_labels_for
    from src.offlineProcessor.symbolic import Z3Steps
    from src.parser.parse import parse
    from src.parser.typecheck import check

    checked = check(parse(Path(path).read_text(), path))
    relation = relation_for(checked, compile_policy(checked).dfa)
    steps = Z3Steps(relation)
    variables = [steps.x(r) for r in relation.registers]
    variables += [steps.ctx.var(T.Var(n, s, T.SLICE)) for n, s in relation.slice_sorts.items()]
    decls = {str(v): v.decl() for v in variables}
    sorts = {str(v.sort()): v.sort() for v in variables}
    # The sorts of the variables an entry may keep existential, by name without the tag.
    kept_sorts = {f"y@{r}": s for r, s in relation.sorts.items()}
    policy = with_hidden_labels_for(checked)
    for schema in policy.events:
        for local, sort in schema.locals:
            kept_sorts[f"l@{schema.name}@{local}"] = sort
        for lst, (sort, _) in getattr(relation, "lists", {}).items():
            kept_sorts[f"l@{schema.name}@+{lst}"] = sort
    kept_pattern = re.compile(r"\|?((?:l|y)@[^\s()|]+)\|?")

    def parse_entry(text):
        local_decls = dict(decls)
        kept = []
        for name in sorted(set(kept_pattern.findall(text))):
            base = name.split("#", 1)[0]
            if base not in kept_sorts:
                raise ValueError(f"an entry reads {name}, of no known sort")
            var = steps.ctx.var(T.Var(name, kept_sorts[base], T.LOCAL))
            local_decls[name] = var.decl()
            kept.append(var)
        for sort in {v.sort() for v in kept}:
            sorts.setdefault(str(sort), sort)
        expr = z3.parse_smt2_string(f"(assert {text})", decls=local_decls, sorts=sorts)[0]
        return z3.Exists(kept, expr) if kept else expr

    return parse_entry


def _prove_one(conn, parse_entry, old: str, new: str) -> None:
    """In a forked child: does Z3 prove `old` and `new` equivalent? Sends 'unsat' if so."""
    import z3
    try:
        solver = z3.Solver()
        solver.set("timeout", 60_000)
        solver.add(parse_entry(old) != parse_entry(new))
        conn.send(str(solver.check()))
    except BaseException as error:  # noqa: BLE001 - anything but a proof is a failure
        conn.send(f"error: {error!r}"[:300])
    finally:
        conn.close()


def _prove_all(parse_entry, items: list, jobs: int, wall: float, label: str) -> list:
    """Prove each (key, old, new) in its own forked process, `jobs` at a time; returns the
    keys not proved equivalent. A proof that errors, answers other than unsat, or runs past
    `wall` seconds (it is then killed) counts as not proved. Each process exits after its
    one proof, so Z3's memory is returned to the system every time."""
    import multiprocessing as mp
    from multiprocessing.connection import wait

    fork = mp.get_context("fork")
    pending = list(items)
    running = {}  # sentinel -> (process, conn, key, deadline)
    failed, done, total = [], 0, len(items)
    started = last = time.monotonic()
    while pending or running:
        while pending and len(running) < jobs:
            key, old, new = pending.pop(0)
            receive, send = fork.Pipe(duplex=False)
            process = fork.Process(target=_prove_one, args=(send, parse_entry, old, new),
                                   daemon=True)
            process.start()
            send.close()
            running[process.sentinel] = (process, receive, key, time.monotonic() + wall)
        now = time.monotonic()
        next_deadline = min(d for *_, d in running.values())
        wait(list(running), timeout=max(0.0, min(next_deadline - now, 5.0)))
        now = time.monotonic()
        for sentinel, (process, receive, key, deadline) in list(running.items()):
            if process.exitcode is None and now < deadline:
                continue
            answer = receive.recv() if receive.poll() else None
            if process.exitcode is None:
                process.kill()
                answer = f"killed after {wall:.0f}s"
            process.join()
            receive.close()
            del running[sentinel]
            done += 1
            if answer != "unsat":
                failed.append((key, answer or f"exit {process.exitcode}"))
        if label and (now - last >= 30 or not (pending or running)):
            last = now
            print(f"    [{label}] {done}/{total} proofs, {len(failed)} not proved, "
                  f"{now - started:.0f}s", flush=True)
    return failed


def _compare(path: str, before: dict, now: dict, jobs: int = 8, wall: float = 120,
             label: str = "") -> dict:
    """Per table: same / equiv / DIFFERENT, proving each differing entry with Z3."""
    verdicts, items = {}, []
    differing_by_table = {}
    for name, table in now["tables"].items():
        if name not in before["tables"]:
            continue
        old = before["tables"][name]["entries"]
        new = table["entries"]
        if set(old) != set(new):
            verdicts[name] = ("DIFFERENT", "entry keys differ")
            continue
        differing = [key for key in new if old[key] != new[key]]
        differing_by_table[name] = differing
        items += [((name, key), old[key], new[key]) for key in differing]
    failed = _prove_all(_entry_parser(path), items, jobs, wall, label) if items else []
    failed_by_table = {}
    for (name, key), why in failed:
        failed_by_table.setdefault(name, []).append((key, why))
    for name, differing in differing_by_table.items():
        if name in failed_by_table:
            verdicts[name] = ("DIFFERENT", f"not proved: {failed_by_table[name][:3]}")
        elif differing:
            verdicts[name] = ("equiv", f"{len(differing)} proved")
        else:
            verdicts[name] = ("same", "")
    missing = sorted(set(before["tables"]) - set(now["tables"]))
    return {"verdicts": verdicts, "missing": missing}


def _differing(before: dict, now: dict) -> int:
    return sum(1 for name, table in now["tables"].items() if name in before["tables"]
               for key, text in table["entries"].items()
               if before["tables"][name]["entries"].get(key) != text)


def _run(path: str, args) -> tuple[str, dict, bool]:
    out = Path(args.save or args.scratch, _file(path))
    command = [sys.executable, "-m", "bench.explain_fingerprint",
               "--one", str(Path(path).resolve()),
               "--k-max", str(args.k_max), "--out", str(out.resolve())]
    child = subprocess.Popen(command, cwd=ROOT, stderr=subprocess.PIPE, text=True)
    try:
        _, stderr = child.communicate(timeout=args.cap)
        timed_out = False
    except subprocess.TimeoutExpired:
        child.kill()
        _, stderr = child.communicate()
        timed_out = True
    if child.returncode and not timed_out:
        return path, {"error": stderr[-2000:]}, False
    record = json.loads(out.read_text()) if out.exists() else {"tables": {}, "done": False}
    return path, record, timed_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="*")
    parser.add_argument("--save")
    parser.add_argument("--against")
    parser.add_argument("--k-max", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cap", type=float, default=3600)
    parser.add_argument("--scratch", default="/tmp/explain_fingerprint")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    parser.add_argument("--proof-jobs", type=int, default=8,
                        help="proofs run at once, each in its own process")
    parser.add_argument("--proof-wall", type=float, default=120,
                        help="seconds before a proof process is killed (counts as not proved)")
    parser.add_argument("--recheck", action="store_true",
                        help="compare the records already in --scratch with --against, "
                             "building nothing; fewest differing entries first")
    args = parser.parse_args()
    if args.one:
        _one(args.one, args.k_max, args.out)
        return
    if args.recheck:
        _recheck(args)
        return
    Path(args.save or args.scratch).mkdir(parents=True, exist_ok=True)
    paths = args.policies or sorted(set(glob.glob(str(ROOT / PAPER), recursive=True)))
    bad: list[str] = []
    totals = [0.0, 0.0]
    with ThreadPoolExecutor(args.jobs) as pool:
        for path, record, timed_out in pool.map(lambda p: _run(p, args), paths):
            name = _name(path)
            if "error" in record:
                bad.append(name)
                print(f"{name:45} ERROR\n{record['error']}", flush=True)
                continue
            tables = record["tables"]
            seconds = sum(t["seconds"] for t in tables.values())
            status = "timeout" if timed_out else "done"
            line = f"{name:45} {status:7} {len(tables):4} tables {seconds:9.2f}s"
            if args.against:
                before = json.loads(Path(args.against, _file(path)).read_text())
                result = _compare(path, before, record, args.proof_jobs, args.proof_wall,
                                  name)
                counts: dict[str, int] = {}
                for verdict, _ in result["verdicts"].values():
                    counts[verdict] = counts.get(verdict, 0) + 1
                common = [n for n in tables if n in before["tables"]]
                old_s = sum(before["tables"][n]["seconds"] for n in common)
                new_s = sum(tables[n]["seconds"] for n in common)
                totals[0] += old_s
                totals[1] += new_s
                line += (f" | on {len(common)} common tables {old_s:9.2f}s -> {new_s:8.2f}s "
                         f"x{old_s / max(new_s, 1e-3):6.1f} | {counts}")
                for table, (verdict, detail) in result["verdicts"].items():
                    if verdict == "DIFFERENT":
                        bad.append(f"{name}:{table}")
                        line += f"\n    DIFFERENT {table}: {detail}"
                if before.get("done") and not timed_out and result["missing"]:
                    bad.append(f"{name}: missing {result['missing'][:3]}")
            print(line, flush=True)
    if args.against:
        print(f"{'total on common tables':45} {totals[0]:9.2f}s -> {totals[1]:8.2f}s "
              f"x{totals[0] / max(totals[1], 1e-3):.1f}")
    if bad:
        print(f"{len(bad)} problem(s): {bad}", file=sys.stderr)
        sys.exit(1)


def _recheck(args) -> None:
    """Compare existing records only (no building), cheapest policy first."""
    paths = args.policies or sorted(set(glob.glob(str(ROOT / PAPER), recursive=True)))
    work = []
    for path in paths:
        now_file, before_file = Path(args.scratch, _file(path)), Path(args.against, _file(path))
        if not (now_file.exists() and before_file.exists()):
            print(f"{_name(path):45} no record, skipped", flush=True)
            continue
        before, now = json.loads(before_file.read_text()), json.loads(now_file.read_text())
        work.append((_differing(before, now), path))
    work.sort()
    print("order:", [(_name(p), n) for n, p in work], flush=True)
    bad = []
    for count, path in work:
        name = _name(path)
        before = json.loads(Path(args.against, _file(path)).read_text())
        now = json.loads(Path(args.scratch, _file(path)).read_text())
        print(f"{name:45} {count} differing entries to prove", flush=True)
        result = _compare(path, before, now, args.proof_jobs, args.proof_wall, name)
        counts: dict[str, int] = {}
        for verdict, _ in result["verdicts"].values():
            counts[verdict] = counts.get(verdict, 0) + 1
        line = f"{name:45} {counts}"
        for table, (verdict, detail) in result["verdicts"].items():
            if verdict == "DIFFERENT":
                bad.append(f"{name}:{table}")
                line += f"\n    DIFFERENT {table}: {detail}"
        if before.get("done") and now.get("done") and result["missing"]:
            bad.append(f"{name}: missing {result['missing'][:3]}")
        print(line, flush=True)
    if bad:
        print(f"{len(bad)} problem(s): {bad}", file=sys.stderr)
        sys.exit(1)
    print("problems: 0")


if __name__ == "__main__":
    main()
