"""F1: what tabulating only the reachable masks saves, and a check that it changes nothing.

    python -m bench.reachable_masks [POLICY ...] [--cap SECONDS] [--no-full]

With no POLICY, it runs every policy the paper's steergen setups use
(`paper-setups/**/steergen/policies/steergen/*.policy`). For each policy, in a child process
killed after `--cap` seconds, it builds the plain CoReach table twice:

* `full`: over every mask (`reachable_only=False`), the table before F1;
* `reach`: over the masks reachable from the empty store (`StepRelation.reachable`).

and prints one line: register count (slots included), mask counts, both build times, and
whether every entry of `reach` is equivalent to the `full` entry for the same (q, B)
(`equal`, checked with Z3 both ways). `--no-full` skips the full build, for policies where
it does not finish.
"""

from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = "paper-setups/**/steergen/policies/steergen/*.policy"


def _equivalent(a, b) -> bool:
    import z3
    solver = z3.Solver()
    solver.set("timeout", 20_000)
    solver.add(z3.Not(a == b))
    return solver.check() == z3.unsat


def _build(relation):
    # The list channel's entry point only checks the relation's type, then runs this.
    from src.offlineProcessor.coreach import compute_coreach
    started = time.perf_counter()
    table = compute_coreach(relation)
    return table, time.perf_counter() - started


def _one(path: str, full: bool, out) -> None:
    from src.automata.compile import compile_policy
    from src.offlineProcessor.channel import relation_for
    from src.parser.parse import parse
    from src.parser.typecheck import check

    checked = check(parse(Path(path).read_text(), path))
    dfa = compile_policy(checked).dfa
    reach_rel = relation_for(checked, dfa)
    row = {"registers": len(reach_rel.registers), "states": len(dfa.states),
           "all": len(reach_rel.all_masks), "reach": len(reach_rel.masks)}
    out.put(dict(row))
    reach, row["t_reach"] = _build(reach_rel)
    out.put(dict(row))
    if full:
        table, row["t_full"] = _build(relation_for(checked, dfa, reachable_only=False))
        out.put(dict(row))
        row["equal"] = all(_equivalent(e, table.entries[key])
                           for key, e in reach.entries.items())
    out.put(dict(row))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="*")
    parser.add_argument("--cap", type=float, default=600)
    parser.add_argument("--no-full", action="store_true")
    args = parser.parse_args()
    paths = args.policies or sorted(set(glob.glob(str(ROOT / PAPER), recursive=True)))

    header = f"{'policy':40} {'regs':>4} {'|Q|':>4} {'all':>6} {'reach':>6} " \
             f"{'t_full':>8} {'t_reach':>8}  equal"
    print(header, flush=True)
    ctx = mp.get_context("spawn")
    for path in paths:
        queue = ctx.Queue()
        child = ctx.Process(target=_one, args=(path, not args.no_full, queue))
        child.start()
        child.join(args.cap)
        timed_out = child.is_alive()
        if timed_out:
            child.kill()
            child.join()
        row = {}
        while not queue.empty():
            row = queue.get()
        name = "/".join(Path(path).parts[-6:-4] + (Path(path).stem,))

        def cell(key, fmt, row=row):
            return format(row[key], fmt) if key in row else "-"

        equal = row.get("equal", "timeout" if timed_out else
                        ("error" if child.exitcode else "-"))
        print(f"{name:40} {cell('registers', '4d')} {cell('states', '4d')} "
              f"{cell('all', '6d')} {cell('reach', '6d')} {cell('t_full', '8.2f')} "
              f"{cell('t_reach', '8.2f')}  {equal}", flush=True)


if __name__ == "__main__":
    main()
