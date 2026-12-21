"""F4, measured before building anything: how many formulas are valid, or unsatisfiable,
without being the literal `True` / `False` after quantifier elimination?

    python -m bench.collapse_census [POLICY ...] [--cap SECONDS]

With no POLICY, it runs the paper's steergen policies. For each one (in a child process,
killed after `--cap` seconds) it classifies

* every projected edge `∃locals. H/U` over the table's masks, and
* every entry of the reduced CoReach table,

as `true` / `false` (already literal), `valid` / `unsat` (semantically constant but not
literal: what F4 would collapse), `open` (depends on stored values); and, for a formula
elimination left an existential in, `kvalid` / `kunsat` (constant once closed: the
`∀x ∃l. φ` case) or `kept` (depends on stored values, or the solver gave up). `size` is
the total formula size (`len(sexpr)`) of the constant but non-literal ones, against all of
them: an upper bound on what collapsing could save.
"""

from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = "paper-setups/**/steergen/policies/steergen/*.policy"
KINDS = ("true", "false", "valid", "unsat", "open", "kvalid", "kunsat", "kept")


def _kind(expr) -> str:
    import z3
    from src.offlineProcessor.coreach import _existentials
    from src.offlineProcessor.reduce import has_quantifier

    if z3.is_true(expr):
        return "true"
    if z3.is_false(expr):
        return "false"
    prefix = ""
    if has_quantifier(expr) or _existentials(expr):
        # Elimination left an existential: close it, then ask the same two questions.
        free = _existentials(expr)
        expr = z3.Exists(free, expr) if free else expr
        prefix = "k"
    for negate, name in ((True, "valid"), (False, "unsat")):
        solver = z3.Solver()
        solver.set("timeout", 10_000)
        solver.add(z3.Not(expr) if negate else expr)
        if solver.check() == z3.unsat:
            return prefix + name
    return "kept" if prefix else "open"


def _one(path: str, out) -> None:
    from src.automata.compile import compile_policy
    from src.offlineProcessor.channel import relation_for
    from src.offlineProcessor.coreach import compute_coreach
    from src.offlineProcessor.reduce import Reduction
    from src.offlineProcessor.symbolic import Z3Steps
    from src.parser.parse import parse
    from src.parser.typecheck import check

    checked = check(parse(Path(path).read_text(), path))
    relation = relation_for(checked, compile_policy(checked).dfa)
    steps, reduction = Z3Steps(relation), Reduction()
    result = {}
    edges, size = Counter(), Counter()
    for mask in relation.masks:
        for after in (mask, *relation.upward(mask)):
            for q in sorted(relation.dfa.states):
                for target in relation.targets(q):
                    expr = steps.projected(mask, after, q, target, "c", reduction)
                    kind = _kind(expr)
                    edges[kind] += 1
                    size[kind] += len(expr.sexpr())
    result["edges"], result["edge_size"] = dict(edges), dict(size)
    out.put(dict(result))
    table = compute_coreach(relation)
    entries, size = Counter(), Counter()
    for expr in table.entries.values():
        kind = _kind(expr)
        entries[kind] += 1
        size[kind] += len(expr.sexpr())
    result["entries"], result["entry_size"] = dict(entries), dict(size)
    out.put(dict(result))


def _line(counts: dict, sizes: dict) -> str:
    cells = " ".join(f"{counts.get(k, 0):5d}" for k in KINDS)
    total = sum(sizes.values()) or 1
    constant = sum(sizes.get(k, 0) for k in ("valid", "unsat", "kvalid", "kunsat"))
    return f"{cells}  {100 * constant / total:5.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="*")
    parser.add_argument("--cap", type=float, default=600)
    args = parser.parse_args()
    paths = args.policies or sorted(set(glob.glob(str(ROOT / PAPER), recursive=True)))
    head = " ".join(f"{k:>5}" for k in KINDS)
    print(f"{'policy':40} {'':5} {head}   size", flush=True)
    ctx = mp.get_context("spawn")
    for path in paths:
        queue = ctx.Queue()
        child = ctx.Process(target=_one, args=(path, queue))
        child.start()
        child.join(args.cap)
        status = ""
        if child.is_alive():
            child.kill()
            child.join()
            status = "timeout"
        elif child.exitcode:
            status = "error"
        row = {}
        while not queue.empty():
            row = queue.get()
        name = "/".join(Path(path).parts[-6:-4] + (Path(path).stem,))
        for part, sizes in (("edges", "edge_size"), ("entries", "entry_size")):
            body = _line(row[part], row[sizes]) if part in row else status or "-"
            print(f"{name if part == 'edges' else '':40} {part[:5]:5} {body}", flush=True)


if __name__ == "__main__":
    main()
