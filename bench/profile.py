"""M11 performance checkpoints: what compiling costs, what an artifact weighs, what a query costs.

    python -m bench.profile [--k-max N] [--no-reduce] [--only NAME]... [--json]

For each policy (the examples, `bench/budget.policy`, a few generated ones) it builds the full
artifact and reports, per table family:

* build seconds and artifact bytes;
* entries, and how many are already `true`/`false`;
* existential variables left in the entries (locals and fresh values) — what an online query
  still has to solve for;
* online queries over a fixed grid of stored values: how many needed the solver, how many
  it gave up on (1 s each), and the mean time per query with the memo off.

`--no-reduce` builds every table with `compute_coreach(reduce=False)`, the M8 construction.

The numbers are for comparing two builds of the same code on one machine, not absolute.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import z3
from src.artifact.build import build
from src.artifact.bundle import to_document
from src.core.sorts import BOOL, INT, REAL, STRING
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.table import SLICE_NAME, X_PREFIX, CoReachTable, free_constants
from tests.policy_generator import generate

ROOT = Path(__file__).resolve().parents[1]
INTS = (0, 1, 5, 50, 101, 150, 5000)
STRINGS = ("", "s", "acct-12", "/accounts/1/transfers")
SLICES = ("s", "u")
QUERY_TIMEOUT_MS = 1000


def policies() -> dict[str, str]:
    found = {p.stem: p.read_text() for p in sorted((ROOT / "examples").glob("*.policy"))}
    found["budget"] = (ROOT / "bench" / "budget.policy").read_text()
    for seed in (3, 11, 17):
        found[f"generated-{seed}"] = generate(seed)
    return found


def domain(sort) -> tuple:
    if sort == BOOL:
        return (False, True)
    if sort in (INT, REAL):
        return INTS
    if sort == STRING:
        return STRINGS
    return sort.members


def grid(table: CoReachTable, limit: int = 40):
    """Up to `limit` stores per mask, deterministic."""
    for mask_entry in sorted({mask for _, mask in table.entries}, key=sorted):
        registers = sorted(mask_entry)
        values = itertools.product(*(domain(table.sorts[r]) for r in registers))
        for combo in itertools.islice(values, limit):
            yield dict(zip(registers, combo, strict=True))


def existentials(expr) -> int:
    return sum(1 for name in free_constants(expr)
               if not name.startswith(X_PREFIX) and name != SLICE_NAME)


def measure(table: CoReachTable, states) -> dict:
    entries = list(table.entries.values())
    solved = sum(1 for e in entries if z3.is_true(e) or z3.is_false(e))
    calls = queries = unknown = 0
    started = time.perf_counter()
    for store in grid(table):
        for q in states:
            for slice_id in SLICES:
                queries += 1
                status, needed = table.decide(q, store, slice_id, timeout_ms=QUERY_TIMEOUT_MS)
                calls += needed
                unknown += status == "UNKNOWN"
    seconds = time.perf_counter() - started
    return {"entries": len(entries), "constant": solved,
            "existentials": sum(existentials(e) for e in entries),
            "max_existentials": max((existentials(e) for e in entries), default=0),
            "queries": queries, "solver_calls": calls, "unknown": unknown,
            "seconds": seconds,
            "ms_per_query": round(1000 * seconds / max(queries, 1), 3)}


def profile(name: str, source: str, k_max: int) -> dict:
    started = time.perf_counter()
    artifact = build(source, filename=name, k_max=k_max)
    seconds = time.perf_counter() - started
    document = to_document(artifact)
    size = len(json.dumps(document, separators=(",", ":")))
    states = sorted(artifact.dfa.states)
    row = {"policy": name, "build_s": round(seconds, 2), "bytes": size,
           "plain": measure(artifact.table, states)}
    ex = artifact.explanations
    if ex is not None:
        totals: dict[str, float] = {}
        for key in ex.tables:
            for field, value in measure(ex.tables[key], states).items():
                if field == "max_existentials":
                    totals[field] = max(totals.get(field, 0), value)
                elif field != "ms_per_query":
                    totals[field] = totals.get(field, 0) + value
        totals["ms_per_query"] = round(1000 * totals["seconds"] / max(totals["queries"], 1), 3)
        row["actions"] = totals
    return row


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--k-max", type=int, default=5)
    args.add_argument("--only", action="append", default=[])
    args.add_argument("--json", action="store_true")
    args.add_argument("--no-reduce", action="store_true")
    ns = args.parse_args()
    if ns.no_reduce:
        compute_coreach.__kwdefaults__["reduce"] = False
    rows = []
    for name, source in policies().items():
        if ns.only and name not in ns.only:
            continue
        row = profile(name, source, ns.k_max)
        rows.append(row)
        if not ns.json:
            p, a = row["plain"], row.get("actions", {})
            print(f"{name:24} build {row['build_s']:6.2f}s  {row['bytes'] / 1024:8.1f} KB  "
                  f"plain: {p['constant']}/{p['entries']} const, {p['existentials']} ex, "
                  f"{p['solver_calls']}/{p['queries']} solver, {p['ms_per_query']} ms/q  "
                  f"actions: {a.get('existentials', 0)} ex, "
                  f"{a.get('solver_calls', 0)}/{a.get('queries', 0)} solver, "
                  f"{a.get('unknown', 0)} unknown, {a.get('ms_per_query', 0)} ms/q", flush=True)
    if ns.json:
        print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
