"""Golden hashes for policies without list persistent variables (M14.0).

M14 adds lists through a separate channel: a policy that declares no list must compile,
tabulate and serialise exactly as before. These hashes were recorded before M14 changed any
code; `test_list_free_unchanged.py` recomputes them.

    python -m tests.golden_list_free --record      # only when a change is *meant* to alter them

Each case is hashed in its own process (`--one NAME`), so a hash does not depend on what
was compiled before it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("golden") / "list_free.json"

#: (name, path, explain): explanation tables only where they take seconds, not minutes.
SHIPPED = [
    *((p.stem, p, True) for p in sorted((ROOT / "examples").glob("*.policy"))),
    *((f"agentC/{p.stem}", p, False) for p in sorted((ROOT / "examples/agentC").glob("*.policy"))),
    *((f"mantra/{p.stem}", p, False)
      for p in sorted((ROOT / "examples/mantra/samples").glob("*.policy"))),
]
GENERATED = range(30)


def _artifact_hash(source: str, explain: bool) -> str:
    from src.artifact.build import assemble
    from src.artifact.bundle import to_document
    from src.automata.compile import compile_policy
    from src.parser.parse import parse
    from src.parser.typecheck import check

    checked = check(parse(source))
    artifact = assemble(source, checked, compile_policy(checked).dfa, explain=explain,
                        k_max=2)
    text = json.dumps(to_document(artifact), separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _task_block_hash(source: str) -> str:
    from src.ingest.schema import task_block
    from src.parser.parse import parse
    from src.parser.typecheck import check

    return hashlib.sha256(task_block(check(parse(source)), source=source).encode()).hexdigest()


def cases() -> list[tuple[str, str, bool, bool]]:
    """(name, source, explain, with a task block)."""
    from tests.policy_generator import generate
    out = [(name, path.read_text(), explain, True) for name, path, explain in SHIPPED]
    out += [(f"generated/{seed}", generate(seed), False, False) for seed in GENERATED]
    return out


def hashes(name: str, source: str, explain: bool, block: bool) -> dict[str, str]:
    out = {"artifact": _artifact_hash(source, explain)}
    if block:
        out["task_block"] = _task_block_hash(source)
    return out


def one(name: str) -> dict[str, str]:
    """The hashes of one case, computed in this process."""
    for case, source, explain, block in cases():
        if case == name:
            return hashes(case, source, explain, block)
    raise KeyError(name)


def fresh(name: str) -> dict[str, str]:
    """The hashes of one case, computed in a new process: Z3 can print an equivalent table
    formula differently after other work in the same process, so each case starts clean."""
    out = subprocess.run([sys.executable, "-m", "tests.golden_list_free", "--one", name],
                         capture_output=True, text=True, cwd=ROOT, check=True).stdout
    return json.loads(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--one", metavar="NAME", help="hash one case in this process")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    if args.one:
        json.dump(one(args.one), sys.stdout)
        return
    names = [name for name, *_ in cases()]
    with ThreadPoolExecutor(args.jobs) as pool:
        table = dict(zip(names, pool.map(fresh, names), strict=True))
    if args.record:
        FIXTURE.parent.mkdir(exist_ok=True)
        FIXTURE.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
        print(f"recorded {len(table)} policies in {FIXTURE}")
    else:
        json.dump(table, sys.stdout, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
