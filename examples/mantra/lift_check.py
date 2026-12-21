"""Check the lifted MANTRA policies (`lift.py`) against MANTRA and against themselves.

For every case with at least one register:
1. traces come from `check.py` (random calls around the case's atoms, a shortest passing
   trace and its mutations), with MANTRA's evaluator as the oracle;
2. each trace is replayed through the lifted policy's exact monitor, one sequence per trace;
3. a trace is *grounded* when every call on a lifted (tool, key) carries that key with the
   constant the register abstracts. On grounded traces the lifted verdict must equal
   MANTRA's;
4. renaming every register's constant consistently (in the lifted arguments only) must
   not change the lifted verdict, so on renamed grounded traces it still equals MANTRA's
   verdict on the original;
5. on the other traces the two may differ, and are counted: the lifted policy is stricter
   there, because one sequence may not mix two values of a register.

    python -m examples.mantra.lift_check                  # every case with a register
    python -m examples.mantra.lift_check --policies out/mantra/lifted
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.automata.compile import compile_policy
from src.core.events import RawEvent
from src.onlineProcessor.monitor import build
from src.parser.parse import parse
from src.parser.typecheck import check as typecheck

from . import check as C
from .lift import LiftedCase
from .translate import Case, cases

Call = tuple[str, dict[str, Any]]


def grounded(case: LiftedCase, trace: list[Call]) -> bool:
    for tool, args in trace:
        for key, name in case.ports.get(tool, {}).items():
            value = next(r.value for r in case.registers if r.name == name)
            if args.get(key) != value or not isinstance(args.get(key), str):
                return False
    return True


def renamed(case: LiftedCase, trace: list[Call], suffix: str) -> list[Call]:
    out = []
    for tool, args in trace:
        ports = case.ports.get(tool, {})
        out.append((tool, {k: (v + suffix if k in ports else v) for k, v in args.items()}))
    return out


def replay(monitor, case: LiftedCase, sid: str, trace: list[Call]) -> tuple[bool, str | None]:
    """(accepted to the end, the first rejection's diagnostic code)."""
    for tool, args in trace:
        result = monitor.check_event(RawEvent(sid, tool, case.payload_for(tool, args),
                                              case.locals_for(tool, args)))
        if not result.accepted:
            return False, _code(result)
    result = monitor.check_event(RawEvent(sid, "End", {}, {}))
    return result.accepted, None if result.accepted else _code(result)


def _code(result) -> str:
    diagnostics = getattr(result, "diagnostics", ()) or ()
    return diagnostics[0].code if diagnostics else str(getattr(result, "decision", "?"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/MANTRA"))
    ap.add_argument("--domain")
    ap.add_argument("--traces", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", type=Path, help="write each lifted policy under DIR")
    args = ap.parse_args()
    root = args.data.resolve()

    lifted: dict[str, tuple[LiftedCase, Any, C.Compiled]] = {}
    requests: dict[str, list[list[Call]]] = {}
    seconds = 0.0
    for d in cases(root, args.domain):
        case = LiftedCase.load(d)
        if not case.registers:
            continue
        start = time.time()
        text = case.policy()
        policy = typecheck(parse(text, f"{case.domain}/{case.case_id}"))
        whole = compile_policy(policy)
        seconds += time.time() - start
        ground = C.compile_case(Case.load(d))
        rng = random.Random(f"{args.seed}/lift/{d.parent.parent.name}/{d.name}")
        requests[str(d)] = C.traces(ground, C.pool(ground.case, rng), args.traces, rng)
        lifted[str(d)] = (case, (policy, whole), ground)
        if args.policies:
            target = args.policies / case.domain / f"{case.case_id}.policy"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    verdicts = C.oracle(root, requests)

    tally: Counter = Counter()
    rejections: Counter = Counter()
    failures = []
    per_domain: dict[str, Counter] = {}
    for key, (case, (policy, whole), _) in lifted.items():
        row = per_domain.setdefault(case.domain, Counter())
        row["cases"] += 1
        row["registers"] += len(case.registers)
        row["states"] = max(row["states"], len(whole.dfa.states))
        monitor = build(policy, whole)
        for i, (trace, expected) in enumerate(zip(requests[key], verdicts[key], strict=True)):
            mantra = all(expected)
            ok, code = replay(monitor, case, f"t{i}", trace)
            row["traces"] += 1
            if grounded(case, trace):
                row["grounded"] += 1
                if ok != mantra:
                    failures.append((key, "grounded", trace, mantra, ok))
                ok2, _ = replay(monitor, case, f"r{i}", renamed(case, trace, "~2"))
                row["renamed"] += 1
                if ok2 != ok:
                    failures.append((key, "renamed", trace, ok, ok2))
            else:
                outcome = {(True, True): "both pass", (False, False): "both fail",
                           (True, False): "stricter", (False, True): "looser"}[(mantra, ok)]
                row[outcome] += 1
                if outcome == "stricter":
                    rejections[code] += 1
        tally.update(row)

    head = ("domain", "cases", "registers", "states≤", "traces", "grounded", "renamed",
            "other: both pass", "both fail", "stricter", "looser")
    print(" | ".join(head))
    total = Counter()
    for domain, row in sorted(per_domain.items()):
        total.update({k: v for k, v in row.items() if k != "states"})
        total["states"] = max(total["states"], row["states"])
        print(" | ".join(str(x) for x in (domain, row["cases"], row["registers"],
                                          row["states"], row["traces"], row["grounded"],
                                          row["renamed"], row["both pass"],
                                          row["both fail"], row["stricter"],
                                          row["looser"])))
    print(" | ".join(str(x) for x in ("all", total["cases"], total["registers"],
                                      total["states"], total["traces"], total["grounded"],
                                      total["renamed"], total["both pass"],
                                      total["both fail"], total["stricter"],
                                      total["looser"])))
    print(f"compile {seconds:.1f}s; stricter rejections by code: {dict(rejections)}")
    print(f"mismatches on grounded or renamed traces: {len(failures)}")
    for failure in failures[:5]:
        print("  ", failure)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
