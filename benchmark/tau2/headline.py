"""The headline table of a results folder: per arm, tasks solved, mean reward, policy violations,
agent API calls and cost.

    python -m benchmark.tau2.headline results/tau2-steered/headline20

Two counts of **policy violations**, each the same way for every arm:

- **judge** (the headline): the independent judge (`judges.py`), written from the domain policy's
  sentences and reading tau²'s database, never SteerGen's policies: the successful calls that
  broke a rule the tools do not enforce, and the share of simulations with none;
- **SteerGen's monitors**: the calls that ran and that the SteerGen monitors would refuse, found by
  replaying each executed trajectory through a fresh record-only guard
  (`validate.replay_messages`). An enforcing SteerGen arm has none by construction (a refused call
  never runs), so this count is not a comparison of enforcement; it says how often the other
  arms did what SteerGen's policies forbid. Every arm's trajectory is replayed the same way, the
  baseline's included, each call checked after the results of the calls before it.

Reads only the saved records; nothing here reaches an agent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .steer import ALL_ARMS, arms_of, load


def violations(record: dict) -> int:
    from .validate import replay_messages

    events = replay_messages(record["domain"], record["simulation"]["messages"])
    return sum(1 for e in events if e["tool"] != "End" and "event" in e)


def judged(record: dict) -> int | None:
    """The independent judge's violations in one simulation; None without a judge or when its
    replay diverged."""
    j = record.get("judge")
    if j is None and (record.get("simulation") or {}).get("messages"):
        # a record from before every domain had a judge: judge its stored trajectory
        from .env import _task
        from .judges import scan
        j = record["judge"] = scan(record["domain"], _task(record["domain"], record["task"],
                                                           "base"),
                                   record["simulation"]["messages"])
    return None if j is None or j["diverged"] else len(j["violations"])


def _share(flags: list[bool]) -> str:
    return f"{sum(flags)}/{len(flags)}" if flags else "–"


def table(folder: Path, rows: list[dict] | None = None) -> str:
    rows = [r for r in (load(folder) if rows is None else rows) if not r.get("error")]
    arms = arms_of(rows)
    n = {a: len([r for r in rows if r["arm"] == a]) for a in arms}
    cell = {a: [r for r in rows if r["arm"] == a] for a in arms}
    lines = ["| | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    lines.append("| Tasks solved | " + " | ".join(
        f"{sum(r['reward'] == 1.0 for r in cell[a])}/{n[a]}" for a in arms) + " |")
    lines.append("| Reward | " + " | ".join(
        f"{sum(r['reward'] for r in cell[a]) / n[a]:.2f}" for a in arms) + " |")
    lines.append("| Policy violations (judge) | " + " | ".join(
        str(sum(judged(r) or 0 for r in cell[a])) for a in arms) + " |")
    lines.append("| Violation-free simulations (judge) | " + " | ".join(
        _share([judged(r) == 0 for r in cell[a] if judged(r) is not None]) for a in arms)
        + " |")
    lines.append("| Calls SteerGen's monitors refuse (replayed) | " + " | ".join(
        str(sum(violations(r) for r in cell[a])) for a in arms) + " |")
    lines.append("| API calls | " + " | ".join(
        str(sum(r["usage"]["agent"]["api_calls"] for r in cell[a])) for a in arms) + " |")
    lines.append("| Cost | " + " | ".join(
        f"${sum(r['usage']['total']['cost_usd'] for r in cell[a]):.2f}" for a in arms) + " |")
    assert set(arms) <= set(ALL_ARMS)
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    from loguru import logger
    logger.remove()
    print(table(args.folder))
    print(json.dumps({"records": len(load(args.folder))}))


if __name__ == "__main__":
    main()
