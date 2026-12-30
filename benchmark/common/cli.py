"""What every benchmark's `run.py` shares: common flags, the output file, the summary."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from .agent import Episode, save_episodes
from .llm import DEFAULT_MODEL, Model, make_model

OUT = Path(__file__).resolve().parents[2] / "out" / "benchmark"


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="the agent's model: a Bedrock id, or openai/<id> (e.g. openai/gpt-5-mini)")
    ap.add_argument("--guard", default="none", help="none, steergen, ... (per benchmark)")
    ap.add_argument("--limit", type=int, default=3, help="run at most this many tasks")
    ap.add_argument("--ids", nargs="*", help="run exactly these task ids")
    ap.add_argument("--out", type=Path, help="JSONL file to append episodes to")
    return ap


def output_path(benchmark: str, args: argparse.Namespace) -> Path:
    if args.out:
        return args.out
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return OUT / benchmark / f"{stamp}-{args.guard}.jsonl"


def run_all(benchmark: str, args: argparse.Namespace, ids: Iterable[str],
            run_one: Callable[[str, Model], Episode]) -> list[Episode]:
    """Run `run_one(id, model)` for each id, saving after each episode; print a summary."""
    model = make_model(args.model)
    path = output_path(benchmark, args)
    episodes = []
    for task_id in ids:
        episode = run_one(task_id, model)
        save_episodes([episode], path)
        episodes.append(episode)
        print(line(episode), flush=True)
    passed = sum(bool(e.score.get("passed")) for e in episodes)
    refused = sum(len(e.refused) for e in episodes)
    print(f"\n{passed}/{len(episodes)} passed; {refused} calls refused by the guard; "
          f"tokens in/out {model.usage['inputTokens']}/{model.usage['outputTokens']}; "
          f"saved to {path}")
    return episodes


def line(e: Episode) -> str:
    verdict = "PASS" if e.score.get("passed") else "fail"
    extra = f" error={e.error.splitlines()[0]}" if e.error else ""
    return (f"{verdict}  {e.task_id}  calls={len(e.executed)} refused={len(e.refused)} "
            f"stop={e.stop} {e.seconds}s{extra}")
