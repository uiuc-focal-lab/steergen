"""Which tau² tasks a given agent model most reliably drives into a SteerGen refusal.

tau² publishes its own trajectories (`data/tau2/results/final`, 4 trials per task and model).
Each is replayed through the record-only guard (`validate.replay_messages`): every call is
checked and every result observed, nothing is refused, and the monitors log what they would
have refused. A task ranks higher the more of its trials hit a refusal:

- **repairable**: the refused call is one the task's reference makes, on the same entity (a
  reservation, user, customer, line or bill), so the task cannot finish without repairing it;
- **guard**: any other refusal (a call the reference never makes there): blocking it is the
  correct outcome.

Only temporal refusals count. A call the mapper cannot place (an argument missing because the
published trajectory was recorded against an older tool signature) is not a policy refusal.

Experimenter-side only: the reference actions choose tasks here; the agent, the guard and the
mappers never read them. `steer.STRONG20` freezes the result of

    python -m benchmark.tau2.select --model gpt-4.1-mini-2025-04-14 --top 20
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

#: tau²'s published trajectories, in the tau² checkout the runs use.
PUBLISHED = ("/Users/hrishismac/Documents/FOCAL_MMT_QEA/steergen_tau2_rerun_dependencies/"
             "tau2-bench/data/tau2/results/final")
#: The published file of each (model, domain); tau² ran gpt-4.1-mini on the `base` split.
SPLIT = {"gpt-4.1-mini-2025-04-14": "base"}


def published(model: str, domain: str) -> Path:
    return (Path(PUBLISHED) / f"{model}_{domain}_{SPLIT.get(model, 'default')}"
            f"_gpt-4.1-2025-04-14_4trials.json")


def rank(model: str, domain: str) -> list[dict[str, Any]]:
    """Every base task of `domain`, with how many published trials of `model` hit a
    repairable and a guard refusal, most refusals first."""
    from .steer import ENTITY_KEYS, reference_calls, short
    from .validate import replay_messages

    ref = reference_calls(domain)
    sims = json.loads(published(model, domain).read_text())["simulations"]
    rows: dict[str, dict[str, Any]] = {
        t: {"domain": domain, "task": t, "short": short(domain, t), "trials": 0,
            "repairable": 0, "guard": 0, "rewards": [], "tools": Counter()} for t in ref}
    for s in sims:
        if s["task_id"] not in rows:
            continue
        row = rows[s["task_id"]]
        row["trials"] += 1
        row["rewards"].append((s.get("reward_info") or {}).get("reward") or 0.0)
        repairable = guard = False
        for e in replay_messages(domain, s["messages"]):
            if e["tool"] == "End" or "event" not in e:
                continue                 # an End, or a call the mapper could not place
            entity = str(e.get("slice", "")).split(":", 1)[-1]
            same = [a for a in ref[s["task_id"]] if a.name == e["tool"] and (
                not any(k in (a.arguments or {}) for k in ENTITY_KEYS)
                or entity in {str(v) for k, v in (a.arguments or {}).items()
                              if k in ENTITY_KEYS})]
            repairable |= bool(same)
            guard |= not same
            row["tools"][f"{e['tool']}{'' if same else ' (guard)'}"] += 1
        row["repairable"] += repairable
        row["guard"] += guard and not repairable
    out = [r for r in rows.values() if r["trials"]]
    for r in out:
        r["refused_trials"] = r["repairable"] + r["guard"]
        r["mean_reward"] = round(sum(r["rewards"]) / len(r["rewards"]), 2)
    return sorted(out, key=lambda r: (-r["refused_trials"], -r["repairable"], r["mean_reward"],
                                      r["domain"], r["task"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="gpt-4.1-mini-2025-04-14")
    ap.add_argument("--domains", nargs="+", default=["airline", "retail", "telecom"])
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    rows = sorted((r for d in args.domains for r in rank(args.model, d)),
                  key=lambda r: (-r["refused_trials"], -r["repairable"], r["mean_reward"],
                                 r["domain"], r["task"]))
    print("| # | domain | task | trials refused (of 4) | repairable | guard | published "
          "reward | refused calls |\n|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(rows[:args.top], 1):
        print(f"| {i} | {r['domain']} | {r['short']} | {r['refused_trials']} | {r['repairable']} "
              f"| {r['guard']} | {r['mean_reward']} | "
              f"{', '.join(f'{k} x{n}' for k, n in r['tools'].most_common(3))} |")
    print("\nTask ids:", json.dumps({d: [r["task"] for r in rows[:args.top] if r["domain"] == d]
                                     for d in args.domains}))


if __name__ == "__main__":
    main()
