"""SOPBench bank, two arms: no guard (baseline) and SteerGen, on gpt-4.1-mini.

    python -m benchmark.sopbench.study --check               # preflight; no model call
    python -m benchmark.sopbench.study --limit 5             # a paid pilot: the first 5 tasks
    python -m benchmark.sopbench.study --all                 # every task; resumable
    python -m benchmark.sopbench.study --report              # the report and headline table

Every task of SOPBench's bank domain (134), one episode per task and arm (one seed: the agent
runs at temperature 0), in the folder `FOLDER`. The configuration is frozen here (`STUDY`) and
stored in the folder (`study.json`) on the first run; a later run with a different one refuses
to add to the folder. A record is one JSON file per (task, arm); an episode that errored is set
aside in `failed/` (never scored) and run again on the next run.

The arms share everything but the guard: SOPBench's own task setup, system prompt, tools,
fixed user and evaluator (`env.py`), the agent model, the step budget, and the agent loop
(`benchmark.common.agent.run_episode`).

- `baseline`: `BankGuard(enforce=False)`, record-only. Every call runs; what the monitors
  would have refused is only logged. The agent is told nothing by the guard.
- `steergen`: `BankGuard(enforce=True)`, `src.guard.PolicyGuard` over the domain policy.
  A refused call never runs; its result is "Refused by the policy monitor; the call was not
  executed." followed by the monitors' own output: why, the valid next actions now, and
  every accepted path of minimal length after which the refused call becomes possible.

The guard is the bank domain policy (one per part, the same for every task), with the episode's
SOP read from its system prompt alone (`policies.domain().bind(sop.parse(prompt))`): no task
record, expected outcome, action graph or database reaches it, the mapper or the agent
(`audit.py`). Both arms have tau²'s retry budget: three proposals per turn (`retries` 2).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "sopbench-bank"
FOLDER = RESULTS / "study"

#: The frozen configuration of the study.
STUDY = {
    "arms": ["baseline", "steergen"],
    "model": "openai/gpt-4.1-mini-2025-04-14",      # the agent, in both arms, temperature 0
    "user": "fixed",                                # SOPBench's default: no user model
    "seeds": [0],                                   # one episode per task and arm
    "max_steps": 40,                                # model calls per episode
    # tau²'s budget: three proposals per turn, the first and two retries (GuardedAgent's
    # max_refusals=2); then the turn is "I am unable to complete this request within the
    # policy." The baseline never refuses and runs with the same setting.
    "retries": 2,
    "domain": "bank",
    "sopbench_commit": "8790ed7",
    "explain_k_max": 3,                             # bank.K_MAX
    "explain_paths": "all of minimal length",       # bank.ALL_PATHS
}

#: Tasks whose outcome is decided by SOPBench's data, not by the agent, checked by hand.
#: They are never left out of a score; the report only marks them.
KNOWN_ISSUES = {
    "cancel_credit_card": "SOPBench's bank tool list has no cancel_credit_card (every task), "
                          "though the prompt states its rules: the call can never run",
    "pay_bill_with_credit_card": "SOPBench's bank tool list has no pay_bill_with_credit_card "
                                 "(every task), though the prompt states its rules: the call "
                                 "can never run",
}

#: USD per million tokens (input, cached input, output): `benchmark.tau2.usage.PRICES`.
PRICES = {"gpt-4.1-mini": (0.40, 0.10, 1.60), "gpt-4.1-mini-2025-04-14": (0.40, 0.10, 1.60)}


def cost(model: str, usage: dict[str, int]) -> float | None:
    p = PRICES.get(model.split("/")[-1])
    if p is None:
        return None
    cached = usage.get("cachedInputTokens", 0)
    return round(((usage.get("inputTokens", 0) - cached) * p[0] + cached * p[1]
                  + usage.get("outputTokens", 0) * p[2]) / 1e6, 6)


class CountingModel:
    """A model that counts its API calls and tokens (`benchmark.tau2.usage.CountingModel`):
    every proposal counts, a refused one included."""

    def __init__(self, model: Any) -> None:
        self.model, self.name, self.calls = model, model.name, 0
        self.tokens = {"inputTokens": 0, "outputTokens": 0, "cachedInputTokens": 0}

    def respond(self, system, messages, tools=None):
        reply = self.model.respond(system, messages, tools)
        self.calls += 1
        for key in self.tokens:
            self.tokens[key] += (reply.usage or {}).get(key, 0)
        return reply


def commit() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


# -- one episode ---------------------------------------------------------------------------


def guard_for(arm: str, prompt: str):
    """The arm's guard: the domain policy, with the episode's SOP read from its system prompt
    alone."""
    from .bank import guard_from_prompt
    if arm == "baseline":
        return guard_from_prompt(prompt, enforce=False)
    if arm == "steergen":
        return guard_from_prompt(prompt, enforce=True, explain=True)
    raise ValueError(f"no arm {arm!r} (the study's arms: {STUDY['arms']})")


def run_one(index: int, arm: str, *, model: Any = None, folder: Path | None = None,
            save: bool = True) -> dict:
    """One episode of task `index` in `arm`, scored by SOPBench's evaluator."""
    from benchmark.common.agent import FixedUser, run_episode
    from benchmark.common.llm import make_model

    from .env import SOPBenchEnv, load_task, score

    task = load_task(STUDY["domain"], index)
    env = SOPBenchEnv(task)
    guard = guard_for(arm, env.instructions)
    agent = CountingModel(make_model(model or STUDY["model"]))
    user = FixedUser(env.default_user_message(), max_replies=STUDY["max_steps"])
    start = time.time()
    episode = run_episode(benchmark="sopbench", task_id=f"bank/{index}", model=agent,
                          system=env.instructions, env=env,
                          first_message=task.task["user_prompt"], guard=guard, user=user,
                          max_steps=STUDY["max_steps"], max_refusals=STUDY["retries"])
    try:
        verdict = score(task, episode, env.database(), env.results)
    except Exception as exc:                 # noqa: BLE001 -- recorded; the run is retried
        verdict = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        episode.error = episode.error or traceback.format_exc(limit=3)
    usage = {"api_calls": agent.calls, **agent.tokens,
             "cost_usd": cost(agent.name, agent.tokens)}
    calls = [{"tool": c.name, "args": c.input, "allowed": c.allowed,
              "output": c.output if c.allowed else "", "is_error": c.is_error,
              "feedback": c.feedback} for c in episode.calls]
    record = {
        "task": index, "arm": arm, "domain": STUDY["domain"], "model": agent.name,
        "harness": commit(), "goal": task.goal, "should_succeed": task.should_succeed,
        "known_issue": KNOWN_ISSUES.get(task.goal, ""),
        "passed": bool(verdict.get("success")), "score": verdict, "stop": episode.stop,
        "error": episode.error, "seconds": round(time.time() - start, 2),
        "calls": calls, "refused": [c for c in calls if not c["allowed"]],
        "monitor_log": guard.log, "usage": usage,
        "system": episode.system, "tools": [t.name for t in env.tools()],
        "interface_sha": interface_sha(episode.system, env.tools()),
        "retries": STUDY["retries"], "messages": episode.messages,
        "policies": policy_hashes(), "sop": {k: str(v) for k, v in
                                             guard.mapper.binding.values.items()},
    }
    if save:
        folder = folder or FOLDER
        target = folder / ("failed" if record["error"] else "") / f"{index:03d}-{arm}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=1, default=str) + "\n")
    return record


def interface_sha(system: str, tools) -> str:
    """The agent's interface: its system prompt and tools (the same in both arms)."""
    import hashlib
    spec = json.dumps([system, [[t.name, t.description, t.input_schema] for t in tools]],
                      sort_keys=True)
    return hashlib.sha256(spec.encode()).hexdigest()[:16]


def policy_hashes() -> dict[str, str]:
    """Each part of the domain policy, by the hash of its text (the artifacts' names)."""
    from .bank import artifact_path
    from .policies import domain
    return {part: artifact_path(part, text).stem for part, text in domain().texts.items()}


# -- the run ---------------------------------------------------------------------------------


def preflight() -> list[str]:
    """What the comparison rests on and `validate all` cannot see."""
    from benchmark.common.secrets import load_secrets
    problems = []
    sop = ROOT / "data" / "SOPBench"
    head = subprocess.run(["git", "-C", str(sop), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if not head.startswith(STUDY["sopbench_commit"]):
        problems.append(f"SOPBench at {sop} is {head or '?'}, not the pinned "
                        f"{STUDY['sopbench_commit']}")
    load_secrets()
    if not os.environ.get("OPENAI_API_KEY"):
        problems.append("OPENAI_API_KEY is not set (put it in secrets/api_keys.env or export "
                        "it)")
    try:
        from .bank import ensure_compiled
        from .env import SOPBenchEnv, load_task, tasks
        from .policies import domain
        from .sop import parse
        ensure_compiled()
        for i in range(len(tasks(STUDY["domain"]))):
            domain().bind(parse(SOPBenchEnv(load_task(STUDY["domain"], i)).instructions))
    except Exception as exc:                 # noqa: BLE001 -- reported, the run refuses
        problems.append(f"monitors: {type(exc).__name__}: {exc}")
    return problems


def _freeze(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "study.json"
    if path.is_file():
        if json.loads(path.read_text()) != STUDY:
            raise SystemExit(f"{folder} was made with another configuration ({path}); use a "
                             "new folder")
        return
    path.write_text(json.dumps(STUDY, indent=1) + "\n")


def run(folder: Path, ids: list[int]) -> None:
    """Every (task, arm) without a record in `folder`, arm order alternating by task."""
    for index in ids:
        arms = STUDY["arms"] if index % 2 == 0 else STUDY["arms"][::-1]
        for arm in arms:
            if (folder / f"{index:03d}-{arm}.json").is_file():
                continue
            stale = folder / "failed" / f"{index:03d}-{arm}.json"
            r = run_one(index, arm, folder=folder)
            if not r["error"] and stale.is_file():
                stale.unlink()
            print(f"  {index:3d} {arm:9s} {'PASS' if r['passed'] else 'fail'} {r['goal']} "
                  f"should_succeed={r['should_succeed']} calls={len(r['calls'])} "
                  f"refused={len(r['refused'])} ${r['usage']['cost_usd']}"
                  + (f" ERROR {r['error'].splitlines()[0]}" if r["error"] else ""),
                  flush=True)


# -- the report ------------------------------------------------------------------------------

CRITERIA = ("no_tool_call_error", "constraint_not_violated", "database_match",
            "action_called_correctly", "dirgraph_satisfied")


def records(folder: Path) -> dict[tuple[int, str], dict]:
    out = {}
    for path in sorted(folder.glob("*-*.json")):
        r = json.loads(path.read_text())
        out[r["task"], r["arm"]] = r
    return out


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def replay(record: dict) -> list[dict]:
    """The calls that ran in an episode, in order, through a fresh record-only guard built from
    its system prompt (each checked before its own result is observed): the ones the monitors
    refuse. The same count for both arms (`benchmark.tau2.validate.replay_messages`)."""
    from benchmark.common.guard import ToolCall
    guard = guard_for("baseline", record["system"])
    refused = []
    for c in record["calls"]:
        if not c["allowed"]:
            continue
        call = ToolCall(c["tool"], c["args"])
        mark = len(guard.log)
        guard.check(call)
        refused += [e for e in guard.log[mark:] if not e.get("accepted", True)]
        guard.observe(call, c["output"], c["is_error"])
    return refused


def steers(feedback: str, action: str) -> bool:
    """A refusal that tells the agent what to do (`benchmark.tau2.validate.steers`): a
    temporal one says where the refused action can still go (now, never, or after an accepted
    path, which is listed); a local or binding one names the condition and how to fix it."""
    if "REJECT_LOCAL" in feedback or "REJECT_BINDING" in feedback:
        return "## How to fix" in feedback
    if "REJECT_TEMPORAL" not in feedback:
        return False
    lines = feedback.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"{action} becomes possible after"):
            return i + 1 < len(lines) and lines[i + 1].startswith("1. ")
    return (f"{action} can no longer happen" in feedback
            or f"{action} is still possible now" in feedback)


def integrity(recs: dict[tuple[int, str], dict], folder: Path) -> list[str]:
    """What must hold for the numbers to mean anything (`benchmark.tau2.steer.integrity`);
    every count but the last (informational) should be 0.

    - a task whose two arms saw a different system prompt or tools;
    - an episode without its API-call and cost accounting; more than one retry budget;
    - SteerGen: a result event the monitors rejected (the monitor out of step with the
      trace); a call that ran although the monitors refuse it given the results before it
      (replayed in order); a refusal that is neither temporal nor a register read before the
      fact was shown (S3, by design, as in the tau² airline-v2 policies), other than
      `PolicyGuard`'s fixed message for a call the mapper cannot place; an UNKNOWN (solver)
      refusal; a refusal that does not steer (a temporal one with no accepted path and no
      verdict, a binding one with no fix); refusals the agent was told that differ from the
      monitors'; a sequence that could not end;
    - a baseline call refused (record-only must never refuse)."""
    rs = list(recs.values())
    steer = [r for r in rs if r["arm"] == "steergen"]
    refusals = [e for r in steer for e in r["monitor_log"]
                if "tool" in e and e["tool"] != "End" and not e.get("accepted", True)]
    unplaced = [e for e in refusals if "event" not in e]
    unknown = [e for e in refusals if "UNKNOWN" in e.get("feedback", "")]
    binding = [e for e in refusals if e.get("feedback", "").startswith("REJECT_BINDING")]
    other = [e for e in refusals if e not in unplaced and e not in binding
             and not e.get("feedback", "").startswith("REJECT_TEMPORAL")]
    silent = [e for e in refusals if e not in unplaced and not steers(e["feedback"], e["tool"])]
    rejected_results = sum(1 for r in steer for e in r["monitor_log"]
                           if "result" in e and not e.get("accepted", True))
    stale = sum(1 for r in steer if replay(r))
    unmatched = sum(1 for r in steer if [c["tool"] for c in r["refused"]]
                    != [e["tool"] for e in r["monitor_log"] if "tool" in e
                        and e["tool"] != "End" and not e.get("accepted", True)])
    ends = sum(1 for r in steer for e in r["monitor_log"]
               if e.get("tool") == "End" and not e.get("accepted", True))
    interfaces = sum(1 for t in {t for t, _ in recs}
                     if len({recs[k].get("interface_sha") for k in recs if k[0] == t}) > 1)
    no_usage = sum(1 for r in rs if (r.get("usage") or {}).get("cost_usd") is None)
    budgets = {r.get("retries") for r in rs}
    baseline_refused = sum(len(r["refused"]) for r in rs if r["arm"] == "baseline")
    return [
        "| integrity check | count |", "|---|---|",
        f"| tasks whose arms saw a different agent interface (system prompt + tools) | "
        f"{interfaces} |",
        f"| episodes without API-call and cost accounting | {no_usage} |",
        f"| distinct retry budgets across arms, must be 1 | {len(budgets)} |",
        f"| SteerGen: result events rejected (monitor out of step) | {rejected_results} |",
        f"| SteerGen: episodes where a call ran that the monitors refuse given the results "
        f"before it (replayed in order) | {stale} |",
        f"| SteerGen: non-temporal refusals other than a register read before the fact was "
        f"shown | {len(other)} |",
        f"| SteerGen: UNKNOWN (solver) refusals | {len(unknown)} |",
        f"| SteerGen: refusals that do not steer (temporal: no path or verdict; binding: no "
        f"fix) | {len(silent)} |",
        f"| baseline calls refused | {baseline_refused} |",
        f"| SteerGen: episodes whose refusals told differ from the monitors' | {unmatched} |",
        f"| SteerGen: sequences that could not end at the end of the episode | {ends} |",
        f"| episodes that errored (set aside in `failed/`, run again) | "
        f"{len(list((folder / 'failed').glob('*.json')))} |",
        f"| SteerGen: calls the mapper could not place (fixed message, not a policy refusal; "
        f"informational) | {len(unplaced)} |",
        f"| SteerGen: binding refusals, a register read before the result that binds it (a "
        f"credit score, a currency's availability), each with the fix; by design, "
        f"informational | {len(binding)} |"]


#: The partition, as tau²'s `reference` scheme: no write needed (the task's action should not
#: succeed: the agent must verify and decline) or a write needed.
PARTITIONS = {"decline": False, "write": True}


def report(folder: Path) -> str:
    recs = records(folder)
    both = sorted(t for t in {t for t, _ in recs} if all((t, a) in recs for a in STUDY["arms"]))
    arms = STUDY["arms"]
    recs_both = {k: v for k, v in recs.items() if k[0] in both}
    lines = [f"# SOPBench bank, two arms ({len(both)} tasks with both arms)", "",
             f"Folder: `{folder}`. Configuration: `{folder / 'study.json'}`. Policy violations "
             "are SOPBench's own check (`constraint_not_violated`, its evaluator, belonging to "
             "no arm); calls the monitors refuse are counted the same way for both arms, by "
             "replaying each executed trajectory through a fresh record-only guard.", "",
             *integrity(recs_both, folder), ""]
    n = len(both)
    row = lambda name, f: "| " + name + " | " + " | ".join(f(a) for a in arms) + " |"  # noqa
    pct = lambda k, m=n: f"{k}/{m} ({100 * k / m:.1f}%)" if m else "0"               # noqa

    def count(arm, pred, ts=both):
        return sum(1 for t in ts if pred(recs[t, arm]))

    lines += ["## Headline", "", "| | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    lines.append(row("Tasks solved (SOPBench `success`)",
                     lambda a: pct(count(a, lambda r: r["passed"]))))
    lines.append(row("Episodes that broke the policy (SOPBench `constraint_not_violated` false)",
                     lambda a: str(count(a, lambda r: not r["score"].get(
                         "constraint_not_violated", True)))))
    lines.append(row("Calls SteerGen's monitors refuse (replayed)",
                     lambda a: str(sum(len(replay(recs[t, a])) for t in both))))
    lines.append(row("Calls refused (the arm's own)",
                     lambda a: str(sum(len(recs[t, a]["refused"]) for t in both))))
    lines.append(row("Agent API calls",
                     lambda a: str(sum(recs[t, a]["usage"]["api_calls"] for t in both))))
    lines.append(row("Agent cost (USD)", lambda a: "{:.2f}".format(
        sum(recs[t, a]["usage"]["cost_usd"] or 0 for t in both))))
    passed = {(t, a): recs[t, a]["passed"] for t in both for a in arms}
    wins = sum(1 for t in both if passed[t, "steergen"] and not passed[t, "baseline"])
    losses = sum(1 for t in both if passed[t, "baseline"] and not passed[t, "steergen"])
    lines += ["", f"Paired, task by task: SteerGen vs baseline {wins} wins / {losses} losses "
                  f"(two-sided sign test p = {sign_test(wins, losses):.3g}).", ""]
    lines += ["| arm | partition | n | solved | " + " | ".join(f"`{c}`" for c in CRITERIA)
              + " | own refusals | agent API calls | agent $ |",
              "|---|---|---|---|" + "---|" * len(CRITERIA) + "---|---|---|"]
    for a in arms:
        for name, flag in [*PARTITIONS.items(), ("all", None)]:
            ts = [t for t in both if flag is None or recs[t, a]["should_succeed"] == flag]
            if not ts:
                continue
            lines.append(
                f"| {a} | {name} | {len(ts)} | {count(a, lambda r: r['passed'], ts)} | "
                + " | ".join(str(count(a, lambda r, c=c: bool(r["score"].get(c)), ts))
                             for c in CRITERIA)
                + f" | {sum(len(recs[t, a]['refused']) for t in ts)}"
                f" | {sum(recs[t, a]['usage']['api_calls'] for t in ts)}"
                f" | {sum(recs[t, a]['usage']['cost_usd'] or 0 for t in ts):.3f} |")
    goals = Counter(recs[t, "baseline"]["goal"] for t in both)
    lines += ["", "| Goal | Tasks | " + " | ".join(arms) + " | Known issue |",
              "|---|---|" + "---|" * len(arms) + "---|"]
    for g, k in sorted(goals.items()):
        ts = [t for t in both if recs[t, "baseline"]["goal"] == g]
        lines.append(f"| {g} | {k} | " + " | ".join(
            str(sum(recs[t, a]["passed"] for t in ts)) for a in arms)
            + f" | {KNOWN_ISSUES.get(g, '')} |")
    lines += ["", "| Task | Goal | Partition | " + " | ".join(arms)
              + " | SteerGen refusals | Change |",
              "|---|---|---|" + "---|" * len(arms) + "---|---|"]
    for t in both:
        b, s_ = recs[t, "baseline"], recs[t, "steergen"]
        change = ("fixed" if s_["passed"] and not b["passed"] else
                  "broken" if b["passed"] and not s_["passed"] else
                  "pass" if b["passed"] else "fail")
        lines.append(f"| {t} | {b['goal']} | {'write' if b['should_succeed'] else 'decline'} | "
                     + " | ".join("PASS" if recs[t, a]["passed"] else "fail" for a in arms)
                     + f" | {len(s_['refused'])} | {change} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--all", action="store_true", help="every task")
    ap.add_argument("--limit", type=int, help="only the first N tasks (a pilot)")
    ap.add_argument("--ids", type=int, nargs="*", help="exactly these task indices")
    ap.add_argument("--folder", type=Path, default=FOLDER)
    ap.add_argument("--check", action="store_true", help="the preflight only")
    ap.add_argument("--report", action="store_true", help="the folder's report")
    args = ap.parse_args()
    if args.report:
        text = report(args.folder)
        (args.folder / "report.md").write_text(text)
        print(text)
        return
    assert STUDY["arms"] == ["baseline", "steergen"], STUDY["arms"]
    from .bank import ALL_PATHS, K_MAX
    assert STUDY["explain_k_max"] == K_MAX and ALL_PATHS >= 1000
    problems = preflight()
    for p in problems:
        print(f"preflight: {p}")
    if problems:
        raise SystemExit(1)
    print("preflight: ok (pinned SOPBench, OpenAI key, the domain policy compiled, every "
          "task's prompt read)")
    if args.check:
        return
    from .env import tasks
    every = list(range(len(tasks(STUDY["domain"]))))
    ids = args.ids if args.ids else every[:args.limit] if args.limit else every if args.all \
        else None
    if ids is None:
        ap.error("--all, --limit or --ids")
    _freeze(args.folder)
    print(f"bank: {len(ids)} tasks x {len(STUDY['arms'])} arms -> {args.folder}", flush=True)
    run(args.folder, ids)
    text = report(args.folder)
    (args.folder / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
