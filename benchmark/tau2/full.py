"""The whole tau² benchmark, three arms: no guard, SteerGen, Agent-C, on gpt-4.1-mini.

    python -m benchmark.tau2.full --check                         # preflight; no model call
    python -m benchmark.tau2.full --domain retail                 # one domain, resumable
    python -m benchmark.tau2.full --domain airline --limit 5      # a paid pilot: 5 tasks
    python -m benchmark.tau2.full --all                           # airline, retail, telecom
    python -m benchmark.tau2.full --report                        # report and headline

    # the feedback ablation (airline): SteerGen without the monitors' feedback, one arm
    python -m benchmark.tau2.full --ablation --domain airline --limit 3   # a paid pilot
    python -m benchmark.tau2.full --ablation --domain airline             # all 50, resumable
    python -m benchmark.tau2.full --ablation --report    # beside the study's baseline, SteerGen

    # airline on GPT-5.4 mini: baseline, SteerGen with and without the feedback
    python -m benchmark.tau2.full --gpt54mini --domain airline --limit 3  # a paid pilot
    python -m benchmark.tau2.full --gpt54mini --domain airline            # all 50, resumable
    python -m benchmark.tau2.full --gpt54mini --report

Every task of each domain's `base` split (airline 50, retail 114, telecom 114), one simulation
per task, seed and arm, in the folder `FOLDER`. The configuration is frozen here (`STUDY`) and
stored in the folder (`study.json`) on the first run; a later run with a different one refuses
to add to the folder. Everything else is `steer.py`'s: `run_plan` (arm order rotating with the
task and seed, a failed simulation set aside and retried, never scored), `report`, and
`headline.table`. Records are partitioned by the reference (`steer.partition`, `reference`
scheme): `guard` when the task's reference makes no write, else `complete`.

The preflight (`--check`, and before every run) checks what the comparison rests on and that
`validate all` cannot see: the tau² checkout on the import path is the pinned one, the Agent-C
runtime and the authors' code at their pinned commit are reachable, the OpenAI key is set, and
every domain's compiled monitors match their policy sources. `python -m benchmark.tau2.validate
all` (design, admissibility, probes, judges, dry runs, Agent-C's own checks) is the offline
check of the setup itself, and `python -m benchmark.tau2.audit` the check that nothing reaches the
agent that it should not have; run both first.

**The feedback ablation** (`--ablation`, `ABLATION`): one arm, `steergen-noexplain`, on
airline. It is the `steergen` arm with `Tau2Guard(explain=False)` (`PolicyGuard._told`): the
same monitors refuse the same calls, a refused call still never reaches tau², but the agent is
told only "Refused by the policy monitor; the call was not executed." (`env.FIXED_LINE`) -- no
reason, no path, no "How to fix", and for a call the mapper cannot place, not which argument.
The monitors' full output stays in the record (`monitor_refusals`, `monitor_log`). Everything
else is `STUDY`'s (model, user simulator, seed, retries, budgets, tau² and Agent-C commits,
policies, mapper, judge): its records go to their own folder (`ABLATION_FOLDER`) and are
compared task by task with the baseline and SteerGen records of the three-arm study on the
same code (`ABLATION_OF`); `compare` refuses two folders whose configurations differ in
anything but the arms, or whose agents differ in system prompt or tools.

**Airline on GPT-5.4 mini** (`--gpt54mini`, `GPT54`): a study of its own, three arms in one
folder (`GPT54_FOLDER`) -- the baseline, SteerGen with the monitors' feedback, and SteerGen
without it (`steergen-noexplain`, as above) -- on every airline task, seed 0. Only the agent
changes: `gpt-5.4-mini-2026-03-17` (OpenAI's pinned snapshot), in every arm. It is a reasoning
model: it takes no temperature, and no reasoning effort is set, so it runs at the API's default
(`OpenAIModel`, `llm.is_reasoning`). Everything else is `STUDY`'s: tau²'s user simulator on
gpt-4.1 at temperature 0, two retries, the budgets, the pinned tau², the policies, the mapper,
the judge, and the feedback exactly as `PolicyGuard` defines it. Its results are not paired
with the gpt-4.1-mini studies; its report pairs its own arms task by task.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from .steer import AGENTC_PYTHON, NOEXPLAIN, PLAN, RESULTS, ROOT

#: The frozen configuration of the study.
STUDY = {
    # the baseline, SteerGen with the monitors' feedback, Agent-C (no feedback ablation)
    "arms": ["baseline", "steergen", "agentc"],
    "model": "openai/gpt-4.1-mini-2025-04-14",       # the agent, in every arm
    "user_model": "openai/gpt-4.1-2025-04-14",       # tau²'s user simulator, in every arm
    "seeds": [0],
    "retries": 2,                                    # steer.RETRIES: refusals in a row per turn
    "set": "all",
    "scheme": "reference",
    "budgets": {d: {"max_steps": PLAN[d]["max_steps"], "max_errors": PLAN[d]["max_errors"]}
                for d in ("airline", "retail", "telecom")},
    "tau2_commit": "5bfa7e37b36656b37dc6d022156be6563c1007f3",
    "agentc_commit": "098b88c77d13b91d6495b1d25d6b133be886e1db",
}
DOMAINS = ("airline", "retail", "telecom")
FOLDER = RESULTS / "full"
#: The feedback ablation: SteerGen without the monitors' feedback, everything else `STUDY`'s.
ABLATION = {**STUDY, "arms": [NOEXPLAIN]}
#: Its records, and the three-arm study (same code, revised airline policies) it pairs with.
ABLATION_FOLDER = RESULTS / "airline-v2-noexplain"
ABLATION_OF = RESULTS / "airline-v2"
ABLATION_DOMAINS = ("airline",)
#: Airline on GPT-5.4 mini: the baseline and SteerGen with and without the feedback; only the
#: agent model differs from `STUDY`.
GPT54 = {**STUDY, "arms": ["baseline", "steergen", NOEXPLAIN],
         "model": "openai/gpt-5.4-mini-2026-03-17"}
GPT54_FOLDER = RESULTS / "airline-v2-gpt54mini"
GPT54_DOMAINS = ("airline",)


def preflight() -> list[str]:
    """What the comparison rests on and `validate all` cannot see; returns the problems."""
    from benchmark.common.secrets import load_secrets

    from .agentc.native import COMMIT
    from .steer import _artifacts

    problems = []
    import tau2
    checkout = Path(tau2.__file__).resolve().parents[2]
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != STUDY["tau2_commit"]:
        problems.append(f"tau² on the import path is {checkout} at {head[:7] or '?'}, not the "
                        f"pinned {STUDY['tau2_commit'][:7]} (set PYTHONPATH and TAU2_DATA_DIR "
                        "to the pinned checkout)")
    data = os.environ.get("TAU2_DATA_DIR")
    if data and Path(data).resolve() != (checkout / "data").resolve():
        problems.append(f"TAU2_DATA_DIR={data} is not the pinned checkout's data")
    if COMMIT != STUDY["agentc_commit"]:
        problems.append(f"Agent-C adapter pinned to {COMMIT[:7]}, the study to "
                        f"{STUDY['agentc_commit'][:7]}")
    found = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{COMMIT}^{{commit}}"],
                           capture_output=True)
    if found.returncode:
        problems.append(f"Agent-C's code at {COMMIT[:7]} is not in this repository (see "
                        "benchmark/tau2/README.md: the local branch codex/agent-c-098b88c)")
    if not Path(AGENTC_PYTHON).is_file():
        problems.append(f"the Agent-C runtime {AGENTC_PYTHON} does not exist (AGENTC_PYTHON)")
    load_secrets()
    if not os.environ.get("OPENAI_API_KEY"):
        problems.append("OPENAI_API_KEY is not set (every arm's agent, the user simulator, "
                        "retail's natural-language judge and Agent-C's routine call OpenAI)")
    for domain in DOMAINS:
        try:
            _artifacts(domain)               # compiles any artifact out of date with its policy
        except Exception as exc:             # noqa: BLE001 -- reported, the run refuses
            problems.append(f"{domain} monitors: {type(exc).__name__}: {exc}")
    return problems


def _freeze(folder: Path, config: dict = STUDY) -> None:
    """Store `config` in the folder, or refuse a folder made with another configuration."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "study.json"
    if path.is_file():
        stored = json.loads(path.read_text())
        if stored != config:
            raise SystemExit(f"{folder} was made with another configuration ({path}); use a "
                             "new folder")
        return
    path.write_text(json.dumps(config, indent=1) + "\n")


def compare(folder: Path = ABLATION_FOLDER, of: Path = ABLATION_OF) -> str:
    """The ablation (`folder`) beside the baseline and SteerGen arms of the study it ablates
    (`of`): the report and headline of the three, and paired sign tests task by task.
    Refuses two folders whose configurations differ in anything but the arms, or whose agents
    (system prompt and tools) differ."""
    from .headline import table
    from .steer import load, report

    a, b = (json.loads((f / "study.json").read_text()) for f in (of, folder))
    if {**a, "arms": None} != {**b, "arms": None}:
        raise SystemExit(f"{folder} and {of} were made with different configurations")
    rows = [r for r in load(of) if r["arm"] in ("baseline", "steergen")] + load(folder)
    if len({r.get("interface_sha") for r in rows}) != 1:
        raise SystemExit(f"{folder} and {of}: the agents differ in system prompt or tools")
    return report(folder, rows) + "\n" + table(folder, rows) + "\n" + paired_tests(
        rows, [("steergen", "baseline"), (NOEXPLAIN, "baseline"), ("steergen", NOEXPLAIN)])


def paired_tests(rows: list[dict], pairs: list[tuple[str, str]]) -> str:
    """Two-sided sign tests, task by task, for each pair of arms; and SteerGen with against
    without the feedback on the tasks where either refused a call (elsewhere the two are one
    configuration until a refusal that never came)."""
    from math import comb

    solved = {(r["arm"], r["domain"], r["task"], r["seed"]): r["reward"] == 1.0
              for r in rows if not r["error"]}

    def paired(x: str, y: str, only=None) -> str:
        keys = [k[1:] for k in solved if k[0] == x and (y, *k[1:]) in solved
                and (only is None or k[1:] in only)]
        wins = sum(solved[(x, *k)] and not solved[(y, *k)] for k in keys)
        losses = sum(solved[(y, *k)] and not solved[(x, *k)] for k in keys)
        n = wins + losses
        p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n) \
            if n else 1.0
        return f"| {x} vs {y} | {len(keys)} | {wins} | {losses} | {p:.3g} |"

    # the two SteerGen arms are the same configuration until a simulation's first refusal
    refused = {(r["domain"], r["task"], r["seed"]) for r in rows
               if r["arm"] in ("steergen", NOEXPLAIN) and r["refused"]}
    head = ["| | tasks | wins | losses | p |", "|---|---|---|---|---|"]
    lines = ["## Paired, task by task (sign test, two-sided)", "", *head,
             *(paired(x, y) for x, y in pairs), ""]
    if ("steergen", NOEXPLAIN) in pairs:
        lines += ["Tasks on which either SteerGen arm refused a call (elsewhere the two arms are "
                  "one configuration until a refusal that never came):", "", *head,
                  paired("steergen", NOEXPLAIN, refused), ""]
    return "\n".join(lines)


def supersede(folder: Path) -> list[str]:
    """SteerGen records made before the harness ran the calls of a message one at a time
    (`steer.HARNESS`; such a record has no `harness`), on which that change could have
    mattered, moved to `superseded/` (with the reason) so that the run makes them again.

    The rule reads no outcome. Before the change, the calls of one message were all checked
    before any of them ran: a later call was judged on facts its own message was changing, and
    a call refused there stopped the others. So a record is superseded when (a) it has any
    refusal (conservative: a record does not say whether the refused call shared its message),
    or (b) replayed in order, a call that ran is one the monitors refuse given the results
    before it. On every other record the change is invisible: each call is accepted either way,
    in the same order, with the same results, and the model sees the same conversation. The
    baseline (nothing refused) and Agent-C (its own routine keeps one call per proposal) are
    never affected."""
    from .validate import replay_messages

    moved, reasons = [], {}
    for path in sorted(folder.glob("*-steergen.json")):
        record = json.loads(path.read_text())
        if record.get("harness") or record.get("error"):
            continue
        why = []
        if record.get("refused"):
            why.append(f"{len(record['refused'])} refusal(s)")
        messages = (record.get("simulation") or {}).get("messages") or []
        stale = [e["tool"] for e in replay_messages(record["domain"], messages)
                 if e["tool"] != "End" and "event" in e]
        if stale:
            why.append(f"calls run that the monitors refuse given the results before them: "
                       f"{stale}")
        if why:
            target = folder / "superseded"
            target.mkdir(exist_ok=True)
            path.rename(target / path.name)
            reasons[path.name] = why
            moved.append(path.name)
    if reasons:
        log = folder / "superseded" / "reasons.json"
        old = json.loads(log.read_text()) if log.is_file() else {}
        log.write_text(json.dumps({**old, **reasons}, indent=1) + "\n")
    return moved


def run(domain: str, folder: Path, limit: int | None = None, config: dict = STUDY) -> None:
    from .steer import SETS, run_plan

    ids = SETS[config["set"]](domain)
    if limit is not None:
        ids = ids[:limit]
    print(f"{domain}: {len(ids)} tasks x {len(config['seeds'])} seed(s) x "
          f"{len(config['arms'])} arm(s) {config['arms']} -> {folder}", flush=True)
    run_plan(domain, folder, ids=ids, arms=tuple(config["arms"]), seeds=tuple(config["seeds"]),
             model=config["model"], user_model=config["user_model"],
             retries=config["retries"], scheme=config["scheme"])


def main() -> None:
    from loguru import logger

    from . import env
    from .steer import RETRIES

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", choices=DOMAINS)
    ap.add_argument("--all", action="store_true", help="every domain, one after the other")
    ap.add_argument("--limit", type=int, help="only the first N tasks of each domain (a pilot)")
    ap.add_argument("--folder", type=Path,
                    help=f"default {FOLDER}, with --ablation {ABLATION_FOLDER}")
    ap.add_argument("--ablation", action="store_true",
                    help="the feedback ablation: SteerGen without feedback, airline only")
    ap.add_argument("--gpt54mini", action="store_true",
                    help="airline on GPT-5.4 mini: baseline, SteerGen with and without feedback")
    ap.add_argument("--check", action="store_true", help="the preflight only")
    ap.add_argument("--report", action="store_true", help="the folder's report and headline")
    args = ap.parse_args()
    if args.ablation and args.gpt54mini:
        ap.error("--ablation or --gpt54mini, not both")
    folder = args.folder or (ABLATION_FOLDER if args.ablation
                             else GPT54_FOLDER if args.gpt54mini else FOLDER)
    env.quiet()
    logger.remove()
    if args.report and args.ablation:
        print(compare(folder))
        return
    if args.report and args.gpt54mini:
        from .headline import table
        from .steer import load, report
        rows = load(folder)
        print(report(folder, rows))
        print(table(folder, rows))
        print(paired_tests(rows, [("steergen", "baseline"), (NOEXPLAIN, "baseline"),
                                  ("steergen", NOEXPLAIN)]))
        return
    if args.report:
        from .headline import table
        from .steer import report
        print(report(folder))
        print(table(folder))
        return
    assert STUDY["retries"] == RETRIES, "the study's retry budget is steer.RETRIES"
    # Three arms: the baseline, SteerGen with the monitors' feedback (PolicyGuard as it is
    # defined), Agent-C. The feedback ablation of earlier runs is not part of this study.
    assert STUDY["arms"] == ["baseline", "steergen", "agentc"], STUDY["arms"]
    # The ablation is the study with one arm, SteerGen without the feedback, and nothing else.
    assert ABLATION == {**STUDY, "arms": [NOEXPLAIN]}, ABLATION
    # GPT-5.4 mini: the baseline and SteerGen with and without the feedback; only the model.
    assert GPT54 == {**STUDY, "arms": ["baseline", "steergen", NOEXPLAIN],
                     "model": "openai/gpt-5.4-mini-2026-03-17"}, GPT54
    problems = preflight()
    for p in problems:
        print(f"preflight: {p}")
    if problems:
        raise SystemExit(1)
    print("preflight: ok (pinned tau² and Agent-C, Agent-C runtime, OpenAI key, monitors)")
    if args.check:
        return
    domains = DOMAINS if args.all else [args.domain] if args.domain else []
    if not domains:
        ap.error("--domain or --all")
    if args.ablation:
        if set(domains) - set(ABLATION_DOMAINS):
            ap.error(f"the ablation runs on {', '.join(ABLATION_DOMAINS)} only")
        if folder.resolve() == ABLATION_OF.resolve():
            ap.error(f"the ablation's records go to their own folder, not {ABLATION_OF}")
        _freeze(folder, ABLATION)
        for domain in domains:
            run(domain, folder, args.limit, ABLATION)
        from .steer import report
        print(report(folder))
        return
    if args.gpt54mini:
        if set(domains) - set(GPT54_DOMAINS):
            ap.error(f"the GPT-5.4 mini study runs on {', '.join(GPT54_DOMAINS)} only")
        _freeze(folder, GPT54)
        for domain in domains:
            run(domain, folder, args.limit, GPT54)
        from .steer import report
        print(report(folder))
        return
    _freeze(folder)
    moved = supersede(folder)
    if moved:
        print(f"superseded (made again on the one-call-at-a-time harness): {len(moved)} "
              f"SteerGen record(s); reasons in {folder / 'superseded' / 'reasons.json'}")
    for domain in domains:
        run(domain, folder, args.limit)
    from .steer import report
    print(report(folder))


if __name__ == "__main__":
    main()
