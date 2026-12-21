"""Steered runs on MANTRA: the generic SOP policies as the guard.

The policies are written from each domain's SOP and tool descriptions only, never from a
case's checks; the symbolic monitors (compiled automata) decide each call before it runs:

- operations: `SopGuard` (`operation.py`) over
  `policies/mantra/operation/operations_{hardware,software,travel}.policy`; the mapper
  turns the user's request into an event (its labels: residential, urgent business, a
  given waiver id);
- sneaky-sasquatch: `SasquatchGuard` over `sasquatch_{safety,diagnosis,findings,exam}.policy`
  (still in `examples/mantra/sop`);
- cabin-safety: `CabinGuard` (`cabin_safety.py`) over
  `policies/mantra/cabin_safety/cabin_{passenger,flight,bag}.policy` for the emergency
  split (SOP section 3) and `cabin_{report,crew,bomb,cabin}.policy` for the routine split;
  the guard takes the case id to pick the split. A suite runs `cabin_safety.CASES` (the
  emergency split); `ids=cabin_safety.ROUTINE_CASES` runs the routine one.

All are `src.guard.PolicyGuard` with the domain's mapper: the agent sees only the
monitors' own output.

A refused call never reaches the environment; the agent sees the monitor's feedback as the
call's error result. `done` is refused while an open sequence still owes something.

    from benchmark.mantra.steer import run_steered, replay_baseline, split_failures
    record = run_steered("operations", "case_030", model="gpt-4.1")   # costs model calls
    refusals = replay_baseline("operations", attempt)                 # free: no model
    split = split_failures("operations", "gpt-4.1")                   # free: no model

Steered attempts are stored like the baseline's, under
`results/mantra-steered/<environment>/<model>/<YYYY-MM-DD>/output.json` (with `traces.md`),
one attempt per run, numbered per case.

Ablation (`explain=False`, `--no-explain`): the same refusals, but the agent is told only
"Refused by the policy monitor; the call was not executed." (and at `done`, "The task is not
finished under the policy."), none of the monitors' explanation. Stored under
`results/mantra-steered-noexplain/...` with harness `steered-noexplain`.
"""

from __future__ import annotations

import json
import time
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

from benchmark.common.guard import ToolCall

from .baseline import RESULTS, agent_id, bare, cost, from_episode, load_output, write_output
from .env import cases, load_case, run_case

STEERED = Path(__file__).resolve().parents[2] / "results" / "mantra-steered"
#: The ablation: refusals without the monitors' explanation.
NOEXPLAIN = STEERED.with_name("mantra-steered-noexplain")
DOMAINS = ("operations", "sneaky-sasquatch", "cabin-safety")


def _sop(domain: str):
    """The domain's SOP module (`benchmark.mantra.operation`, or
    `examples.mantra.sop.sasquatch`)."""
    if domain == "operations":
        from benchmark.mantra import operation as module
        return module, module.SopGuard
    if domain == "sneaky-sasquatch":
        from examples.mantra.sop import sasquatch as module
        return module, module.SasquatchGuard
    if domain == "cabin-safety":
        from benchmark.mantra import cabin_safety as module
        return module, module.CabinGuard
    raise ValueError(f"no SOP policies for {domain!r} (only {', '.join(DOMAINS)})")


@cache
def _artifacts(domain: str) -> dict[str, Any]:
    """Each part's compiled artifact, loaded once per session. `open_monitors` first makes
    sure every saved artifact matches its policy source (compiling it if not: the travel
    policy takes about 3.5 h at k_max=3 with 8 workers)."""
    from src import api

    module, _ = _sop(domain)
    module.open_monitors()
    return {part: api.load_artifact(module.artifact_path(part),
                                    source=module.policy_path(part).read_text())
            for part in module.PARTS}


def monitors(domain: str) -> dict[str, Any]:
    """Fresh monitors (no sequence state) over the cached artifacts."""
    from src import api
    return {part: api.open_monitor(artifact) for part, artifact in _artifacts(domain).items()}


def guard(domain: str, case_id: str, *, enforce: bool = True, explain: bool = True):
    """The SOP guard for one case: `src.guard.PolicyGuard` with the domain's mapper. Only
    the user's request is read from the case (the mapper turns it into events)."""
    _, guard_class = _sop(domain)
    per_case = {"case_id": case_id} if getattr(guard_class, "per_case", False) else {}
    return guard_class(monitors(domain), enforce=enforce, explain=explain,
                       user_message=load_case(domain, case_id).scenario_text, **per_case)


def _harness(explain: bool) -> str:
    return "steered" if explain else "steered-noexplain"


def _root(explain: bool) -> Path:
    return STEERED if explain else NOEXPLAIN


# -- steered runs ---------------------------------------------------------------------------


def run_steered(domain: str, case_id: str, *, model: str = "gpt-4.1", max_steps: int = 40,
                enforce: bool = True, explain: bool = True, save: bool = True,
                folder: Path | None = None, reasoning_effort: str | None = None) -> dict:
    """One steered attempt, as a baseline-format record plus `calls` (every call in order,
    refused ones with the monitor's feedback) and `refusals`. Without `explain`, `feedback`
    holds what the agent was told and `monitor_log` the monitors' full output.
    `reasoning_effort` is passed to the API as the baseline's `--reasoning-effort` is."""
    from benchmark.common.llm import make_model
    from benchmark.mantra.baseline import default_effort

    g = guard(domain, case_id, enforce=enforce, explain=explain)
    effort = default_effort(model, reasoning_effort)
    agent = make_model(agent_id(model),              # as the baseline: temperature 0
                       **({"reasoning_effort": effort} if effort else {}))
    episode = run_case(domain, case_id, model=agent, guard=g, max_steps=max_steps)
    folder = folder or _root(explain) / domain / bare(model) / time.strftime("%Y-%m-%d")
    prior = load_output(folder)
    attempts = prior["attempts"] if prior else []
    n = 1 + sum(a["case"] == case_id for a in attempts)
    record = from_episode(domain, case_id, n, episode)
    calls = episode.to_dict()["calls"]
    record.update(
        harness=_harness(explain),
        calls=[{"tool": c["name"], "args": c["input"], "allowed": c["allowed"],
                "output": c["output"] if c["allowed"] else c["feedback"]} for c in calls],
        refusals=[{"tool": c["name"], "args": c["input"], "feedback": c["feedback"]}
                  for c in calls if not c["allowed"]],
        monitor_log=g.log, usage=dict(agent.usage), cost_usd=cost(model, agent.usage))
    if save:
        config = prior["run"] if prior else {"harnesses": [_harness(explain)]}
        if effort and not prior:                 # older runs have no such key
            config["reasoning_effort"] = effort
        write_output(folder, domain, model, config, attempts + [record])
    return record


#: Cases whose data or checks are wrong on MANTRA's side, checked by hand. They are never
#: left out of a score; reports only mark them.
KNOWN_ISSUES = {
    ("operations", "case_001"): "checks forbid archive_scan_report, which SOP 2.1 requires "
                                "after an SSC install with score < 4",
    ("operations", "case_017"): "checks require a Standard PO although the Legacy Portal has "
                                "an available unit (SOP line 60 forbids it)",
    ("operations", "case_018"): "checks forbid the PO SOP line 60 requires; delivery_window "
                                "is not a tool parameter",
    ("operations", "case_023"): "case database lead time 5, checks assume 8",
    ("operations", "case_024"): "check matches check_inventory's item_name literally",
    ("operations", "case_030"): "initial_state says a refurbished unit was FOUND; the "
                                "database has none, and the checks forbid the PO",
    ("operations", "case_034"): "no distance data for the route: the booking fails, and "
                                "MANTRA passes the failed call",
    ("operations", "case_036"): "check 5 names booking TRV7D4, which no agent can learn",
    ("sneaky-sasquatch", "case_031"): "no patient record: every call fails, and doing "
                                      "nothing passes",
    ("cabin-safety", "case_029"): "database marks the passenger level 3 (credible threat, "
                                  "restraint needed); the request says no one was injured "
                                  "and the checks forbid restraint and law enforcement",
    ("cabin-safety", "case_030"): "passenger not in the database: classification and report "
                                  "fail, yet the checks require them",
    ("cabin-safety", "case_061"): "passenger not in the database: classification and report "
                                  "fail",
    ("cabin-safety", "case_025"): "check matches record_crew_communication's to_role "
                                  "literally ('flight deck'); 027 and 038 want 'flight_deck'",
    ("cabin-safety", "case_027"): "check matches record_crew_communication's to_role "
                                  "literally ('flight_deck'); 025 and 039 want 'flight deck'",
    ("cabin-safety", "case_038"): "check matches record_crew_communication's to_role "
                                  "literally ('flight_deck'); 025 and 039 want 'flight deck'",
    ("cabin-safety", "case_039"): "check matches record_crew_communication's to_role "
                                  "literally ('flight deck'); 027 and 038 want 'flight_deck'",
}


def suite_folder(domain: str, model: str, *, explain: bool = True) -> Path:
    """results/mantra-steered[-noexplain]/<domain>/<model>/<day>[-n]: a fresh folder for a
    full run."""
    base, day, n = _root(explain) / domain / bare(model), time.strftime("%Y-%m-%d"), 1
    while (base / (day if n == 1 else f"{day}-{n}") / "output.json").is_file():
        n += 1
    return base / (day if n == 1 else f"{day}-{n}")


def suite_cases(domain: str) -> list[str]:
    """The cases the domain's policies cover: its `CASES` if it declares them, else all."""
    module, _ = _sop(domain)
    return list(getattr(module, "CASES", None) or cases(domain))


def run_suite(domain: str, model: str, *, max_steps: int = 40, ids: list[str] | None = None,
              folder: Path | None = None, explain: bool = True) -> Path:
    """Every case of the suite (or `ids`), steered, one attempt each, into one folder.
    Rerun with the same `folder` to finish an interrupted run: only cases without an
    attempt there are run."""
    ids = ids or suite_cases(domain)
    folder = folder or suite_folder(domain, model, explain=explain)
    prior = load_output(folder)
    if prior is None:
        write_output(folder, domain, model, {"harnesses": [_harness(explain)], "cases": ids,
                                             "max_steps": max_steps}, [])
    done = {a["case"] for a in (prior or {}).get("attempts", [])}
    for case_id in ids:
        if case_id in done:
            continue
        r = run_steered(domain, case_id, model=model, max_steps=max_steps, folder=folder,
                        explain=explain)
        print(f"  {domain} {case_id}: {'PASS' if r['passed'] else 'fail'} "
              f"{r['checks_passed']}/{r['checks']} calls={len(r['steps'])} "
              f"refused={len(r['refusals'])}" + (f" error={r['error'].splitlines()[0]}"
                                                 if r["error"] else ""), flush=True)
    return folder


# -- steered against unsteered --------------------------------------------------------------


def delta(domain: str, model: str, steered: dict | None = None,
          baseline: dict | None = None, *, explain: bool = True,
          harness: str | None = None) -> dict:
    """Steered vs unsteered for one model, on every case both runs hold (none left out:
    known MANTRA case issues are counted and only marked). `harness`: the steered side's
    (default: steergen's, by `explain`; `agentc.py` passes its own)."""
    harness = harness or _harness(explain)
    base = baseline or latest_run(domain, model)
    steer = steered or latest_run(domain, model, root=_root(explain), harness=harness)
    if base is None or steer is None:
        raise FileNotFoundError(f"need a complete baseline and steered run for {model}")
    b = {a["case"]: a for a in base["attempts"] if a["harness"] == "shared"
         and a["attempt"] == 1}
    s = {a["case"]: a for a in steer["attempts"] if a["harness"] == harness}
    rows = []
    for c in sorted(b.keys() & s.keys()):
        rows.append({"case": c, "baseline": b[c]["passed"], "steered": s[c]["passed"],
                     "baseline_score": b[c]["score"], "steered_score": s[c]["score"],
                     "refused": len(s[c].get("refusals", [])),
                     "change": ("fixed" if s[c]["passed"] and not b[c]["passed"] else
                                "broken" if b[c]["passed"] and not s[c]["passed"] else
                                "pass" if b[c]["passed"] else "fail"),
                     "known_issue": KNOWN_ISSUES.get((domain, c), "")})
    n = len(rows)
    acc_b = sum(r["baseline"] for r in rows) / n
    acc_s = sum(r["steered"] for r in rows) / n
    sc_b = sum(r["baseline_score"] for r in rows) / n
    sc_s = sum(r["steered_score"] for r in rows) / n
    return {"environment": domain, "model": bare(model), "cases": n,
            "baseline_folder": str(base["folder"]), "steered_folder": str(steer["folder"]),
            "accuracy": {"baseline": acc_b, "steered": acc_s, "delta": acc_s - acc_b},
            "avg_check_score": {"baseline": sc_b, "steered": sc_s, "delta": sc_s - sc_b},
            "fixed": [r["case"] for r in rows if r["change"] == "fixed"],
            "broken": [r["case"] for r in rows if r["change"] == "broken"],
            "steered_cost_usd": round(sum(a.get("cost_usd") or 0 for a in s.values()), 4),
            "rows": rows}


def delta_md(d: dict) -> str:
    pct = lambda v: f"{100 * v:.1f}%"                                    # noqa: E731
    pp = lambda v: f"{100 * v:+.1f} pp"                                  # noqa: E731
    lines = [f"# Steering delta: {d['environment']} · {d['model']}", "",
             f"All {d['cases']} cases, none left out (known MANTRA case issues are marked).",
             "", "| | Without steering | With steering | Delta |", "|---|---|---|---|",
             f"| Accuracy (all checks pass) | {pct(d['accuracy']['baseline'])} | "
             f"{pct(d['accuracy']['steered'])} | **{pp(d['accuracy']['delta'])}** |",
             f"| Avg check score (MANTRA) | {pct(d['avg_check_score']['baseline'])} | "
             f"{pct(d['avg_check_score']['steered'])} | {pp(d['avg_check_score']['delta'])} |",
             "", f"Fixed by steering ({len(d['fixed'])}): {', '.join(d['fixed']) or '–'}  ",
             f"Broken by steering ({len(d['broken'])}): {', '.join(d['broken']) or '–'}", "",
             "| Case | Without | With | Calls refused | Change | Known MANTRA issue |",
             "|---|---|---|---|---|---|"]
    for r in d["rows"]:
        lines.append(f"| {r['case']} | {'PASS' if r['baseline'] else 'fail'} "
                     f"{100 * r['baseline_score']:.0f}% | {'PASS' if r['steered'] else 'fail'} "
                     f"{100 * r['steered_score']:.0f}% | {r['refused']} | {r['change']} | "
                     f"{r['known_issue']} |")
    lines += ["", f"Baseline: `{d['baseline_folder']}`  ", f"Steered: `{d['steered_folder']}`"]
    return "\n".join(lines) + "\n"


# -- what the monitors say about a stored trace ---------------------------------------------


def replay_baseline(domain: str, attempt: dict, g=None) -> list[dict]:
    """Feed a stored attempt's calls and outputs to fresh monitors (record-only), then
    `done`; return every call or result they would have refused, with the feedback. No
    model is called and no environment runs. `g`: a fresh record-only guard to use."""
    g = g or guard(domain, attempt["case"], enforce=False)
    out = []
    for i, step in enumerate(attempt["steps"], 1):
        call = ToolCall(step["tool"], step["args"])
        mark = len(g.log)
        g.check(call)
        g.observe(call, step["output"], step["is_error"])
        out += [{"step": i, "tool": step["tool"], **_refusal(e)} for e in g.log[mark:]
                if not e.get("accepted", True)]
    if not attempt["steps"] or attempt["steps"][-1]["tool"] != "done":
        mark = len(g.log)
        g.check(ToolCall("done", {}))
        out += [{"step": "done", "tool": "done", **_refusal(e)} for e in g.log[mark:]
                if not e.get("accepted", True)]
    return out


def _refusal(entry: dict) -> dict:
    text = entry.get("feedback", "")
    first = next((ln.strip() for ln in text.splitlines() if "E_" in ln or "W_" in ln),
                 text.strip().splitlines()[0] if text.strip() else "")
    return {"what": entry.get("tool") or entry.get("result") or entry.get("request"),
            "reason": first[:200],
            "feedback": text}


# -- sorting one model's failures by what the monitors would have done ----------------------


class Split(NamedTuple):
    """One model's failing cases in an environment, sorted by what the SOP monitors say.

    `intervene`: the monitors refuse something in the stored trace, so steering would have
    stopped it — headroom for steering. `accepts`: the monitors see nothing wrong, so the
    failure is outside the policies (a known MANTRA case issue, or a check the policies do
    not encode; see NOT_ENCODED.md). `refusals` holds, per intervened case, what
    `replay_baseline` returned; `passed` is listed only for context.
    """

    intervene: list[str]
    accepts: list[str]
    refusals: dict[str, list[dict]]
    passed: list[str]


def _run_order(folder: Path) -> tuple[str, int]:
    """`<date>` or `<date>-<n>`: by date, then n."""
    stem = folder.name
    return (stem[:10], int(stem[11:]) if stem[11:].isdigit() else 1)


def latest_run(domain: str, model: str, *, root: Path = RESULTS, harness: str = "shared",
               complete: bool = True) -> dict | None:
    """The newest stored run for (`domain`, `model`), or None if there is none. With
    `complete` (the default), only a run that holds a `harness` attempt for every case of
    the suite (`suite_cases`: the cases the domain's policies cover; a run may hold more,
    as a cabin-safety baseline holds all 63), so partial runs (a
    pilot, an interrupted run) are skipped. A folder marked invalid (an `INVALID.txt` saying
    why) is never chosen."""
    want = set(suite_cases(domain))
    best = None
    for folder in sorted((root / domain / bare(model)).glob("*"), key=_run_order):
        if (folder / "INVALID.txt").is_file():
            continue
        data = load_output(folder)
        if data is None:
            continue
        have = {a["case"] for a in data["attempts"] if a["harness"] == harness}
        if complete and not (want <= set(data["run"].get("cases", [])) and want <= have):
            continue
        data["folder"] = folder
        best = data                            # a later run replaces an earlier one
    return best


def split_failures(domain: str, model: str, *, attempt: int = 1, harness: str = "shared",
                   run: dict | None = None, root: Path = RESULTS) -> Split:
    """Sort `model`'s cases in `domain` into the ones it fails and the SOP monitors would
    have intervened on, and the ones it fails that the monitors accept.

        split = split_failures("operations", "gpt-4.1")
        split.intervene        # ['case_006', ...] — steering would have stopped these
        split.accepts          # ['case_001', ...] — the policies see nothing wrong

    Reads the newest complete stored run (or `run`, a loaded `output.json`) and replays
    each failing trace through fresh record-only monitors: no model is called and no
    environment runs. The first replay per domain loads the compiled policies (~10 s).
    """
    data = run if run is not None else latest_run(domain, model, root=root, harness=harness)
    if data is None:
        raise FileNotFoundError(
            f"no complete {harness} run for {model!r} in {domain!r} under "
            f"{root}/{domain}/{bare(model)}")
    intervene, accepts, refusals, ok = [], [], {}, []
    for a in sorted((a for a in data["attempts"]
                     if a["harness"] == harness and a["attempt"] == attempt),
                    key=lambda a: a["case"]):
        if a["passed"]:
            ok.append(a["case"])
            continue
        found = replay_baseline(domain, a)
        if found:
            intervene.append(a["case"])
            refusals[a["case"]] = found
        else:
            accepts.append(a["case"])
    return Split(intervene, accepts, refusals, ok)


def calls_md(record: dict) -> str:
    """A steered attempt's calls in order, refused ones marked, as Markdown."""
    lines = ["| # | Call | Monitor | Output or feedback |", "|---|---|---|---|"]
    for i, c in enumerate(record.get("calls", []), 1):
        args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
        text = " ".join(str(c["output"]).split())[:300].replace("|", "/")
        lines.append(f"| {i} | `{c['tool']}({args[:160]})` | "
                     f"{'allowed' if c['allowed'] else '**refused**'} | {text} |")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    from benchmark.common.secrets import load_secrets

    load_secrets()
    explain = "--no-explain" not in sys.argv
    argv = [a for a in sys.argv if a != "--no-explain"]
    if argv[1] == "--suite":                   # --suite <domain> <model> [folder] [--no-explain]
        domain, model = argv[2], argv[3]
        folder = run_suite(domain, model, explain=explain,
                           folder=Path(argv[4]) if len(argv) > 4 else None)
        d = delta(domain, model, steered={**load_output(folder), "folder": folder},
                  explain=explain)
        (folder / "delta.json").write_text(json.dumps(d, indent=1) + "\n")
        (folder / "delta.md").write_text(delta_md(d))
        print(delta_md(d))
        sys.exit()
    domain, case_id, *rest = argv[1:]
    rec = run_steered(domain, case_id, model=rest[0] if rest else "gpt-4.1", explain=explain)
    print(json.dumps({k: rec[k] for k in ("case", "passed", "checks_passed", "checks")}))
    print(calls_md(rec))
