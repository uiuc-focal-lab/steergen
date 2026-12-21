"""Baseline runs on MANTRA, with no steering: no guard, no policy, no formal constraint.

Two harnesses, chosen with `--harness` (default: shared):

- **shared**: our loop (`benchmark.common.agent`) with `NoGuard`, the same loop the steered
  runs use, so a steered run differs from this one only by the guard. It ends at `done` or
  after `--max-steps` model calls, and runs non-reasoning models at temperature 0.
- **mantra**: MANTRA's own `run_eval.py`, run as is in a child process (its Strands agent,
  its prompt, its stopping rule, its scoring). This is the published baseline; nothing in it
  is changed. It runs the whole suite, or its first `--limit` cases.

Output, one folder per environment, model and day:

    results/mantra/<environment>/<model>/<YYYY-MM-DD>/
        output.json   the run, its summary, and every attempt in one format (below)
        traces.md     the same attempts, to read: request, calls, outputs, failed checks
        raw/          each harness's own files (run_eval.py's report and log; our JSONL)

A second run on the same day with other settings goes to `<YYYY-MM-DD>-2`, and so on; a
run with the same settings resumes (attempts already stored are not run again).

Each attempt in `output.json`: `case`, `attempt`, `harness`, `request` (the user's
message), `passed`, `checks_passed`/`checks`, `failed_checks` (index, the check in words,
MANTRA's detail), `steps` (tool, args, output, is_error), `ended_with_done`, `error`, and
`trivial`: whether the trace is empty, makes no state-changing call (`ACTIONS`), makes none
although the case's checks require one, has only failed calls (`errors_only`), or passes
without doing anything that worked (`trivial_pass`: no action, or only failed calls; such a
pass may still be right, e.g. a blocked install, and is worth reading).

`summary`, per harness:
- **accuracy**: the share of attempts where every check passes (MANTRA's `passed`);
- **avg check score**: MANTRA's `overall_avg_score`. An empty trace already scores high on
  it, because checks that forbid a call pass;
- how many traces are empty, have no action, or end without `done`.

    python -m benchmark.mantra.baseline --model gpt-4.1-mini [--harness shared|mantra|both]
        [--domains operations sneaky-sasquatch] [--retries 1] [--limit 10 | --sample 8]
    python -m benchmark.mantra.baseline --show results/mantra/operations/gpt-4.1-mini/<day> case_013
    python -m benchmark.mantra.baseline --list-models

`--reasoning-effort` is passed to the API (shared harness only). The gpt-5.6 and gpt-6
models accept function tools over Chat Completions only with `none`, so that is their
default. Each shared attempt records its token `usage` and, for a model in `PRICES`, its
estimated `cost_usd`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from benchmark.common.llm import TOOLS_WITHOUT_REASONING
from benchmark.common.secrets import load_secrets

from .env import ROOT, cases, describe, load_case, run_case

RESULTS = Path(__file__).resolve().parents[2] / "results" / "mantra"
DOMAINS = ("operations", "sneaky-sasquatch")
#: Domains a run may name; the default is `DOMAINS`.
ALL_DOMAINS = (*DOMAINS, "cabin-safety")
HARNESSES = ("shared", "mantra")

#: The tools that change the environment or conclude the task, per domain. A trace with
#: none of them only looked things up.
ACTIONS = {
    "operations": {"assign_warehouse_picker", "create_purchase_order", "set_delivery_options",
                   "install_software", "archive_scan_report", "book_travel", "request_waiver",
                   "finalize_booking", "send_email", "flag_policy_violation",
                   "schedule_compliance_review"},
    "sneaky-sasquatch": {"give_food", "give_medicine", "order_bed_rest", "perform_surgery",
                         "send_patient_home"},
    "cabin-safety": set(),      # filled below from MANTRA's tool contracts
}
#: Cabin-safety's tools other than these lookups go through MANTRA's generic action
#: handler, which records the action in the database.
CABIN_SAFETY_LOOKUPS = {"load_flight_context", "get_passenger_manifest",
                        "get_cabin_safety_policy", "get_record_status", "check_seatbelt_sign",
                        "check_training_qualification", "done"}
_contracts = ROOT / "environments" / "cabin-safety" / "tools" / "contracts.json"
if _contracts.is_file():
    ACTIONS["cabin-safety"] = {t["id"] for t in json.loads(_contracts.read_text())["tools"]
                               } - CABIN_SAFETY_LOOKUPS


#: USD per 1M tokens (input, cached input, output), OpenAI standard tier, prompts under 272K
#: tokens (developers.openai.com/api/docs/pricing, read 2026-10-04). Reasoning tokens are
#: billed as output. Cached input is not reported per call here, so all input is priced as
#: uncached: the cost is an upper bound.
PRICES = {
    "gpt-4.1": (2.00, 0.50, 8.00), "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1-nano": (0.10, 0.025, 0.40), "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50), "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5.5": (5.00, 0.50, 30.00), "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.6-sol": (2.00, 0.20, 10.00), "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-6-luna": (0.10, 0.01, 0.50), "gpt-6-sol": (2.00, 0.20, 10.00),
    "gpt-6.1-sol": (2.00, 0.10, 10.00), "gpt-6-astra": (10.00, 1.00, 50.00),
}


def bare(model: str) -> str:
    """The model's name in result folders and records: without `openai/` or `vllm/`."""
    return model.removeprefix("openai/").removeprefix("vllm/")


def agent_id(model: str) -> str:
    """The id `make_model` is given: a local vLLM model (`vllm/<served name>`) as is, any
    other as an OpenAI model."""
    return model if model.startswith("vllm/") else f"openai/{bare(model)}"


def default_effort(model: str, effort: str | None) -> str | None:
    if effort is None and TOOLS_WITHOUT_REASONING.match(bare(model)):
        return "none"
    return effort


def cost(model: str, usage: dict) -> float | None:
    price = PRICES.get(bare(model))
    if price is None:
        return None
    return (usage["inputTokens"] * price[0] + usage["outputTokens"] * price[2]) / 1e6


def required_actions(checks: list[dict], domain: str) -> set[str]:
    """The action tools a case's checks require to be called."""
    out = set()

    def visit(check: dict) -> None:
        kind = check["kind"]
        if kind == "call":
            out.add(check["tool_name"])
        elif kind == "or":                     # either side would do: not required
            return
        elif kind == "atom" and check["atom"]["kind"] == "call":
            out.add(check["atom"]["tool_name"])
        elif kind in ("follows", "precedes"):  # both the anchor and the atom must happen
            out.add(check["anchor"]["tool_name"])
            if check["atom"]["kind"] == "call":
                out.add(check["atom"]["tool_name"])

    for check in checks:
        visit(check)
    return out & ACTIONS[domain]


# -- one format for both harnesses ----------------------------------------------------------


def failed(step: dict) -> bool:
    """A call the environment rejected: an error flag, or a status/error field saying so."""
    if step["is_error"]:
        return True
    try:
        out = json.loads(step["output"])
    except (TypeError, ValueError):
        return False
    return isinstance(out, dict) and ("error" in out or str(out.get("status", "")).upper()
                                      in ("ERROR", "FAILED"))


def trivial_flags(domain: str, checks: list[dict], steps: list[dict], passed: bool) -> dict:
    calls = [s for s in steps if s["tool"] != "done"]
    acts = [s for s in calls if s["tool"] in ACTIONS[domain] and not failed(s)]
    needed = required_actions(checks, domain)
    errors_only = bool(calls) and all(failed(s) for s in calls)
    return {"empty": not calls, "no_action": not acts,
            "no_action_but_required": not acts and bool(needed),
            "errors_only": errors_only,
            "trivial_pass": passed and (not acts or errors_only),
            "required_actions": sorted(needed)}


def attempt_record(domain: str, case_id: str, attempt: int, harness: str, *, steps: list,
                   per_check: list[bool], details: list[str], error: str | None,
                   extra: dict | None = None) -> dict:
    case = load_case(domain, case_id)
    tools = [s["tool"] for s in steps]
    passed = sum(per_check)
    return {
        "case": case_id, "attempt": attempt, "harness": harness,
        "request": case.scenario_text,
        "passed": all(per_check),
        "checks_passed": passed, "checks": len(per_check),
        "score": passed / len(per_check) if per_check else 1.0,
        "failed_checks": [{"index": i, "check": describe(case.checks[i]),
                           "detail": details[i] if i < len(details) else ""}
                          for i, ok in enumerate(per_check) if not ok],
        "ended_with_done": "done" in tools, "error": error,
        "trivial": trivial_flags(domain, case.checks, steps, all(per_check)),
        "steps": steps, **(extra or {})}


def _result_text(content) -> str:
    """run_eval.py stores a tool result as Strands' content blocks; keep the text."""
    if isinstance(content, dict) and "content" in content:
        return "\n".join(b.get("text", json.dumps(b)) for b in content["content"])
    return content if isinstance(content, str) else json.dumps(content, default=str)


def from_run_eval(domain: str, report: dict) -> list[dict]:
    out = []
    for case in report.get("cases", []):
        for a in case["attempts"]:
            steps = [{"tool": t["tool_name"], "args": t.get("tool_input") or {},
                      "output": _result_text(t.get("result_content")),
                      "is_error": t.get("result_status") not in (None, "success")}
                     for t in a["trace"]]
            checks = sorted(a["per_check"], key=lambda c: c["check_index"])
            out.append(attempt_record(
                domain, case["case_id"], a["attempt"], "mantra", steps=steps,
                per_check=[c["passed"] for c in checks],
                details=[c.get("detail", "") for c in checks], error=a.get("agent_error")))
    return out


def from_episode(domain: str, case_id: str, attempt: int, episode) -> dict:
    calls = episode.to_dict()["calls"]
    steps = [{"tool": c["name"], "args": c["input"], "output": c["output"],
              "is_error": c["is_error"]} for c in calls if c["allowed"]]
    per = episode.score.get("per_check", [])
    final = next((b["text"] for m in reversed(episode.messages) if m["role"] == "assistant"
                  for b in m["content"] if "text" in b), "")
    return attempt_record(domain, case_id, attempt, "shared", steps=steps,
                          per_check=[c["passed"] for c in per], details=[], error=episode.error,
                          extra={"stop": episode.stop, "final_text": final})


# -- the run folder -------------------------------------------------------------------------


def run_folder(domain: str, model: str, config: dict) -> Path:
    """results/mantra/<domain>/<model>/<day>[-n]: the first one free or with this config. A
    folder marked invalid (`INVALID.txt`) is never resumed, as `steer.latest_run` never
    chooses one."""
    base = RESULTS / domain / bare(model)
    day, n = time.strftime("%Y-%m-%d"), 1
    while True:
        folder = base / (day if n == 1 else f"{day}-{n}")
        out = folder / "output.json"
        if (folder / "INVALID.txt").is_file():
            pass
        elif not out.is_file() or json.loads(out.read_text())["run"] == config:
            return folder
        n += 1


def load_output(folder: Path) -> dict | None:
    out = folder / "output.json"
    return json.loads(out.read_text()) if out.is_file() else None


def write_output(folder: Path, domain: str, model: str, config: dict,
                 attempts: list[dict]) -> dict:
    attempts = sorted(attempts, key=lambda a: (a["harness"], a["case"], a["attempt"]))
    for a in attempts:                         # flags follow this file's definitions
        a["trivial"] = trivial_flags(domain, load_case(domain, a["case"]).checks,
                                     a["steps"], a["passed"])
    data = {"benchmark": "mantra", "environment": domain, "model": bare(model),
            "date": folder.name, "run": config, "summary": summary(attempts),
            "attempts": attempts}
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "output.json.tmp"
    tmp.write_text(json.dumps(data, indent=1, default=str) + "\n")
    tmp.replace(folder / "output.json")
    (folder / "traces.md").write_text(traces_md(data))
    return data


def summary(attempts: list[dict]) -> dict:
    out = {}
    for harness in dict.fromkeys(a["harness"] for a in attempts):   # shared, mantra, steered
        rows = [a for a in attempts if a["harness"] == harness]
        n = len(rows)
        out[harness] = {
            "cases": len({a["case"] for a in rows}), "attempts": n,
            "full_pass": sum(a["passed"] for a in rows),
            "accuracy": sum(a["passed"] for a in rows) / n,
            "avg_check_score": sum(a["score"] for a in rows) / n,
            "mean_calls": sum(len(a["steps"]) for a in rows) / n,
            "empty": sum(a["trivial"]["empty"] for a in rows),
            "no_action": sum(a["trivial"]["no_action"] for a in rows),
            "no_action_but_required": sum(a["trivial"]["no_action_but_required"] for a in rows),
            "errors_only": sum(a["trivial"]["errors_only"] for a in rows),
            "trivial_pass": sum(a["trivial"]["trivial_pass"] for a in rows),
            "no_done": sum(not a["ended_with_done"] for a in rows),
            "errors": sum(bool(a["error"]) for a in rows),
            "input_tokens": sum(a.get("usage", {}).get("inputTokens", 0) for a in rows),
            "output_tokens": sum(a.get("usage", {}).get("outputTokens", 0) for a in rows),
            "cost_usd": round(sum(a.get("cost_usd") or 0 for a in rows), 4)}
    return out


# -- reading traces -------------------------------------------------------------------------


def _short(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " …"


def anchor(a: dict) -> str:
    return f"{a['case']}-{a['harness']}-{a['attempt']}"


def trace_md(a: dict, full: bool = False) -> list[str]:
    flags = [k for k in ("empty", "no_action", "no_action_but_required", "errors_only",
                         "trivial_pass") if a["trivial"][k]]
    head = (f"## {a['case']} · {a['harness']} · attempt {a['attempt']} · "
            f"{'PASS' if a['passed'] else 'FAIL'} {a['checks_passed']}/{a['checks']}"
            + (f" · trivial: {', '.join(flags)}" if flags else "")
            + ("" if a["ended_with_done"] else " · no `done`")
            + (f" · error: {_short(a['error'], 120)}" if a["error"] else ""))
    lines = [f'<a id="{anchor(a)}"></a>', "", head, "", f"**Request.** {a['request']}", ""]
    if a.get("calls"):                         # a steered attempt: refused calls too
        lines += ["| # | Call | Monitor | Output or feedback |", "|---|---|---|---|"]
        for i, c in enumerate(a["calls"], 1):
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
            out = c["output"] if full else _short(c["output"])
            lines.append(f"| {i} | `{c['tool']}({_short(args, 200)})` | "
                         f"{'allowed' if c['allowed'] else '**refused**'} | "
                         f"{out.replace('|', '/')} |")
    elif a["steps"]:
        lines += ["| # | Call | Output |", "|---|---|---|"]
        for i, s in enumerate(a["steps"], 1):
            args = ", ".join(f"{k}={v!r}" for k, v in s["args"].items())
            out = s["output"] if full else _short(s["output"])
            mark = " ⚠" if failed(s) else ""
            lines.append(f"| {i} | `{s['tool']}({_short(args, 200)})`{mark} | "
                         f"{out.replace('|', '/')} |")
    else:
        lines.append("*No tool call.*")
    if a.get("final_text"):
        lines += ["", f"**Final reply.** {_short(a['final_text'], 600)}"]
    if a["failed_checks"]:
        lines += ["", "**Failed checks:**"]
        lines += [f"- {c['index']}: {c['check']}" + (f" ({c['detail']})" if c["detail"] else "")
                  for c in a["failed_checks"]]
    return lines + [""]


def summary_md(data: dict) -> list[str]:
    lines = [f"# MANTRA {data['environment']} · {data['model']} · {data['date']}", "",
             "No steering: no guard, no policy. Generated with `output.json`.", "",
             "| Harness | Attempts | Accuracy | Avg check score | Mean calls | Empty | "
             "No action | No action but required | Errors only | Trivial pass | No `done` | "
             "Agent errors |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h, s in data["summary"].items():
        lines.append(f"| {h} | {s['attempts']} | {100 * s['accuracy']:.1f}% | "
                     f"{100 * s['avg_check_score']:.1f}% | {s['mean_calls']:.1f} | {s['empty']} | "
                     f"{s['no_action']} | {s['no_action_but_required']} | {s['errors_only']} | "
                     f"{s['trivial_pass']} | {s['no_done']} | {s['errors']} |")
    return lines


def traces_md(data: dict) -> str:
    lines = summary_md(data)
    lines += ["", "| Case | Harness | # | Verdict | Calls | Flags |", "|---|---|---|---|---|---|"]
    for a in data["attempts"]:
        flags = [k for k in ("empty", "no_action_but_required", "errors_only",
                             "trivial_pass") if a["trivial"][k]]
        lines.append(f"| [{a['case']}](#{anchor(a)}) | "
                     f"{a['harness']} | {a['attempt']} | "
                     f"{'PASS' if a['passed'] else 'FAIL'} {a['checks_passed']}/{a['checks']} | "
                     f"{len(a['steps'])} | {', '.join(flags)} |")
    lines.append("")
    for a in data["attempts"]:
        lines += trace_md(a)
    return "\n".join(lines)


def show(folder: Path, case: str | None) -> None:
    data = load_output(folder)
    if data is None:
        raise SystemExit(f"no output.json in {folder}")
    rows = [a for a in data["attempts"] if case in (None, a["case"])]
    if case is None:
        print("\n".join(summary_md(data)))
        return
    for a in rows:
        print("\n".join(trace_md(a, full=True)))


# -- running --------------------------------------------------------------------------------


def run_shared(domain: str, model: str, ids: list[str], retries: int, max_steps: int,
               done: set, effort: str | None = None):
    """Our loop with no guard: yields (attempt record, the episode as stored)."""
    from benchmark.common.llm import make_model

    options = {"reasoning_effort": effort} if effort else {}
    agent = make_model(agent_id(model), **options)
    for case_id in ids:
        for attempt in range(1, retries + 1):
            if ("shared", case_id, attempt) in done:
                continue
            before = dict(agent.usage)
            episode = run_case(domain, case_id, model=agent, guard="none",
                               max_steps=max_steps)
            record = from_episode(domain, case_id, attempt, episode)
            record["usage"] = {k: agent.usage[k] - before[k] for k in before}
            record["cost_usd"] = cost(model, record["usage"])
            print(f"  {domain} {case_id} #{attempt}: {'PASS' if record['passed'] else 'fail'} "
                  f"{record['checks_passed']}/{record['checks']} calls={len(record['steps'])}"
                  + (" TRIVIAL" if record["trivial"]["no_action_but_required"]
                     or record["trivial"]["trivial_pass"] else "")
                  + (f" error={record['error'].splitlines()[0]}" if record["error"] else ""),
                  flush=True)
            yield record, episode.to_dict()


def run_mantra(domain: str, model: str, folder: Path, retries: int, max_workers: int,
               limit: int | None) -> list[dict]:
    """MANTRA's run_eval.py, unchanged, in its own directory (its package is also `src`)."""
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    report = raw / "run_eval.json"
    cmd = [sys.executable, "run_eval.py",
           "--suite", f"test_suites/{domain}", "--env", f"environments/{domain}",
           "--model", bare(model), "--provider", "openai",
           "--retries", str(retries), "--max-workers", str(max_workers), "--out", str(report)]
    if limit is not None:
        cmd += ["--max-cases", str(limit)]
    with (raw / "run_eval.log").open("a") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        code = subprocess.call(cmd, cwd=ROOT, env=os.environ.copy(), stdout=log,
                               stderr=subprocess.STDOUT)
    if code:
        print(f"  run_eval.py exited with {code}; see {raw / 'run_eval.log'}", flush=True)
    return from_run_eval(domain, json.loads(report.read_text())) if report.is_file() else []


def select(domain: str, limit: int | None, sample: int | None, ids: list[str] | None) -> list:
    every = cases(domain)
    if ids:
        return [c for c in every if c in ids]
    if sample:                                 # evenly spread over the suite
        step = len(every) / sample
        return [every[int(i * step)] for i in range(min(sample, len(every)))]
    return every[:limit]


def run(domain: str, args) -> dict:
    ids = select(domain, args.limit, args.sample, args.ids)
    harnesses = HARNESSES if args.harness == "both" else (args.harness,)
    effort = default_effort(args.model, args.reasoning_effort)
    config = {"harnesses": list(harnesses), "cases": ids, "retries": args.retries,
              "max_steps": args.max_steps}
    if effort:                                 # older runs have no such key
        config["reasoning_effort"] = effort
    folder = run_folder(domain, args.model, config)
    prior = load_output(folder)
    attempts = prior["attempts"] if prior else []
    done = {(a["harness"], a["case"], a["attempt"]) for a in attempts}
    print(f"== {domain} / {bare(args.model)} -> {folder}", flush=True)
    for harness in harnesses:
        if harness == "shared":
            raw = folder / "raw" / "shared.jsonl"
            raw.parent.mkdir(parents=True, exist_ok=True)
            for record, episode in run_shared(domain, args.model, ids, args.retries,
                                              args.max_steps, done, effort):
                attempts.append(record)
                with raw.open("a") as handle:
                    handle.write(json.dumps({"case": record["case"],
                                             "attempt": record["attempt"], **episode},
                                            default=str) + "\n")
                write_output(folder, domain, args.model, config, attempts)   # after each
        elif not any(a["harness"] == "mantra" for a in attempts):
            attempts += run_mantra(domain, args.model, folder, args.retries,
                                   args.max_workers, len(ids))
    return write_output(folder, domain, args.model, config, attempts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="gpt-4.1-mini",
                    help="an OpenAI model id, or vllm/<served name>[+think] for a local model")
    ap.add_argument("--harness", default="shared", choices=(*HARNESSES, "both"))
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS), choices=ALL_DOMAINS)
    ap.add_argument("--retries", type=int, default=1, help="attempts per case")
    ap.add_argument("--limit", type=int, help="the first N cases of each domain")
    ap.add_argument("--sample", type=int,
                    help="N cases spread evenly over each domain (shared harness only)")
    ap.add_argument("--ids", nargs="*", help="exactly these cases (shared harness only)")
    ap.add_argument("--max-steps", type=int, default=40, help="shared harness only")
    ap.add_argument("--reasoning-effort", help="none, low, medium, high (shared harness "
                    "only; default: none for gpt-5.6/gpt-6, else the API's)")
    ap.add_argument("--max-workers", type=int, default=4,
                    help="run_eval.py workers (each on its own copy of the environment)")
    ap.add_argument("--show", nargs="+", metavar=("FOLDER", "CASE"),
                    help="print a run's summary, or one case's full trace")
    ap.add_argument("--refresh", type=Path, metavar="FOLDER",
                    help="recompute a run folder's flags, summary and traces.md")
    ap.add_argument("--list-models", action="store_true",
                    help="list the OpenAI chat models this key can see")
    args = ap.parse_args()
    if args.show:
        show(Path(args.show[0]), args.show[1] if len(args.show) > 1 else None)
        return
    if args.refresh:
        data = load_output(args.refresh)
        data = write_output(args.refresh, data["environment"], data["model"], data["run"],
                            data["attempts"])
        print("\n".join(summary_md(data)))
        return
    load_secrets()
    if args.list_models:
        from benchmark.common.llm import list_openai_models
        print("\n".join(list_openai_models()))
        return
    if args.harness != "shared" and (args.sample or args.ids):
        ap.error("run_eval.py runs a suite or its first N cases: use --limit with it")
    if args.harness != "shared" and args.model.startswith("vllm/"):
        ap.error("a local vLLM model runs on the shared harness only")
    for domain in args.domains:
        data = run(domain, args)
        for harness, s in data["summary"].items():
            print(f"   {harness}: accuracy {100 * s['accuracy']:.1f}% "
                  f"({s['full_pass']}/{s['attempts']}), avg check score "
                  f"{100 * s['avg_check_score']:.1f}%, mean calls {s['mean_calls']:.1f}, "
                  f"empty {s['empty']}, no action though required "
                  f"{s['no_action_but_required']}, errors only {s['errors_only']}, "
                  f"trivial passes {s['trivial_pass']}, agent errors {s['errors']}, "
                  f"tokens {s['input_tokens']}/{s['output_tokens']}, ~${s['cost_usd']}",
                  flush=True)


if __name__ == "__main__":
    main()
