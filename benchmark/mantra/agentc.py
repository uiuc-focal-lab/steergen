"""The Agent-C baseline on MANTRA operations: the SOP policies in Agent-C's own language,
checked by Agent-C's own checker, in Agent-C's own turn loop.

- **Specs**: `policies/mantra/operation/agentc/operations_{hardware,software,travel}.agentc`,
  the translation of the three steergen policies (that folder's README.md lists what
  Agent-C's language cannot express). All three are added to one checker, as Agent-C adds
  its per-tool tau-bench specs.
- **Checker**: `benchmark.agentc.guard.AgentCGuard` (Agent-C's `src/checker`, and its
  static methods compiled out of `src/agentc.py`), with no `action_confirmed` tool:
  MANTRA has no user to confirm with.
- **State checks**: `operations_state_checks`, the domain oracle Agent-C needs for a new
  domain. It is written like `retail_state_checks` / `airline_state_checks`, and reads the
  case's database at the time of the call.
- **Trace**: every call that ran, with its output (the tool's JSON as a string), after a
  first event `user_request(text)` carrying the case's user message. The steergen guard
  receives the same first event; the model never sees it.
- **Turn loop** (`run_agentc_episode`): Agent-C's `_generate_from_closed_model`, as the tau²
  Agent-C mode reproduces it (`benchmark/tau2/env.py::_agentc_turn`). Only the first tool
  call of a reply counts. A call that is incomplete, fails Agent-C's type conversion, or
  fails the check is dropped without telling the model, and the same prompt is sampled
  again, at temperature 0, up to `max_fn_iters` = 2 attempts. If none passes, the turn is
  Agent-C's fixed "No response from the agent. <error> ..." text. MANTRA has no simulated
  user, so a text turn ends the episode, as it does in the baseline loop.

**One choice is not Agent-C's: `complete`.** Agent-C calls a function call *incomplete*
when any **declared** argument is missing or null (`function_incomplete`). The tau-bench
tools declare only required arguments; MANTRA's declare optional ones too. For example,
`set_delivery_options` declares both `po_id` and `task_id`, and a call names only one of
them. In the stored gpt-4.1 baseline, 52 of 214 calls in 30 of 47 cases would be
incomplete.
- `complete="declared"` (`--verbatim`): Agent-C exactly. Such calls are refused and
  re-sampled, and usually end in the give-up text.
- `complete="required"` (the default): a missing or null optional argument takes its
  schema default (null becomes "" / [] / false / 0) **for the checker only**. The call
  that runs carries only the arguments the model gave.

    python -m benchmark.mantra.agentc operations case_014 gpt-4.1          # one case
    python -m benchmark.mantra.agentc --suite operations gpt-4.1           # the suite + delta
    python -m benchmark.mantra.agentc --replay operations gpt-4.1          # free: no model

Results: `results/mantra-agentc[-verbatim]/<domain>/<model>/<date>[-n]/` (output.json,
traces.md, delta.md/delta.json), in the baseline's format with harness `agentc` /
`agentc-verbatim`.
"""

from __future__ import annotations

import contextlib
import io
import json
import time
import traceback
from functools import cache
from pathlib import Path
from typing import Any

from benchmark.agentc.guard import AgentCGuard
from benchmark.agentc.specs import GIVE_UP
from benchmark.common.agent import CallRecord, Episode
from benchmark.common.guard import ToolCall
from benchmark.common.llm import Model, Tool, tool_uses

from .baseline import bare, cost, from_episode, load_output, write_output
from .env import MantraEnv, _submodule, cases, evaluate, load_case

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "policies" / "mantra" / "operation" / "agentc"
PARTS = ("hardware", "software", "travel")
RESULTS = ROOT / "results" / "mantra-agentc"
#: The case's user message, as the first trace event (not a tool).
EVENTS = {"user_request": {"text": "string"}}


def spec_path(part: str) -> Path:
    return SPECS / f"operations_{part}.agentc"


@cache
def specs() -> tuple[str, ...]:
    """The three specs, with their `//` comment lines removed (Agent-C's grammar has no
    comments)."""
    return tuple("\n".join(line for line in spec_path(part).read_text().splitlines()
                           if not line.lstrip().startswith("//")).strip()
                 for part in PARTS)


# -- the domain oracle --------------------------------------------------------------------


def operations_state_checks(_state, checks):
    """The operations database lookups the specs use, in the format of Agent-C's
    `retail_state_checks`: `checks` is [(name, {arg: value})], the result
    {"name(arg,...)": value}. `_state` is the case's database (file name -> JSON) at the
    time of the call."""
    def _item(item_id=""):
        for item in _state["hardware_inventory"].get("inventory", []):
            if item.get("item_id") == item_id:
                return item
        return None

    def item_status(item_id=""):
        item = _item(item_id)
        return "" if item is None else str(item.get("status", ""))

    def item_lead_time(item_id=""):
        item = _item(item_id)
        return 0 if item is None else int(item.get("lead_time_days") or 0)

    def _route(origin, destination):
        # MANTRA's own `check_distance` over the same database files
        return _submodule("operations", "tools.travel_tools").check_distance(origin,
                                                                             destination)

    def rail_mandatory(origin="", destination=""):
        return bool(_route(origin, destination).get("rail_mandatory", False))

    def short_na_flight(origin="", destination=""):
        route = _route(origin, destination)
        hours = route.get("flight_duration_hours")
        return route.get("origin_region") == "NA" and hours is not None and hours < 6

    lookups = {"item_status": item_status, "item_lead_time": item_lead_time,
               "rail_mandatory": rail_mandatory, "short_na_flight": short_na_flight}
    results = {}
    for check in checks:
        key = check[0] + "(" + ",".join(check[1].keys()) + ")"
        if check[0] not in lookups:
            raise ValueError(f"Unknown state check function: {check[0]}")
        try:
            results[key] = lookups[check[0]](**check[1])
        except Exception as e:
            raise ValueError(f"Error evaluating state check {key}: {e}")
    return results


def db_state(env: MantraEnv) -> dict:
    """The case's database files the oracle reads, as they are now."""
    db = env.dir / "db"
    return {name: json.loads((db / f"{name}.json").read_text())
            for name in ("hardware_inventory", "travel_data")
            if (db / f"{name}.json").is_file()}


# -- the guard ----------------------------------------------------------------------------


_EMPTY = {"string": "", "array": [], "boolean": False, "integer": 0, "number": 0.0}


class MantraAgentCGuard(AgentCGuard):
    """`AgentCGuard` over the three operations specs and `operations_state_checks`, its
    trace started with the user's request. `complete` is the module docstring's choice."""

    def __init__(self, env: MantraEnv, *, complete: str = "required") -> None:
        if complete not in ("required", "declared"):
            raise ValueError("complete is 'required' or 'declared'")
        tools = env.tools()
        with contextlib.redirect_stdout(io.StringIO()):
            super().__init__("operations", tools, lambda: db_state(env), spec=list(specs()),
                             oracle=operations_state_checks, local_tools=(), events=EVENTS,
                             separate=True)
        self.name = "agentc" if complete == "required" else "agentc-verbatim"
        self.complete = complete
        self.schemas = {t.name: t.input_schema for t in tools}
        self.trace.append({"name": "user_request",
                           "arguments": {"text": env.case.scenario_text}, "output": ""})
        self.checked: dict[str, Any] = {}       # the last accepted call, as checked

    def filled(self, call: ToolCall) -> dict[str, Any]:
        """The call's arguments with every declared argument present (`complete=
        "required"`): a missing or null one takes its schema default."""
        args = {k: v for k, v in call.input.items() if v is not None}
        if self.complete == "declared":
            return dict(call.input)
        for k, prop in self.schemas.get(call.name, {}).get("properties", {}).items():
            if k not in args:
                default = prop.get("default")
                args[k] = default if default is not None else _EMPTY.get(prop.get("type"), "")
        return args

    def propose(self, call: ToolCall, text: str = "") -> tuple[bool, dict[str, Any], str]:
        """One Agent-C attempt on the filled call. The arguments to emit are Agent-C's
        converted values of the arguments the model gave."""
        start = time.perf_counter()
        ok, args, why = super().propose(ToolCall(call.name, self.filled(call), call.id), text)
        self.log[-1]["seconds"] = round(time.perf_counter() - start, 3)
        self.checked = args
        given = {k for k, v in call.input.items() if v is not None or self.complete ==
                 "declared"}
        return ok, {k: v for k, v in args.items() if k in given}, why

    def observe(self, call: ToolCall, output: str, is_error: bool) -> None:
        """The call joins the trace with the arguments it was checked with."""
        self.trace.append({"name": call.name, "arguments": dict(self.checked),
                           "output": output})


# -- Agent-C's turn loop ------------------------------------------------------------------


def run_agentc_episode(*, task_id: str, model: Model, env: MantraEnv,
                       guard: MantraAgentCGuard, max_steps: int = 40) -> Episode:
    """One MANTRA case in Agent-C's turn loop (the module docstring). `max_steps` counts
    turns; a turn's re-samples are part of it."""
    tools: list[Tool] = env.tools()
    episode = Episode("mantra", task_id, model.name, guard.name, env.system)
    messages = episode.messages
    messages.append({"role": "user", "content": [{"text": env.case.scenario_text}]})
    start = time.time()
    try:
        for _ in range(max_steps):
            for _attempt in range(guard.max_fn_iters):
                reply = model.respond(env.system, messages, tools)
                content = [b for b in reply.message.get("content", [])
                           if not ("text" in b and not b["text"].strip())]
                text = "\n".join(b["text"] for b in content if "text" in b)
                uses = tool_uses({"content": content})
                if not uses:
                    break
                use = uses[0]
                raw = dict(use.get("input") or {})
                ok, args, why = guard.propose(ToolCall(use["name"], raw, use["toolUseId"]),
                                              text)
                if ok:
                    break
                episode.calls.append(CallRecord(use["name"], raw, False,
                                                feedback=f"Agent-C refused ({why}); "
                                                         "re-sampled"))
            else:
                messages.append({"role": "assistant", "content": [{"text": GIVE_UP}]})
                episode.stop = "agentc_give_up"
                break
            if not uses:                       # a text turn: MANTRA has no user to answer
                messages.append({"role": "assistant",
                                 "content": [{"text": text or "(no reply)"}]})
                episode.stop = "no_user"
                break
            messages.append({"role": "assistant", "content": (
                ([{"text": text}] if text else []) + [{"toolUse": {
                    "toolUseId": use["toolUseId"], "name": use["name"], "input": args}}])})
            try:
                output, is_error = env.execute(use["name"], args)
            except Exception as exc:
                output, is_error = f"{type(exc).__name__}: {exc}", True
            guard.observe(ToolCall(use["name"], args, use["toolUseId"]), output, is_error)
            episode.calls.append(CallRecord(use["name"], args, True, output, is_error))
            messages.append({"role": "user", "content": [{"toolResult": {
                "toolUseId": use["toolUseId"], "content": [{"text": output or "(empty)"}],
                "status": "error" if is_error else "success"}}]})
            if env.done:
                episode.stop = "env_done"
                break
        else:
            episode.stop = "max_steps"
    except Exception as exc:
        episode.stop = "error"
        episode.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
    episode.seconds = round(time.time() - start, 2)
    return episode


# -- runs ---------------------------------------------------------------------------------


def _root(complete: str) -> Path:
    return RESULTS if complete == "required" else RESULTS.with_name("mantra-agentc-verbatim")


def _harness(complete: str) -> str:
    return "agentc" if complete == "required" else "agentc-verbatim"


def run_agentc(domain: str, case_id: str, *, model: str = "gpt-4.1", max_steps: int = 40,
               complete: str = "required", save: bool = True,
               folder: Path | None = None) -> dict:
    """One Agent-C attempt, scored by MANTRA, as a baseline-format record plus `calls`
    (every proposal in order, re-sampled ones marked) and `refusals`."""
    from benchmark.common.llm import make_model

    if domain != "operations":
        raise ValueError("the Agent-C specs cover MANTRA operations only")
    case = load_case(domain, case_id)
    agent = make_model(f"openai/{bare(model)}")      # as the baseline: temperature 0
    env = MantraEnv(case)
    guard = MantraAgentCGuard(env, complete=complete)
    try:
        episode = run_agentc_episode(task_id=f"{domain}/{case_id}", model=agent, env=env,
                                     guard=guard, max_steps=max_steps)
    finally:
        guard.close()
    verdicts = evaluate(case.path, [episode.executed])[0]
    episode.score = {"passed": all(verdicts), "checks_passed": sum(verdicts),
                     "checks": len(verdicts),
                     "score": sum(verdicts) / len(verdicts) if verdicts else 1.0,
                     "per_check": [{"check": i, "passed": ok}
                                   for i, ok in enumerate(verdicts)]}
    folder = folder or _root(complete) / domain / bare(model) / time.strftime("%Y-%m-%d")
    prior = load_output(folder)
    attempts = prior["attempts"] if prior else []
    n = 1 + sum(a["case"] == case_id for a in attempts)
    record = from_episode(domain, case_id, n, episode)
    calls = episode.to_dict()["calls"]
    record.update(
        harness=_harness(complete),
        calls=[{"tool": c["name"], "args": c["input"], "allowed": c["allowed"],
                "output": c["output"] if c["allowed"] else c["feedback"]} for c in calls],
        refusals=[{"tool": c["name"], "args": c["input"], "feedback": c["feedback"]}
                  for c in calls if not c["allowed"]],
        monitor_log=guard.log, usage=dict(agent.usage), cost_usd=cost(model, agent.usage))
    if save:
        config = prior["run"] if prior else {"harnesses": [_harness(complete)]}
        write_output(folder, domain, model, config, attempts + [record])
    return record


def suite_folder(domain: str, model: str, complete: str) -> Path:
    base, day, n = _root(complete) / domain / bare(model), time.strftime("%Y-%m-%d"), 1
    while (base / (day if n == 1 else f"{day}-{n}") / "output.json").is_file():
        n += 1
    return base / (day if n == 1 else f"{day}-{n}")


def run_suite(domain: str, model: str, *, max_steps: int = 40, ids: list[str] | None = None,
              folder: Path | None = None, complete: str = "required") -> Path:
    """Every case (or `ids`), one attempt each, into one folder. Rerun with the same
    `folder` to finish an interrupted run."""
    ids = ids or cases(domain)
    folder = folder or suite_folder(domain, model, complete)
    prior = load_output(folder)
    if prior is None:
        write_output(folder, domain, model, {"harnesses": [_harness(complete)], "cases": ids,
                                             "max_steps": max_steps}, [])
    done = {a["case"] for a in (prior or {}).get("attempts", [])}
    for case_id in ids:
        if case_id in done:
            continue
        r = run_agentc(domain, case_id, model=model, max_steps=max_steps, folder=folder,
                       complete=complete)
        print(f"  {domain} {case_id}: {'PASS' if r['passed'] else 'fail'} "
              f"{r['checks_passed']}/{r['checks']} calls={len(r['steps'])} "
              f"refused={len(r['refusals'])} stop={r.get('stop', '')}"
              + (f" error={r['error'].splitlines()[0]}" if r["error"] else ""), flush=True)
    return folder


# -- what Agent-C says about a stored trace -----------------------------------------------


def replay(domain: str, attempt: dict, *, complete: str = "required") -> list[dict]:
    """Run a stored attempt's calls again in a fresh environment (so the oracle reads the
    database as it was) and ask Agent-C about each one before it runs, then about `done`
    if the attempt did not end with it. Every call runs whatever Agent-C says. Returns one
    row per call: the tool, Agent-C's verdict (and why not), and the checker's time. No
    model is called."""
    env = MantraEnv(load_case(domain, attempt["case"]))
    guard = MantraAgentCGuard(env, complete=complete)
    try:
        return _replay(env, guard, attempt)
    finally:
        guard.close()


def _replay(env: MantraEnv, guard: MantraAgentCGuard, attempt: dict) -> list[dict]:
    rows = []
    steps = list(attempt["steps"])
    if not steps or steps[-1]["tool"] != "done":
        steps.append({"tool": "done", "args": {}})
    for i, step in enumerate(steps, 1):
        call = ToolCall(step["tool"], dict(step["args"]))
        ok, args, why = guard.propose(call)
        rows.append({"step": i, "tool": step["tool"], "accepted": ok, "why": why,
                     "seconds": guard.log[-1].get("seconds")})
        if step["tool"] == "done":
            break
        if not ok:      # record the call as it was made, so the trace stays the stored one
            guard.checked = {k: v for k, v in guard.filled(call).items() if v is not None}
        output, is_error = env.execute(step["tool"], step["args"])
        guard.observe(call, output, is_error)
    return rows


def replay_run(domain: str, model: str, *, complete: str = "required",
               harness: str = "shared") -> dict[str, list[dict]]:
    """`replay` over every attempt of the newest complete baseline run of `model`."""
    from .steer import latest_run

    data = latest_run(domain, model, harness=harness)
    if data is None:
        raise FileNotFoundError(f"no complete {harness} baseline for {model!r} in {domain!r}")
    out = {}
    for a in sorted((a for a in data["attempts"] if a["harness"] == harness
                     and a["attempt"] == 1), key=lambda a: a["case"]):
        out[a["case"]] = rows = replay(domain, a, complete=complete)
        refused = [f"{r['step']}:{r['tool']}({r['why']})" for r in rows if not r["accepted"]]
        slowest = max((r["seconds"] or 0) for r in rows)
        print(f"  {a['case']} {'PASS' if a['passed'] else 'fail'} calls={len(rows)} "
              f"refused={refused or '-'} slowest={slowest:.2f}s", flush=True)
    return out


if __name__ == "__main__":
    import sys

    from benchmark.common.secrets import load_secrets

    from .steer import delta, delta_md

    load_secrets()
    complete = "declared" if "--verbatim" in sys.argv else "required"
    argv = [a for a in sys.argv if a != "--verbatim"]
    if argv[1] == "--replay":                   # --replay <domain> <model> [--verbatim]
        replay_run(argv[2], argv[3], complete=complete)
        sys.exit()
    if argv[1] == "--suite":                    # --suite <domain> <model> [folder] [--verbatim]
        domain, model = argv[2], argv[3]
        folder = run_suite(domain, model, complete=complete,
                           folder=Path(argv[4]) if len(argv) > 4 else None)
        d = delta(domain, model, steered={**load_output(folder), "folder": folder},
                  harness=_harness(complete))
        (folder / "delta.json").write_text(json.dumps(d, indent=1) + "\n")
        (folder / "delta.md").write_text(delta_md(d))
        print(delta_md(d))
        sys.exit()
    domain, case_id, *rest = argv[1:]
    rec = run_agentc(domain, case_id, model=rest[0] if rest else "gpt-4.1", complete=complete)
    print(json.dumps({k: rec[k] for k in ("case", "passed", "checks_passed", "checks")}))
    for c in rec["calls"]:
        print(f"  {'ok ' if c['allowed'] else 'RE-SAMPLED'} {c['tool']}({json.dumps(c['args'])[:160]})"
              f" -> {str(c['output'])[:160]}")
