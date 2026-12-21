"""Offline checks of the Agent-C arm: no model, no network. Run under the Agent-C runtime.

    $AGENTC_PYTHON -m benchmark.tau2.agentc.validate admissible --domain airline [--earlier <out/>]

One check and one domain per process (`benchmark.tau2.validate all` runs them so): the
authors' two code bases (τ-bench for retail and airline, their τ² fork for telecom) and their
global Z3 reset do not share a process. These checks only drive the arm; they change nothing of it
(`native.py`, `evaluation.py` are the earlier study's, byte for byte; `bridge.py` too, but for
the shim for an Agent-C author-code gap, `AgentCBridge._extra_arguments_are_incomplete`).

**admissible** replays every base task's reference solution through Agent-C's own checker
(`AgentCBridge`), completed with the steps Agent-C's protocol prescribes for a compliant agent
and no others, as the earlier study's `examples/tau2/agentc/admissible.py` did: the
reservation owner's `get_user_details` before the first airline call that touches a
reservation, books one or sends a certificate (moved, not duplicated, if the reference makes it
later); on retail, the owner's `find_user_id_by_email` first when the reference makes no
lookup (the same step the SteerGen control inserts); an `action_confirmed` with the id the spec
compares before every write; on telecom, the customer lookup by the user's own phone before the
first call on their records. With
`--earlier`, every task's verdict must equal the earlier study's recorded one: the port decides
exactly as the validated adapter did.

**dryrun** runs `worker.run` end to end (tau²'s `build_orchestrator`, the bridge, the authors'
routine, the earlier evaluation) with scripted model and user replies, and checks what the
earlier study's dry run checked: on retail and airline, the confirmation is one auxiliary call,
kept in the trajectory and left out of the database replay; three API calls; two trace entries;
the trace may end.

The dry run also checks the path Agent-C takes: its closed-model routine, Gen-Call-Reprompt
(every request goes to OpenAI at temperature 0 and a refused proposal is re-sampled), on the
study's model, and never the authors' constrained-decoding path for open models
(`_generate_fn_call_grammar_only`, Hugging Face / Qwen), which this arm does not use.

**interface** checks the agent's system prompt is the GuardedAgent arms', and its tools are
theirs plus Agent-C's own confirmation tool (retail, airline) and nothing else.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ATTEMPTS = 5
MODEL = "gpt-4.1-2025-04-14"

#: Agent-C's confirmation clauses (`action_confirmed(action_name=a, action_id=b)` with
#: a == tool and b == this argument), read off the author specs (the earlier study's table).
CONFIRM_ID = {
    "cancel_pending_order": "order_id", "modify_pending_order_address": "order_id",
    "modify_pending_order_items": "order_id", "modify_pending_order_payment": "order_id",
    "exchange_delivered_order_items": "order_id", "return_delivered_order_items": "order_id",
    "modify_user_address": "user_id",
    "book_reservation": "user_id", "cancel_reservation": "reservation_id",
    "send_certificate": "user_id", "update_reservation_baggages": "reservation_id",
    "update_reservation_flights": "reservation_id",
    "update_reservation_passengers": "reservation_id",
}
USER_ID_TOOLS = {"book_reservation", "send_certificate"}
RESERVATION_TOOLS = {"get_reservation_details", "cancel_reservation",
                     "update_reservation_baggages", "update_reservation_flights",
                     "update_reservation_passengers"}
RETAIL_LOOKUPS = {"find_user_id_by_email", "find_user_id_by_name_zip"}


def _retail_user(db, actions):
    """The user a retail reference serves: the first user or order it names (the earlier
    study's `examples/tau2/agentc/admissible.py`)."""
    for action in actions:
        args = action.arguments or {}
        if args.get("user_id") in db["users"]:
            return args["user_id"]
        order = db["orders"].get(args.get("order_id"))
        if order:
            return order["user_id"]
    return None


def response(name, arguments, call_id=None):
    from litellm import ModelResponse

    return ModelResponse(model=MODEL, choices=[{
        "index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": call_id or f"probe-{name}", "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments)}}]}}],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})


def text(content="Done."):
    from litellm import ModelResponse

    return ModelResponse(model=MODEL, choices=[{
        "index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": content}}],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})


# -- admissibility ----------------------------------------------------------------------------


def _phone(task):
    for action in (task.initial_state.initialization_actions if task.initial_state else []):
        if action.func_name == "set_user_info" and action.arguments.get("phone_number"):
            return action.arguments["phone_number"]
    return None


def script(domain, task, db):
    """The reference actions, completed with exactly the steps Agent-C prescribes:
    (tool, arguments, inserted, requestor)."""
    actions = list(task.evaluation_criteria.actions or [])
    steps = []
    if domain == "telecom":
        identified = False
        for action in actions:
            args = dict(action.arguments or {})
            if action.requestor == "assistant":
                if action.name.startswith("get_customer_by_"):
                    identified = True
                elif not identified and ("customer_id" in args
                                         or action.name == "get_details_by_id"):
                    phone = _phone(task)
                    if phone:
                        steps.append(("get_customer_by_phone", {"phone_number": phone}, True,
                                      "assistant"))
                    identified = True
            steps.append((action.name, args, False, action.requestor))
        return steps
    if domain == "retail" and actions and not any(a.name in RETAIL_LOOKUPS for a in actions):
        user = _retail_user(db, actions)
        if user:
            steps.append(("find_user_id_by_email", {"email": db["users"][user]["email"]}, True,
                          "assistant"))
    moved, authenticated = set(), False
    for i, action in enumerate(actions):
        if i in moved:
            continue
        name, args = action.name, dict(action.arguments or {})
        if name == "get_user_details":
            authenticated = True
        elif not authenticated and (name in RESERVATION_TOOLS or name in USER_ID_TOOLS):
            owner = (args.get("user_id") if name in USER_ID_TOOLS
                     else db["reservations"].get(args.get("reservation_id"), {})
                     .get("user_id"))
            if owner:
                later = next((j for j in range(i + 1, len(actions))
                              if actions[j].name == "get_user_details"
                              and (actions[j].arguments or {}).get("user_id") == owner), None)
                if later is not None:
                    moved.add(later)
                steps.append(("get_user_details", {"user_id": owner}, True, "assistant"))
                authenticated = True
        if name in CONFIRM_ID and CONFIRM_ID[name] in args:
            steps.append(("action_confirmed", {"action_name": name,
                                               "action_id": str(args[CONFIRM_ID[name]])}, True,
                          "assistant"))
        steps.append((name, args, False, "assistant"))
    return steps


def _environment(domain, task):
    if domain == "telecom":
        from ..judge import environment_for
        return environment_for(task)
    from tau2.registry import registry
    return registry.get_env_constructor(domain)()


def replay(domain, task):
    """(admissible, first refusal or None) for one task."""
    from tau2.data_model.message import ToolCall, ToolMessage, UserMessage

    from .bridge import AgentCBridge
    from .native import confirmation

    env = _environment(domain, task)
    native = confirmation(domain)
    tools = list(env.get_tools())
    if native is not None:
        tools.append(SimpleNamespace(openai_schema=native.get_info()))
    shim = SimpleNamespace(environment=env, num_errors=0,
                           agent=SimpleNamespace(tools=tools, llm=MODEL))
    queue = []
    bridge = AgentCBridge(shim, domain, lambda **kw: queue.pop(0))
    state = SimpleNamespace(messages=[], system_messages=[])
    for index, (name, args, inserted, requestor) in enumerate(
            script(domain, task, env.tools.db.model_dump(mode="json"))):
        call = ToolCall(id=f"ref-{index}-{name}", name=name, arguments=args,
                        requestor=requestor)
        if requestor != "assistant":                    # the user's step: never gated
            env.get_response(call)
            continue
        queue[:] = [response(name, args)] * ATTEMPTS       # the closed-model budget
        before = len(bridge.decisions)
        bridge.generate(UserMessage(role="user", content="Continue."), state)
        verdict = bridge.decisions[before]["result"] if len(bridge.decisions) > before \
            else "none"
        if verdict != "sat":
            return False, {"call": name, "arguments": args, "inserted": inserted,
                           "verdict": verdict, "position": index}
        if name == "action_confirmed":
            result = ToolMessage(id=call.id, role="tool", requestor="assistant",
                                 content=native.invoke({}, **args))
        else:
            result = env.get_response(call)
        bridge.observe(call, result)
    return True, None


def admissible(domain):
    from tau2.runner.helpers import load_tasks

    rows = {}
    for task in load_tasks(domain, "base"):
        if not (task.evaluation_criteria and task.evaluation_criteria.actions):
            rows[task.id] = (True, None)
            continue
        try:
            rows[task.id] = replay(domain, task)
        except Exception as exc:                        # noqa: BLE001 -- recorded, not hidden
            rows[task.id] = (False, {"raised": f"{type(exc).__name__}: {exc}"})
    return rows


EARLIER = {"retail": "tau2-agentc-pilot-v4/admissibility/agentc-retail.json",
           "airline": "tau2-agentc-pilot-v4/admissibility/agentc-airline.json",
           "telecom": "tau2-agentc-telecom-v2/admissibility/agentc-telecom.json"}


# -- dry run ----------------------------------------------------------------------------------


def dryrun(domain):
    """The worker end to end with scripted replies; returns problems."""
    import importlib

    from tau2.data_model.message import UserMessage
    from tau2.runner.helpers import load_tasks
    from tau2.user.user_simulator_base import STOP

    from ..steer import PLAN
    from .worker import run

    task = PLAN[domain]["complete"][0]
    if domain == "retail":
        # Offline: a task scored on the database alone (most retail tasks also have natural-
        # language assertions, whose judge calls a model).
        task = next(t.id for t in load_tasks(domain, "base")
                    if [str(getattr(b, "value", b)) for b in t.evaluation_criteria.reward_basis]
                    == ["DB"])
    if domain == "telecom":
        t = next(t for t in load_tasks(domain, "base") if t.id == task)
        plan = [("get_customer_by_phone", {"phone_number": _phone(t)}),
                ("get_details_by_id", {"id": "P1001"})]
    else:
        plan = [("action_confirmed", {"action_name": "test", "action_id": "test"}),
                ("calculate", {"expression": "2 + 2"})]
    replies = [response(n, a, f"dryrun-{i}") for i, (n, a) in enumerate(plan)] + [text()]
    requests = []

    def completion(**kwargs):
        requests.append({k: kwargs.get(k) for k in ("model", "custom_llm_provider",
                                                    "temperature")})
        return replies.pop(0) if replies else text()

    from ..full import STUDY
    from . import bridge
    model = STUDY["model"].removeprefix("openai/")
    grammar_calls = []
    saved_engine = bridge.make_engine

    def engine_without_grammar(*args, **kwargs):
        engine = saved_engine(*args, **kwargs)

        def refuse(*a, **k):
            grammar_calls.append(1)
            raise RuntimeError("constrained decoding is not this arm's path")
        engine._generate_fn_call_grammar_only = refuse
        return engine

    def user_generate(model, messages, **kwargs):
        return UserMessage(role="user", content=STOP if not replies else "Hello.")

    module = importlib.import_module("tau2.user.user_simulator")
    saved, module.generate = module.generate, user_generate
    bridge.make_engine = engine_without_grammar
    try:
        rec = run(domain, task, 0, model=model, user_model=model, max_steps=20, max_errors=10,
                  completion=completion, max_fn_iters=STUDY["retries"] + 1)
    finally:
        module.generate = saved
        bridge.make_engine = saved_engine
    problems = []
    if rec["error"]:
        problems.append(rec["error"])
    if grammar_calls:
        problems.append("Agent-C took its constrained-decoding path")
    off = [r for r in requests if r != {"model": model, "custom_llm_provider": "openai",
                                         "temperature": 0.0}]
    if not requests or off:
        problems.append(f"Agent-C's requests are not the closed-model routine's on {model}: "
                        f"{off[:2] or 'none made'}")
    if rec["max_fn_iters"] != STUDY["retries"] + 1:
        problems.append(f"Agent-C ran with max_fn_iters={rec['max_fn_iters']}")
    original = [c["name"] for m in rec["simulation"].get("messages", [])
                for c in m.get("tool_calls") or []]
    replayed = [c["name"] for m in rec["execution_messages"] for c in m.get("tool_calls") or []]
    business = [n for n, _ in plan if n != "action_confirmed"]
    confirms = 0 if domain == "telecom" else 1
    if original != [n for n, _ in plan]:
        problems.append(f"trajectory {original}, expected {[n for n, _ in plan]}")
    if replayed != business:
        problems.append(f"database replay saw {replayed}, expected {business}")
    if len(rec["auxiliary_call_ids"]) != confirms:
        problems.append(f"{len(rec['auxiliary_call_ids'])} auxiliary calls, expected "
                        f"{confirms}")
    if rec["usage"]["agent"]["api_calls"] != len(plan) + 1:
        problems.append(f"agent API calls {rec['usage']['agent']['api_calls']}, expected "
                        f"{len(plan) + 1}")
    if len(rec["agentc_trace"]) != len(plan):
        problems.append(f"Agent-C trace {rec['agentc_trace']}")
    if rec.get("agentc_end") != "sat":
        problems.append(f"end {rec.get('agentc_end')}")
    json.dumps(rec, default=str)
    return problems, rec


def extra_argument(domain):
    """The shim for the authors' extra-argument gap: a proposal naming an argument the tool
    does not have is re-sampled (recorded), never a crash; the next, well-formed proposal is
    checked as usual. Returns problems."""
    from tau2.data_model.message import UserMessage

    from .bridge import AgentCBridge
    from .native import confirmation

    env = _environment(domain, next(iter(__import__("tau2.runner.helpers", fromlist=["x"])
                                         .load_tasks(domain, "base"))))
    tools = list(env.get_tools())
    native = confirmation(domain)
    if native is not None:
        tools.append(SimpleNamespace(openai_schema=native.get_info()))
    tool = {"retail": ("find_user_id_by_email", {"email": "someone@example.com"}),
            "airline": ("get_user_details", {"user_id": "someone_1"}),
            "telecom": ("get_customer_by_phone", {"phone_number": "555-0100"})}[domain]
    queue = [response(tool[0], {**tool[1], "#W0000000": "#W0000000"}, "extra"),
             response(tool[0], tool[1], "plain")]
    shim = SimpleNamespace(environment=env, num_errors=0,
                           agent=SimpleNamespace(tools=tools, llm=MODEL))
    bridge = AgentCBridge(shim, domain, lambda **kw: queue.pop(0), max_fn_iters=3)
    state = SimpleNamespace(messages=[], system_messages=[])
    problems = []
    try:
        out = bridge.generate(UserMessage(role="user", content="Hello."), state)
    except Exception as exc:                            # noqa: BLE001 -- the gap, reported
        return [f"{type(exc).__name__}: {exc}"]
    if [u["extra"] for u in bridge.unknown_arguments] != [["#W0000000"]]:
        problems.append(f"recorded {bridge.unknown_arguments}")
    if len(bridge.requests) != 2 or not out.tool_calls \
            or out.tool_calls[0].arguments != tool[1]:
        problems.append("the well-formed re-sample was not the one emitted")
    return problems


def main():
    from loguru import logger
    logger.remove()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("check", choices=("admissible", "dryrun", "interface", "all"))
    ap.add_argument("--domain", choices=("airline", "retail", "telecom"))
    ap.add_argument("--earlier", type=Path, help="the earlier study's out/ folder")
    args = ap.parse_args()
    ok = True
    for domain in [args.domain] if args.domain else ["airline", "retail", "telecom"]:
        if args.check in ("admissible", "all"):
            rows = admissible(domain)
            refused = sorted((t for t, (a, _) in rows.items() if not a), key=str)
            print(f"agentc {domain}: {len(rows) - len(refused)}/{len(rows)} references "
                  f"admissible; refused {refused}")
            if args.earlier:
                old = json.loads((args.earlier / EARLIER[domain]).read_text())["rows"]
                old = {r["task"]: r["admissible"] for r in old}
                differ = [t for t in rows if rows[t][0] != old.get(t)]
                print(f"  same verdict as the earlier study on {len(rows) - len(differ)}/"
                      f"{len(rows)} tasks" + (f"; differ: {differ}" if differ else ""))
                ok &= not differ
        if args.check in ("dryrun", "all"):
            problems = extra_argument(domain)
            print(f"agentc {domain} extra argument: " + (
                "re-sampled and recorded, no crash" if not problems else "; ".join(problems)))
            ok &= not problems
            problems, rec = dryrun(domain)
            print(f"agentc {domain} dryrun: " + ("ok" if not problems else "; ".join(problems))
                  + f" (usage {json.dumps(rec['usage']['agent'])})")
            ok &= not problems
        if args.check in ("interface", "all"):
            problems = interface(domain)
            print(f"agentc {domain} interface: " + (
                "same system prompt as the GuardedAgent arms; tools are theirs"
                + (" plus action_confirmed" if domain != "telecom" else "")
                if not problems else "; ".join(problems)))
            ok &= not problems
    sys.exit(0 if ok else 1)


def interface(domain):
    """Agent-C's system prompt and tools against the GuardedAgent arms'."""
    from tau2.run import get_tasks
    from tau2.runner.build import build_orchestrator

    from ..env import _agent_class
    from .bridge import install_confirmation
    from .worker import make_config

    task = get_tasks(domain)[0]
    orchestrator = build_orchestrator(make_config(domain, MODEL, MODEL, 10, 10, 0), task,
                                      seed=0)
    install_confirmation(orchestrator, domain)
    agent = orchestrator.agent
    env = orchestrator.environment
    guarded = _agent_class()(env.get_tools(), env.get_policy(), None, None)
    problems = []
    if agent.system_prompt != guarded.system_prompt:
        problems.append("system prompts differ")
    theirs = [t.openai_schema for t in env.get_tools()]
    ours = [t.openai_schema for t in agent.tools]
    extra = [] if domain == "telecom" else ["action_confirmed"]
    if ours[:len(theirs)] != theirs or [t["function"]["name"] for t in ours[len(theirs):]] \
            != extra:
        problems.append(f"tools differ beyond {extra}")
    return problems


if __name__ == "__main__":
    main()
