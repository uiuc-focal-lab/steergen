"""SOPBench through the shared loop: its task setup, tools, users and evaluator.

What is SOPBench's and reused as is (checkout at `data/SOPBench`, package `env`):
- `env.task.task_initializer`: the domain system over the task's initial database, the
  assistant instructions (role, principles, and the verbalized constraints) and the tool
  list, exactly as `run_simulation.py` builds them. The defaults match its CLI defaults:
  `--env_mode prompt --default_constraint_option full --constraint_descr_format structured
  --tool_list full`, no scaffold, no shuffling;
- tool execution on the domain system, with swarm's result convention for what the agent
  sees (a tuple result shows its second element, the value is `str()`-ed, an exception
  becomes `"<Type>: <message>"`), plus the `exit_conversation` tool that ends the episode.
  The evaluator gets the raw `(ok, value)` result, as in SOPBench's logs; given only the
  value, it could never see a tuple-returning goal action succeed;
- the users: without a user model, SOPBench's fixed reply ("Here is all the information I
  can provide: ..."); with one, an LLM user on SOPBench's user instructions, which opens
  the conversation after the assistant's "Hi, how can I assist you today?";
- scoring with `env.evaluator.evaluator_function_directed_graph`, on the calls that ran and
  the final database, as `run_evaluation.py` does.

Two differences from SOPBench's own runner. SOPBench's evaluator reads only the first
tool call of a message, but here every call that ran is scored, since Claude may issue
several at once. And a call the guard refuses never runs, so it is not scored.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from benchmark.common.agent import Episode, FixedUser, LLMUser, run_episode
from benchmark.common.guard import Guard, NoGuard
from benchmark.common.llm import Model, Tool, make_model
from benchmark.common.view import Item

ROOT = Path(__file__).resolve().parents[2] / "data" / "SOPBench"
DOMAINS = ("bank", "dmv", "healthcare", "hotel", "library", "online_market", "university")
EXIT = "exit_conversation"
EXIT_TOOL = Tool(EXIT, "Signals that the conversation should end.\n\nCall this function "
                 "when the requested task is completed or the conversation can not be "
                 "continued. It takes no parameters and returns None.",
                 {"type": "object", "properties": {}, "required": []})
OPTIONS = {"mode": "prompt", "constraint_option": "full", "descr_format": "structured"}


def _import_sopbench() -> None:
    if not ROOT.is_dir():
        raise FileNotFoundError(
            f"SOPBench is not at {ROOT}; clone it with\n"
            "  git clone https://github.com/Leezekun/SOPBench data/SOPBench")
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))            # its package is `env`; no clash with `src`


@cache
def _defaults(domain: str):
    _import_sopbench()
    from env.task import task_default_dep_full
    with contextlib.redirect_stdout(io.StringIO()):
        return task_default_dep_full(domain, OPTIONS["constraint_option"],
                                     OPTIONS["descr_format"], dependency_verb_dep_orig=True)


@cache
def tasks(domain: str) -> list[dict]:
    """Every task of a domain, in `run_simulation.py`'s order, with `user_goal` set."""
    _import_sopbench()
    data = json.loads((ROOT / "data" / f"{domain}_tasks.json").read_text())
    out = []
    for goal, group in data.items():
        for task in group:
            task = copy.deepcopy(task)
            task["user_goal"] = goal
            out.append(task)
    return out


@dataclass
class SOPTask:
    domain: str
    index: int
    task: dict

    @property
    def goal(self) -> str:
        return self.task["user_goal"]

    @property
    def should_succeed(self) -> bool:
        return self.task["action_should_succeed"]


def load_task(domain: str, index: int) -> SOPTask:
    return SOPTask(domain, index, tasks(domain)[index])


class SOPBenchEnv:
    """The task's domain system, its instructions and tools."""

    def __init__(self, task: SOPTask) -> None:
        _import_sopbench()
        from env.task import task_initializer
        dep_innate_full, default_dep_full, default_dep_full_descr = _defaults(task.domain)
        with contextlib.redirect_stdout(io.StringIO()):
            system, user_info, assistant_info, _ = task_initializer(
                task.domain, task.task, dep_innate_full, default_dep_full,
                default_dep_full_descr, None, OPTIONS["mode"], False, OPTIONS["descr_format"])
        self.task, self.system, self.user_info = task, system, user_info
        self.instructions = assistant_info["instructions"]
        self._tools = [Tool(f["function"]["name"], f["function"].get("description", ""),
                            f["function"].get("parameters") or {"type": "object",
                                                                "properties": {}})
                       for f in assistant_info["tools"]] + [EXIT_TOOL]
        self.done = False
        #: (tool, arguments, raw result) of every call that ran: the raw `(ok, value)`
        #: tuple is what the evaluator reads to decide whether the goal action succeeded
        self.results: list[tuple[str, dict, Any]] = []

    def tools(self) -> list[Tool]:
        return self._tools

    def database(self) -> dict:
        return self.system.evaluation_get_database()

    def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        if name == EXIT:
            self.done = True
            return "None", False
        func = getattr(self.system, name, None)
        if func is None or name not in {t.name for t in self._tools}:
            return f"Error: Tool {name} not found.", True
        try:
            raw = func(**arguments)
        except Exception as exc:
            text = f"{exc.__class__.__name__}: {exc}"
            self.results.append((name, arguments, text))
            return text, True
        self.results.append((name, arguments, raw))
        return str(raw[1] if isinstance(raw, tuple) else raw), False

    def default_user_message(self) -> str:
        return ("Here is all the information I can provide:\n"
                + json.dumps(self.user_info["known"], indent=4)
                + "\n\nIf you have completed my request or cannot assist me with this "
                f"request, please use the `{EXIT}` action to end our conversation. ")


def score(task: SOPTask, episode: Episode, final_database: dict,
          results: list[tuple[str, dict, Any]]) -> dict:
    """SOPBench's verdict: `evaluator_function_directed_graph` over the calls that ran, with
    their raw results (see `SOPBenchEnv.results`)."""
    _import_sopbench()
    from env.evaluator import evaluator_function_directed_graph

    calls = [{"tool_name": name, "arguments": args, "content": raw}
             for name, args, raw in results]
    log = [{"sender": m["role"]} for m in episode.messages] + [{"sender": "end"}]
    with contextlib.redirect_stdout(io.StringIO()):
        result = evaluator_function_directed_graph(
            domain_str=task.domain, task=task.task, log_msg_fcall=log, func_calls=calls,
            results={"final_database": final_database},
            default_constraint_option=OPTIONS["constraint_option"])
    result = json.loads(json.dumps(result, default=str))
    result["passed"] = bool(result.get("success"))      # the field every run.py reads
    return result


# -- browsing the data --------------------------------------------------------------------


def item(domain: str, index: int) -> Item:
    """One task: its record, its constraints, and the agent's inputs as `run_task` builds
    them (with SOPBench's fixed user, and the LLM user's prompt for `user_model=...`)."""
    task = load_task(domain, index)
    env = SOPBenchEnv(task)
    record = task.task
    goal_descr = _defaults(domain)[2].get(task.goal) if isinstance(
        _defaults(domain)[2], dict) else None
    return Item(
        "sopbench", f"{domain}/{index}",
        task={"user_goal (the goal action)": task.goal,
              "user_instruction": record["user_instruction"],
              "user_prompt": record["user_prompt"],
              "user_known": record["user_known"],
              "action_should_succeed": task.should_succeed,
              "initial_database": record["initial_database"]},
        constraints={
            "passed_when": "`success`: no tool error, no constraint violated, final database "
                           "matches the oracle's, the goal action called iff it should "
                           "succeed, and the directed action graph satisfied "
                           "(evaluator_function_directed_graph)",
            "constraints (the goal action's constraint tree)": record["constraints"],
            "verbalized, as in the system prompt": goal_descr,
            "constraint_parameters": record["constraint_parameters"],
            "directed_action_graph": record["directed_action_graph"],
            "action_should_succeed": task.should_succeed},
        system=env.instructions,
        first_message=record["user_prompt"],
        tools=env.tools(),
        user={"without user_model (default)": "SOPBench's fixed reply, every turn:\n"
                                              + env.default_user_message(),
              "with user_model: the LLM user's system prompt": env.user_info["instructions"],
              "with user_model: opening": "the LLM user writes the first turn in reply to "
                                          "\"Hi, how can I assist you today?\""})


def overview(domain: str) -> list[dict]:
    """One row per task: index, goal action, whether it should succeed, the user's request."""
    return [{"index": i, "goal": t["user_goal"], "should_succeed": t["action_should_succeed"],
             "user_prompt": t["user_prompt"]} for i, t in enumerate(tasks(domain))]


# -- guards -------------------------------------------------------------------------------


def steergen_guard(task: SOPTask, env: SOPBenchEnv, *, enforce: bool = True,
                   explain: bool = True):
    """The bank guard (`bank.BankGuard`): `src.guard.PolicyGuard` over the bank domain
    policy, with the episode's SOP read from its system prompt alone. Nothing of the task
    record reaches it; `task` only names the domain."""
    if task.domain != "bank":
        raise ValueError("the steergen policies exist for the bank domain only")
    from .bank import guard_from_prompt
    return guard_from_prompt(env.instructions, enforce=enforce, explain=explain)


# -- one task -----------------------------------------------------------------------------


def run_task(domain: str, index: int, *, model: Model | str | None = None,
             user_model: Model | str | None = None, guard: Guard | str | None = None,
             max_steps: int = 40) -> Episode:
    """Run one task and score it. `user_model=None` uses SOPBench's fixed user reply;
    `guard`: None/"none", "steergen" (bank only), or a Guard object."""
    task = load_task(domain, index)
    model = make_model(model)
    env = SOPBenchEnv(task)
    if guard in (None, "none"):
        guard = NoGuard()
    elif guard == "steergen":
        guard = steergen_guard(task, env)
    if user_model is None:
        user = FixedUser(env.default_user_message(), max_replies=max_steps)
        first = task.task["user_prompt"]
    else:
        user = LLMUser(make_model(user_model), env.user_info["instructions"])
        first = user.opening("Hi, how can I assist you today?")
    episode = run_episode(benchmark="sopbench", task_id=f"{domain}/{index}", model=model,
                          system=env.instructions, env=env, first_message=first,
                          guard=guard, user=user, max_steps=max_steps)
    episode.extra = {"goal": task.goal, "should_succeed": task.should_succeed}
    episode.score = score(task, episode, env.database(), env.results)
    return episode
