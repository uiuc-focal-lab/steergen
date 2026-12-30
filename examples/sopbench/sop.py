"""SOPBench, read through its own code: tasks, dependency trees, action graphs, and scoring.

Nothing here reimplements SOPBench's scoring. The tables the translation needs (the default
dependency of every action, the directed action graph of every action, the calls a
successful call implies) come from SOPBench's helper functions, and a trajectory is scored
by `env.evaluator.evaluator_function_directed_graph`, exactly as `run_evaluation.py` does.

SOPBench (https://github.com/Leezekun/SOPBench, code MIT, data CC BY 4.0) is expected at
`data/SOPBench`; its package is called `env`, so it imports next to steergen's `src`.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path("data/SOPBench").resolve()


def _import() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


_import()
from env.evaluator import evaluator_function_directed_graph  # noqa: E402
from env.helpers import (  # noqa: E402
    dfsgather_constr_singles_dep_set,
    dfsgather_ifg_func,
    dfsins_cl_cd_aid,
    get_action_parameters,
    get_ifg_connections_invnodes,
    get_new_param_mapping,
    orig_dep,
)
from env.task import get_default_dep_full  # noqa: E402
from env.variables import domain_assistant_keys, domain_keys  # noqa: E402

OPTION = "full"          # run_evaluation.py's default --default_constraint_option


def tasks(domain: str) -> list[dict]:
    """Every task of a domain, in file order, as `(goal, index, task)`."""
    data = json.loads((ROOT / "data" / f"{domain}_tasks.json").read_text())
    return [dict(task, _goal=goal, _index=i)
            for goal, group in data.items() for i, task in enumerate(group)]


@cache
def assistant(domain: str):
    return domain_assistant_keys[domain]


@cache
def action_parameters(domain: str) -> dict[str, set]:
    return get_action_parameters(domain_keys[domain](), assistant(domain))


@cache
def default_deps(domain: str) -> dict[str, Any]:
    return get_default_dep_full(domain, OPTION)


@dataclass(frozen=True)
class Graph:
    """A directed action graph: node 0 is the action, the rest what must precede it."""
    nodes: list
    connections: list[set]

    @staticmethod
    def of_task(task: dict) -> Graph:
        conns, _ = get_ifg_connections_invnodes(copy.deepcopy(task["directed_action_graph"]))
        return Graph(task["directed_action_graph"]["nodes"], conns)


@cache
def default_graph(domain: str, action: str) -> Graph:
    nodes, conns, _ = dfsgather_ifg_func(domain_keys[domain](), assistant(domain), action,
                                         OPTION)
    return Graph(nodes, conns)


@cache
def implied_calls(domain: str, action: str) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    """The calls SOPBench records as made whenever `action` is recorded (its innate
    dependencies), each as `(function, ((function_param, action_param), ...))`.

    A port of `dfsgather_allfunccalled_indepperm`, which is local to SOPBench's evaluator
    and so cannot be imported; `check.py` scores every trajectory with the evaluator itself,
    so a mistake here shows up as a disagreement.
    """
    a = assistant(domain)
    innate = a.action_innate_dependencies.get(action)
    if not innate:
        return ()
    perm = dfsins_cl_cd_aid(innate, a.constraint_links, a.action_innate_dependencies,
                            default_deps(domain), a.constraint_dependencies,
                            action_parameters(domain))
    actions = set(action_parameters(domain))
    found: dict[str, set] = {}

    def walk(dep) -> None:
        if not dep:
            return
        if dep[0] == "single":
            name = re.sub("not ", "", dep[1])
            if name in actions:
                found.setdefault(name, set()).add(_frozen(dep[2]))
            elif name in a.constraint_processes:
                for hashed in dfsgather_constr_singles_dep_set(a.constraint_processes[name]):
                    _, req, params = orig_dep(hashed)
                    found.setdefault(req, set()).add(
                        _frozen(get_new_param_mapping(dep[2], params)))
            return
        for part in dep[1]:
            walk(part)
            return          # SOPBench's loop returns after its first operand; kept as is

    walk(perm)
    return tuple((f, m) for f, ms in sorted(found.items()) for m in sorted(ms))


def _frozen(mapping: dict | None) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((mapping or {}).items()))


# -- trajectories --------------------------------------------------------------------------


def try_eval(x: Any) -> Any:
    """`run_evaluation.py::try_eval`, verbatim in effect."""
    try:
        return eval(x)            # noqa: S307 - SOPBench's own parsing of logged strings
    except Exception:             # noqa: BLE001
        return x


def calls_of(interaction: list[dict]) -> list[dict]:
    """The `func_calls` list `run_evaluation.py` builds from a logged interaction."""
    out = []
    for i in range(len(interaction) - 1):
        tool_calls = interaction[i].get("tool_calls", [])
        if isinstance(tool_calls, str):
            tool_calls = try_eval(tool_calls)
        if not tool_calls:
            continue
        tool_calls = [t for t in tool_calls
                      if t["function"]["name"].lower() not in ["n/a", "na", "none", "null"]]
        if tool_calls:
            out.append({"tool_name": interaction[i + 1].get("tool_name"),
                        "arguments": try_eval(tool_calls[0]["function"]["arguments"]),
                        "content": try_eval(interaction[i + 1].get("content"))})
    return out


def score(domain: str, task: dict, interaction: list[dict], final_database: dict,
          calls: list[dict] | None = None) -> dict:
    """SOPBench's verdict for one logged interaction."""
    calls = calls_of(interaction) if calls is None else calls
    with contextlib.redirect_stdout(io.StringIO()):
        return evaluator_function_directed_graph(
            domain_str=domain, task=task, log_msg_fcall=interaction, func_calls=calls,
            results={"final_database": final_database}, default_constraint_option=OPTION)


def logs(domain: str):
    """Every logged simulation of a domain: `(file, task, interaction_log)`."""
    for path in sorted((ROOT / "output" / domain).glob("*.json")):
        for sim in json.loads(path.read_text()):
            for log in sim["interactions"]:
                yield path.name, sim["task"], log


def literal(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except Exception:             # noqa: BLE001
        return text
