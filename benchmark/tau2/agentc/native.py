"""Load pinned author code without importing its unused GPU/model stack.

No files in Agent-C are edited. Local imports are namespaced; algorithm class
bodies and DSL literals are compiled unchanged. This is a closed-API adapter,
not a reimplementation of Agent-C's checker or generation algorithm.

Two code bases in the same pinned commit, chosen per domain so each domain runs the code its
specifications were written for:

* **retail, airline** -- `benchmarks/tau-bench` (τ-bench v1), where the paper's retail and airline
  specs live and where it reports its closed-model results;
* **telecom** -- `benchmarks/tau2-bench` (the authors' τ² fork), the only place Agent-C has
  telecom specs (`domains/telecom/telecom_spec.py`) and telecom state predicates.

The closed-model algorithm (`_generate_from_closed_model`) and every AgentC helper it calls are
byte-identical between the two; the checkers differ by one line. Each base's checker modules are
loaded under their own namespace, so the two never mix.
"""
from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import json
import subprocess
import sys
import time
import types
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

COMMIT = "098b88c77d13b91d6495b1d25d6b133be886e1db"
BASE = "benchmarks/tau-bench/tau_bench"            # τ-bench v1: retail, airline
FORK = "benchmarks/tau2-bench/src/tau2"            # the authors' τ² fork: telecom
ROOT = Path(__file__).resolve().parents[3]
CHECKER = BASE + "/agents/checker/"
#: Which code base each domain runs.
CODE = {"retail": "v1", "airline": "v1", "telecom": "fork"}
CHECKERS = {"v1": BASE + "/agents/checker/", "fork": FORK + "/agent/checker/"}
AGENTC = {"v1": BASE + "/agents/agentc.py", "fork": FORK + "/agent/agentc.py"}
LOCAL_MODULES = {"agc_checker", "parsers", "parse_tree", "regex_parser",
                 "grammars", "logger", "exceptions", "tau_specs_testing"}
LOADED = {}


#: Local SteerGen branch that keeps COMMIT reachable (and safe from `git gc`); see README.
BRANCH = "codex/agent-c-098b88c"


@lru_cache
def source(path):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{COMMIT}:{path}"],
                                       stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Agent-C source {COMMIT[:7]}:{path} is not in this checkout. Recreate the local "
            f"branch {BRANCH} from the public upstream (README, 'Preparation'); nothing here "
            "substitutes for the author's code.") from exc


def literal(path, name):
    for node in ast.parse(source(path)).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"No literal {name} in {path}")


def policies(domain):
    if domain == "telecom":
        return literal(FORK + "/domains/telecom/telecom_spec.py", "tool_specs")
    if domain not in ("retail", "airline"):
        raise ValueError(domain)
    suffix = "" if domain == "retail" else "_airline"
    return literal(BASE + f"/envs/tau_specs{suffix}.py", "tool_specs")


def _importer(base):
    """Resolve the checker's bare-name imports (`from parsers import ...`) within one base."""
    def native_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in LOCAL_MODULES and level == 0:
            return checker_module(name, base)
        return builtins.__import__(name, globals, locals, fromlist, level)
    return native_import


native_import = _importer("v1")


@lru_cache
def checker_module(name, base="v1"):
    if name not in LOCAL_MODULES:
        raise ValueError(name)
    path = CHECKERS[base] + name + ".py"
    module = types.ModuleType(f"steergen_agentc_native.{base}.{name}")
    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": _importer(base)}
    module.__dict__["__file__"] = f"{COMMIT}:{path}"
    # __name__ is not __main__: upstream demonstration code is not executed.
    sys.modules[module.__name__] = module
    exec(compile(source(path), module.__file__, "exec"), module.__dict__)
    LOADED[path] = hashlib.sha256(source(path)).hexdigest()
    return module


def classes(path, names, namespace):
    tree = ast.parse(source(path))
    selected = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError(f"Missing native classes in {path}")
    # Postponed annotations avoid loading the unused HuggingFace stack.
    header = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=header + selected, type_ignores=[]),
                 f"{COMMIT}:{path}", "exec"), namespace)
    LOADED[path] = hashlib.sha256(source(path)).hexdigest()


def confirmation(domain):
    """The author's `action_confirmed` tool for a domain, or None where Agent-C has none.

    Agent-C's τ-bench retail and airline specs require a recorded confirmation before writes, so
    the paper adds this tool there. Its τ² telecom specs never mention it and the fork's telecom
    environment does not provide it, so telecom runs on τ²'s own tools in every arm.
    """
    if CODE[domain] == "fork":
        return None
    path = BASE + f"/envs/{domain}/tools/confirm_action.py"
    ns = {"Tool": object}
    classes(path, {"ActionConfirmed"}, ns)
    return ns["ActionConfirmed"]


def signature_view(schemas):
    """Resolve τ² array unions to their common type for native shallow type checking.

    The original full schemas, including descriptions/unions, are sent to the LLM.
    Only homogeneous union branches are accepted; heterogeneous types fail closed.
    """
    result = copy.deepcopy(schemas)
    for tool in result:
        parameters = tool["function"]["parameters"]
        definitions = parameters.get("$defs", {})

        def resolve(node, definitions=definitions):
            if "$ref" in node:
                prefix = "#/$defs/"
                if not node["$ref"].startswith(prefix):
                    raise ValueError("External JSON schema reference")
                return resolve(definitions[node["$ref"][len(prefix):]])
            if "anyOf" in node:
                kinds = {resolve(branch)["type"] for branch in node["anyOf"]}
                if len(kinds) != 1:
                    raise ValueError(f"Unsupported heterogeneous schema union: {kinds}")
                return {"type": kinds.pop()}
            value = copy.deepcopy(node)
            if "items" in value:
                value["items"] = resolve(value["items"])
            return value

        parameters["properties"] = {k: resolve(v)
                                    for k, v in parameters["properties"].items()}
    return result


def db_state(domain, environment):
    """The database view Agent-C's state predicates for this domain were written against.

    v1 (retail, airline): τ-bench's `env.data`, a JSON-loaded dict, so strings and plain values --
    τ²'s JSON dump has the same shape (checked field by field, README). Telecom: the fork's own
    `TelecomEnvironment.get_db_state`, which dumps each record in *Python* mode, so a contract end
    date is a `date` and `contract_ended` compares it with a `date`. A JSON dump there would hand
    that predicate a string and make every resume check raise. The method is compiled from the
    pinned fork source rather than re-typed.
    """
    if CODE[domain] == "v1":
        return environment.tools.db.model_dump(mode="json")
    return _fork_get_db_state()(types.SimpleNamespace(tools=environment.tools))


@lru_cache
def _fork_get_db_state():
    path = FORK + "/domains/telecom/environment.py"
    tree = ast.parse(source(path))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and any(isinstance(f, ast.FunctionDef) and f.name == "get_db_state"
                         for f in n.body))
    method = next(f for f in owner.body
                  if isinstance(f, ast.FunctionDef) and f.name == "get_db_state")
    method.returns = None                     # the annotation names nothing needed here
    ns = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), f"{COMMIT}:{path}", "exec"), ns)
    LOADED[path] = hashlib.sha256(source(path)).hexdigest()
    return ns["get_db_state"]


def make_engine(domain, model, schemas, completion):
    """Author ClosedModel bootstrap plus author AgentC closed-generation methods.

    Author AgentC.__init__ loads HuggingFace weights even for an OpenAI name.
    ClosedModel.__init__ initializes the same checker/bookkeeping without that
    unrelated operation. Its completion() is a stub, so use the existing native
    AgentC._generate_from_closed_model instead. Neither method body is rewritten.
    """
    import litellm

    base = CODE[domain]
    checker = checker_module("agc_checker", base)
    parser = checker_module("parsers", base)
    ns = {"copy": copy, "datetime": datetime, "json": json, "time": time,
          "uuid": uuid, "eval_string": ast.literal_eval, "litellm": litellm,
          "litellm_completion": completion, "Any": Any,
          "AgentCChecker": checker.AgentCChecker, "AgentCSpecParser": parser.AgentCSpecParser}
    names = {"AgentC", "Choice", "Message", "CompletionResult"}
    if base == "fork":
        # The fork's agentc.py imports these at module level for its telecom predicates; the
        # pinned τ² defines the identical enums (data models checked field by field, README).
        from typing import Generic, TypeVar

        from pydantic import BaseModel
        from tau2.domains.telecom.data_model import BillStatus, LineStatus

        state = TypeVar("state")

        class LocalAgent(Generic[state]):
            """Stand-in base class. The fork declares `class AgentC(LocalAgent[AgentCState])`,
            but pinned τ² restructured `tau2.agent.base` and has no `LocalAgent`. None of the
            methods this adapter runs (`_generate_from_closed_model` and its helpers, the state
            predicates) calls into the base class; they read only the bookkeeping attributes set
            below. Inheritance is the only thing that names it."""

        ns.update(BillStatus=BillStatus, LineStatus=LineStatus, LocalAgent=LocalAgent,
                  BaseModel=BaseModel)
        names |= {"AgentCState"}
    classes(AGENTC[base], names, ns)
    # Bookkeeping only: v1's ClosedModel.__init__ sets the plain attributes the closed-model
    # method reads (the fork has no such class; the method and its helpers are identical).
    classes(BASE + "/agents/hf_agent.py", {"ClosedModel"}, ns)
    cls = ns["AgentC"]
    engine = cls.__new__(cls)
    ns["ClosedModel"].__init__(engine, "closed-agentc", model, domain)
    # ClosedModel.__init__ builds `AgentCChecker()` with no env_type (hf_agent.py:311), but
    # the author's AgentC.__init__ -- the class whose closed-model method this adapter runs --
    # builds `AgentCChecker(env_type=env_type)` (agentc.py:186). The checker reads env_type in
    # exactly one place, the airline branch of `add_state_constrs` that recovers `user_id` from
    # an earlier `get_user_details`. Without it, every airline write whose spec checks ownership
    # raises ValueError once the agent has (correctly) authenticated, so Agent-C could not
    # complete a compliant airline task. Restore the author's construction; nothing else in
    # ClosedModel's bookkeeping differs from what `_generate_from_closed_model` reads.
    engine.checker = checker.AgentCChecker(env_type=domain)
    engine.process_tools(signature_view(schemas))
    if not engine.checker.add_tools(engine.tools_cp):
        raise RuntimeError("Agent-C tool signatures are unsatisfiable")
    for entry in policies(domain):
        if not entry["spec"]:
            continue
        if not engine.checker.add_spec(entry["spec"], engine.tools_cp):
            raise RuntimeError(f"Agent-C policy is unsatisfiable: {entry['tool']}")
        checks, eqs, neqs = cls.resolve_state_checks(entry["spec"], engine.tools_cp)
        engine.state_triggers.update(checks)
        engine.itergen_eqs.update(eqs)
        engine.itergen_neqs.update(neqs)
    return engine
