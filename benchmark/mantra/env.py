"""MANTRA through the shared loop: its environments, prompts, database resets and scorer.

What is MANTRA's and reused as is (checkout at `data/MANTRA`):
- each domain's tools, through the environment's own `strands_adapter` (its schemas are
  already in Bedrock's format);
- the system prompt (`strands_adapter.get_system_prompt(include_sop=True)`), with the case's
  `scenario_text` as the only user message: MANTRA has no simulated user;
- the database reset and per-case overlay, as in `run_eval.py`;
- scoring with MANTRA's `evaluate_trace` over the calls that ran, in order (in a child
  process, because MANTRA's package is also named `src`).

As in `run_eval.py`, the episode ends when the agent stops calling tools. Operations,
cabin-safety and sneaky-sasquatch also end at the `done` tool. A call the guard refuses
never reaches the environment and is not in the scored trace.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from benchmark.common.agent import Episode, run_episode
from benchmark.common.guard import Guard, NoGuard, SteergenGuard, ToolCall
from benchmark.common.llm import Model, Tool, make_model
from benchmark.common.view import Item

ROOT = Path(__file__).resolve().parents[2] / "data" / "MANTRA"
DOMAINS = ("operations", "cabin-safety", "sneaky-sasquatch", "tau2-airline", "tau2-retail",
           "tau2-telecom")


def _import_mantra() -> None:
    if not ROOT.is_dir():
        raise FileNotFoundError(
            f"MANTRA is not at {ROOT}; clone it with\n"
            "  git clone https://huggingface.co/datasets/mantra-anon/MANTRA data/MANTRA")
    # The checkout is never put on sys.path: its package `src` would shadow steergen's.


@cache
def _env_package(domain: str):
    _import_mantra()
    env_dir = ROOT / "environments" / domain
    name = "_envpkg_" + domain.replace("-", "_")
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, env_dir / "__init__.py", submodule_search_locations=[str(env_dir)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    return sys.modules[name]


def _submodule(domain: str, dotted: str):
    return importlib.import_module(f"{_env_package(domain).__name__}.{dotted}")


def evaluate(case_dir: Path, traces: list[list[tuple[str, dict]]]) -> list[list[bool]]:
    """Each trace's per-check verdicts from MANTRA's `evaluate_trace`. MANTRA's package is
    also named `src`, so it runs in a child process (`examples/mantra/mantra_oracle.py`)."""
    from examples.mantra.check import oracle

    _import_mantra()
    return oracle(ROOT, {str(case_dir): [[list(c) for c in t] for t in traces]})[str(case_dir)]


def describe(check: dict) -> str:
    """One MANTRA check in words."""
    def atom(a: dict) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in a.get("args", {}).items())
        call = f"{a['tool_name']}({args})"
        return f"no {call}" if a["kind"] == "no_call" else call
    kind = check["kind"]
    if kind == "atom":
        return ("never " if check["atom"]["kind"] == "no_call" else "some ") + \
            atom({**check["atom"], "kind": "call"})
    if kind in ("call", "no_call"):                 # a side of an "or"
        return describe({"kind": "atom", "atom": check})
    if kind == "or":
        return f"({describe(check['left'])}) or ({describe(check['right'])})"
    anchor = atom(check["anchor"])
    what = atom({**check["atom"], "kind": "call"})
    positive = check["atom"]["kind"] == "call"
    if kind == "follows":
        return f"{anchor} happens, and later {what}"
    if kind == "precedes":
        return f"{anchor} happens, and earlier {what}"
    if kind == "after" and positive:
        return f"every {what} comes after some {anchor}"
    if kind in ("after", "before") and (kind == "after") != positive:
        return f"no {what} after the first {anchor}"     # translate.py: the two coincide
    return f"no {what} before the first {anchor}"


@dataclass
class MantraCase:
    domain: str
    case_id: str
    scenario_text: str
    checks: list[dict]
    overlay: dict[str, Any]
    root: Path = ROOT       # another directory with the same layout: a corrected copy

    @property
    def path(self) -> Path:
        return self.root / "test_suites" / self.domain / "cases" / self.case_id


def cases(domain: str) -> list[str]:
    _import_mantra()
    out = []
    for d in sorted((ROOT / "test_suites" / domain / "cases").iterdir()):
        data = json.loads((d / "test_case.json").read_text())
        if data.get("status") != "discarded":
            out.append(d.name)
    return out


#: OpenAI takes at most this many function tools per request.
MAX_TOOLS = 128


def _sop_sections(chunk_refs: list[str]) -> set[str]:
    """The SOP's top-level sections of chunk ids such as `cabin_safety.3_5_fire_in_cabin`."""
    return {ref.split(".", 1)[1].split("_", 1)[0] for ref in chunk_refs}


def is_emergency(domain: str, case_id: str, root: Path = ROOT) -> bool:
    """Whether a cabin-safety case comes from SOP section 3 (emergency procedures) alone."""
    scenario = json.loads((root / "test_suites" / domain / "cases" / case_id
                           / "scenario.json").read_text())
    return domain == "cabin-safety" and _sop_sections(scenario["source_chunk_ids"]) == {"3"}


@cache
def offered_tools(domain: str, case_id: str, root: Path = ROOT) -> frozenset[str] | None:
    """The tools a case's agent is offered, or None for all of them.

    Cabin-safety has 148 tools, more than OpenAI's `MAX_TOOLS`. Each of its cases comes
    from one SOP section, and each tool's contract names the sections it serves, so a case
    from section 3 (emergency procedures) is offered every tool but those serving only
    sections 2, 4 or 5 (89 tools), and any other case every tool but those serving only
    section 3 (71). Every tool a case's checks mention is in its set."""
    if domain != "cabin-safety":
        return None
    contracts = json.loads((root / "environments" / domain / "tools" / "contracts.json")
                           .read_text())["tools"]
    emergency = is_emergency(domain, case_id, root)
    shared = {"1", "root", "section"}
    out = set()
    for tool in contracts:
        sections = _sop_sections(tool.get("chunk_refs", []))
        if sections & shared or ("3" in sections if emergency else sections != {"3"}):
            out.add(tool["id"])
    return frozenset(out)


def load_case(domain: str, case_id: str, root: Path = ROOT) -> MantraCase:
    d = root / "test_suites" / domain / "cases" / case_id
    tc = json.loads((d / "test_case.json").read_text())
    scenario = json.loads((d / "scenario.json").read_text())
    overlay_path = d / "overlay" / "db.json"
    overlay = json.loads(overlay_path.read_text()) if overlay_path.is_file() else {}
    return MantraCase(domain, case_id, scenario["scenario_text"], tc["checks"], overlay, root)


#: Domain directories this process has locked (see `_hold_lock`).
_LOCKS: dict[Path, Any] = {}


def _hold_lock(directory: Path) -> None:
    """Take an exclusive lock on a domain's environment for the rest of this process, or
    fail at once if another process holds it."""
    import fcntl

    if directory in _LOCKS:
        return
    handle = open(directory / ".steergen.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"another process is running MANTRA's {directory.name} "
                           "environment; its database is shared, so runs of one domain "
                           "must not overlap") from None
    _LOCKS[directory] = handle


class MantraEnv:
    """One domain's tools over a freshly reset database.

    The database is MANTRA's one directory per domain, which every case resets: two
    processes running the same domain would overwrite each other's database mid-case, so a
    process holds a lock on the domain for its lifetime (`_hold_lock`)."""

    def __init__(self, case: MantraCase) -> None:
        self.case = case
        self.dir = ROOT / "environments" / case.domain
        self._reset()
        adapter = _submodule(case.domain, "strands_adapter")
        self.system = adapter.get_system_prompt(include_sop=True)
        self._tools = {t.tool_name: t for t in adapter.get_tool_functions()}
        self.done = False

    def _reset(self) -> None:
        _hold_lock(self.dir)
        db, original = self.dir / "db", self.dir / "db_original"
        if db.exists():
            shutil.rmtree(db)
        shutil.copytree(original, db)
        if (self.dir / "logs").exists():
            shutil.rmtree(self.dir / "logs")
        for name, contents in self.case.overlay.items():
            target = db / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix == ".toml":
                import toml
                target.write_text(toml.dumps(contents))
            elif target.suffix in (".yaml", ".yml"):
                import yaml
                target.write_text(yaml.safe_dump(contents, sort_keys=False))
            else:
                target.write_text(json.dumps(contents, indent=2))

    def tools(self) -> list[Tool]:
        offered = offered_tools(self.case.domain, self.case.case_id, self.case.root)
        return [Tool(t.tool_spec["name"], t.tool_spec.get("description", ""),
                     t.tool_spec["inputSchema"]["json"]) for t in self._tools.values()
                if offered is None or t.tool_spec["name"] in offered]

    def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        tool = self._tools.get(name)
        if tool is None:
            return f"Unknown tool {name!r}.", True
        if name == "done":
            self.done = True
        try:
            validated = tool._metadata.validate_input(arguments)
            result = tool(**validated)
        except Exception as exc:
            return f"Error: {exc}", True
        if isinstance(result, dict) and result.get("status") == "error":
            return json.dumps(result, default=str), True
        return result if isinstance(result, str) else json.dumps(result, default=str), False


# -- browsing the data --------------------------------------------------------------------


def item(domain: str, case_id: str) -> Item:
    """One case: the scenario, its checks, and the agent's inputs as `run_case` builds them."""
    from examples.mantra.translate import Case, describe

    d = ROOT / "test_suites" / domain / "cases" / case_id
    tc = json.loads((d / "test_case.json").read_text())
    scenario = json.loads((d / "scenario.json").read_text())
    case = load_case(domain, case_id)
    adapter = _submodule(domain, "strands_adapter")
    offered = offered_tools(domain, case_id)
    tools = [Tool(t.tool_spec["name"], t.tool_spec.get("description", ""),
                  t.tool_spec["inputSchema"]["json"]) for t in adapter.get_tool_functions()
             if offered is None or t.tool_spec["name"] in offered]
    chunks = tc.get("provenance", {}).get("per_check_chunks", {})
    ids = tc.get("check_ids") or [f"check_{i:03d}" for i in range(len(tc["checks"]))]
    readable = "\n".join(f"{cid}: {describe(check)}\n    from SOP {', '.join(chunks.get(cid, []))}"
                         for cid, check in zip(ids, tc["checks"], strict=True))
    return Item(
        "mantra", f"{domain}/{case_id}",
        task={"scenario_text": scenario["scenario_text"],
              "entities": scenario.get("entities", []),
              "numeric_quantities": scenario.get("numeric_quantities", []),
              "sop_sections": scenario.get("source_chunk_ids", []),
              "initial_state (abstract, as the case generator saw it)":
                  tc.get("initial_state", {}),
              "database overlay (files changed on top of db_original)": case.overlay,
              "status": tc.get("status"), "scenario_id": tc.get("scenario_id")},
        constraints={"passed_when": "every check holds on the calls that ran, in order "
                                    "(MANTRA's evaluate_trace)",
                     "checks": readable,
                     "checks (MANTRA's JSON)": dict(zip(ids, tc["checks"], strict=True))},
        system=adapter.get_system_prompt(include_sop=True),
        first_message=scenario["scenario_text"],
        tools=tools,
        user={"kind": "none",
              "about": "MANTRA has no simulated user. The scenario is the only user message; "
                       "the episode ends when the agent stops calling tools (or calls "
                       "`done`)."},
        extras={"steergen policy (guard='steergen')": Case.load(d).policy()})


def overview(domain: str) -> list[dict]:
    """One row per case: id, the scenario and its number of checks."""
    rows = []
    for case_id in cases(domain):
        case = load_case(domain, case_id)
        rows.append({"case": case_id, "checks": len(case.checks),
                     "scenario": case.scenario_text})
    return rows


# -- guards -------------------------------------------------------------------------------


def steergen_guard(case: MantraCase, *, lifted: bool = False, enforce: bool = True,
                   slice_id: str = "s") -> SteergenGuard:
    """The case's checks as a steergen policy (`examples/mantra`), faithful or lifted."""
    from examples.mantra.lift import LiftedCase
    from examples.mantra.translate import Case
    from src.core.events import RawEvent

    policy_case = (LiftedCase if lifted else Case).load(case.path)
    payload = getattr(policy_case, "payload_for", lambda tool, args: {})

    def to_event(call: ToolCall):
        return RawEvent(slice_id, call.name, payload(call.name, call.input),
                        policy_case.locals_for(call.name, call.input))

    guard = SteergenGuard(policy_case.policy(), to_event, enforce=enforce)
    guard.name = "steergen-lifted" if lifted else "steergen"
    guard.policy_text = policy_case.policy()
    return guard


# -- one case -----------------------------------------------------------------------------


def run_case(domain: str, case_id: str, *, model: Model | str | None = None,
             guard: Guard | str | None = None, max_steps: int = 40) -> Episode:
    """Run one case and score it. `guard`: None/"none", "steergen", "steergen-lifted", or a
    Guard object."""
    case = load_case(domain, case_id)
    model = make_model(model)
    if guard in (None, "none"):
        guard = NoGuard()
    elif guard in ("steergen", "steergen-lifted"):
        guard = steergen_guard(case, lifted=guard == "steergen-lifted")
    env = MantraEnv(case)
    episode = run_episode(benchmark="mantra", task_id=f"{domain}/{case_id}", model=model,
                          system=env.system, env=env, first_message=case.scenario_text,
                          guard=guard, max_steps=max_steps)
    verdicts = evaluate(case.path, [episode.executed])[0]
    per_check = [{"check": i, "passed": ok} for i, ok in enumerate(verdicts)]
    passed = sum(verdicts)
    episode.score = {"passed": all(verdicts), "checks_passed": passed,
                     "checks": len(per_check),
                     "score": passed / len(per_check) if per_check else 1.0,
                     "per_check": per_check}
    return episode
