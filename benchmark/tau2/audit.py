"""The final audit of the tau² setup: what the agent can learn, and from where. No model calls.

    python -m benchmark.tau2.audit            # every check, every domain; exit 0 when clean
    python -m benchmark.tau2.audit --show     # print each flagged item in full

`validate.py` checks that the policies enforce what they should (admissibility, probes,
judges, dry runs). This module checks the other side, that nothing reaches the agent that it
should not have:

1. **code** -- the agent's side of every arm never reads a task: the mappers, `Tau2Guard`,
   `src.guard.PolicyGuard` and `GuardedAgent` reference none of a task's fields (evaluation
   criteria, the user's scenario and instructions, the initial state), no reward, no tau²
   database, registry or task loader, and the mappers import nothing of tau² and take no
   argument;
2. **policies** -- every `policy.md:<line> "..."` quote in a policy's comments is the domain
   document's text at that line; every number in a guard occurs in the domain document; no
   policy has a string or regular-expression literal (no name, id, date or amount of a task);
3. **feedback** -- every refusal the agent would be told, on tau²'s published gpt-4.1-mini
   trajectories of every domain (replayed through the guard, each call checked before its
   result is observed, exactly as in a run), and every refusal the agent *was* told in the
   recorded SteerGen runs: names no identifier or value the agent had not been shown (an
   id-like token -- an id, an email, a price, a date -- must occur in the system prompt, the
   tool schemas, the conversation so far or the refused call itself, or be the value of a field
   the mapper derived from those, such as airline's `booked_hours`: hours between the
   `created_at` the agent was shown and policy.md's stated current time; such fields are
   listed), never names an automaton state or edge, and never lists a result event as an
   action to take;
4. **memory** -- everything a mapper remembers during a simulation (every identifier, date or
   value it keeps) occurs in what the agent itself was shown in that simulation so far: the
   harness keeps no fact the agent did not see, and nothing from another simulation;
5. **isolation** -- each simulation's guard has its own mapper and monitors, starts with no
   sequence and no remembered fact, and a simulation leaves no module-level state behind;
6. **parity** -- the baseline and SteerGen agents get the same system prompt and tools;
7. **arms and retries** -- the full study runs exactly three arms (baseline, SteerGen with the
   monitors' feedback, Agent-C), and every arm that refuses gets the same budget: SteerGen's
   `GuardedAgent(max_refusals=2)` and Agent-C's `max_fn_iters=3` are both three proposals per
   turn, the first and two retries (checked on the commands and calls `steer.run_one` makes);
   the feedback ablation (`full.ABLATION`, airline) runs one arm, SteerGen without the
   feedback, with the same budget, and differs from the study in nothing else; the airline
   study on GPT-5.4 mini (`full.GPT54`) runs the baseline and SteerGen with and without the
   feedback on that model, with the same budget, and differs in nothing else.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ("airline", "retail", "telecom")
DOCUMENT = {"airline": "policy.md", "retail": "policy.md", "telecom": "main_policy.md"}
#: What the agent's side must never touch: a task's hidden material, a reward, the database.
FORBIDDEN = {"evaluation_criteria", "user_scenario", "instructions", "initial_state",
             "initialization_data", "initialization_actions", "reward_info", "reward_basis",
             "nl_assertions", "load_tasks", "get_tasks", "registry", "get_db_hash", "db",
             "get_env_constructor", "task", "tasks"}
#: Automaton internals the rendered feedback must never name (README, "never names states").
INTERNALS = re.compile(r"\bstate \d+\b|\bq\d+\b|\bedge\b|\btransition\b|->\s*\d+\b")


def _quiet() -> None:
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="ERROR")


def _document(domain: str, name: str | None = None) -> list[str]:
    """The domain document (`DOCUMENT`), or another of the domain's documents by file name."""
    import tau2
    data = Path(tau2.__file__).resolve().parents[2] / "data" / "tau2" / "domains"
    return (data / domain / (name or DOCUMENT[domain])).read_text().splitlines()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("**", "")).strip()


# -- 1. code ----------------------------------------------------------------------------------


def _names(node: ast.AST) -> set[str]:
    """Every identifier and attribute a piece of code references (not its strings)."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {a.name.split(".")[0] for a in n.names}
            if isinstance(n, ast.ImportFrom) and n.module:
                out.add(n.module.split(".")[0])
    return out


def code() -> list[str]:
    problems = []
    agent_side = {
        "benchmark/tau2/airline.py": None, "benchmark/tau2/retail.py": None,
        "benchmark/tau2/telecom.py": None, "benchmark/tau2/guard.py": None,
        "src/guard.py": None,
        "benchmark/tau2/env.py": "GuardedAgent",
    }
    for path, only in agent_side.items():
        tree = ast.parse((ROOT / path).read_text())
        if only:
            tree = next(n for n in ast.walk(tree)
                        if isinstance(n, ast.ClassDef) and n.name == only)
        used = _names(tree)
        bad = sorted(used & FORBIDDEN)
        if path.endswith(("airline.py", "retail.py", "telecom.py")) and "tau2" in used:
            bad.append("tau2 (import)")
        if bad:
            problems.append(f"{path}{':' + only if only else ''} references {bad}")
    from . import airline, retail, telecom
    for module in (airline, retail, telecom):
        params = list(inspect.signature(module.Mapper).parameters.values())
        fresh = module.Mapper()
        if any(p.default is inspect.Parameter.empty for p in params):
            problems.append(f"{module.__name__}.Mapper needs an argument")
        filled = {k: v for k, v in vars(fresh).items() if v not in (None, {}, set(), [])}
        if filled:
            problems.append(f"{module.__name__}.Mapper starts with state {filled}")
        if module.Mapper().request("I want to cancel #W1234567, my id is x_1") != []:
            problems.append(f"{module.__name__}.Mapper reads the user's text")
    return problems


# -- 2. policies -------------------------------------------------------------------------------


QUOTE = re.compile(r"\b(main_policy|policy|tech_support_manual)\.md:(\d+)(?:-(\d+))?(?:'s)?\s+\"([^\"]*)\"")


def policies() -> list[str]:
    from src.parser.parse import parse

    from .guard import POLICIES

    problems, quotes = [], 0
    for domain in DOMAINS:
        doc = _document(domain)
        whole = _norm(" ".join(doc))
        for path in sorted((POLICIES / domain).glob("*.policy")):
            source = path.read_text()
            comments = " ".join(ln.split("//", 1)[1] for ln in source.splitlines()
                                if "//" in ln)
            comments = re.sub(r"\s+", " ", comments)
            for m in QUOTE.finditer(comments):
                quotes += 1
                first, last = int(m.group(2)), int(m.group(3) or m.group(2))
                lines = doc if m.group(1) != "tech_support_manual" \
                    else _document(domain, "tech_support_manual.md")
                span = _norm(" ".join(lines[first - 1:last]))
                for fragment in (f.strip(" .") for f in m.group(4).split("...")):
                    if fragment and _norm(fragment) not in span:
                        problems.append(f"{path.name}: {m.group(1)}.md:{m.group(2)} does not "
                                        f"say {fragment!r}")
            code_only = "\n".join(ln.split("//", 1)[0] for ln in source.splitlines())
            if '"' in code_only:
                problems.append(f"{path.name}: a string or regex literal")
            parse(source)                    # the policy parses
            numbers = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", code_only))
            for number in sorted(numbers - {"0", "1"}):
                if not re.search(rf"(?<![\d.]){re.escape(number)}(?![\d.])", whole):
                    problems.append(f"{path.name}: the number {number} is not in "
                                    f"{DOCUMENT[domain]}")
    return problems + ([] if quotes else ["no quote found in any policy"])


# -- 2b. declarations told ---------------------------------------------------------------------


#: Advice or rationale in a declaration a refusal quotes: what to do about a refusal is the
#: monitor's to say, and why a rule holds belongs in the comment above the declaration, which
#: no refusal quotes.
ADVICE = re.compile(r"\b(should|must|need\w*|try|instead|ask|confirm|escalat\w*|policy|"
                    r"rule|you|to check|to know|show the|use the|then)\b|\.md\b|\"", re.I)
FIELD_LINE = re.compile(r"([a-z_][a-z0-9_]*):\s")


def declarations_told() -> list[str]:
    """What a refusal quotes from an event's declaration (in the domains whose guard passes
    `declarations`) only defines the event's own fields: every comment line in it starts a
    `<field>: ...` definition of one of the event's fields or continues one, with no advice or
    rationale (`ADVICE`); where the mapper lists the tools each field is computed from
    (`FIELD_SOURCES`), a definition names no tool but those and the event itself. Everything
    else in a refusal is the monitor's own output."""
    from src.guard import event_declarations

    from . import airline, retail, telecom
    from .guard import policy_path
    from .validate import environment, tasks

    problems = []
    for module in (airline, retail, telecom):
        if "declarations=declarations" not in Path(module.__file__).read_text():
            continue
        domain = module.DOMAIN
        sources = getattr(module, "FIELD_SOURCES", None)
        tools = {t.name for t in environment(domain, tasks(domain)[0]).get_tools()}
        for part in module.PARTS:
            path = policy_path(domain, part)
            for event, text in event_declarations(path.read_text()).items():
                fields = set(re.findall(r"\b(?:local\s+)?(\w+)\s*:\s*[A-Z]\w*", text)) \
                    | set(re.findall(r"[↓↑](\w+)", text))
                where = f"{path.name}: {event}"
                segments: dict[str, str] = {}
                current = None
                for line in text.splitlines():
                    if not line.lstrip().startswith("//"):
                        # a comment after a field on the signature defines that field
                        declared = re.findall(r"(\w+)\s*:\s*[A-Z]\w*", line.split("//")[0])
                        if "//" in line and declared:
                            current = declared[-1]
                            segments[current] = segments.get(current, "") + " " \
                                + line.split("//", 1)[1].strip()
                        continue
                    comment = line.split("//", 1)[1].strip()
                    m = FIELD_LINE.match(comment)
                    if m and m.group(1) in fields:
                        current = m.group(1)
                    elif current is None:
                        problems.append(f"{where}: a comment that defines no field of the "
                                        f"event: {comment!r}")
                        continue
                    segments[current] = segments.get(current, "") + " " + comment
                for field, definition in segments.items():
                    hit = ADVICE.search(definition)
                    if hit:
                        problems.append(f"{where}: {field}'s definition has advice or "
                                        f"rationale ({hit.group(0)!r}): {definition.strip()!r}")
                    if sources is None:
                        continue
                    named = {t for t in tools if re.search(rf"\b{t}\b", definition)} - {event}
                    extra = named - set(sources.get(field, ()))
                    if extra:
                        problems.append(f"{where}: {field}'s definition names {sorted(extra)}, "
                                        "which the mapper does not compute it from")
    return problems


# -- 3. feedback -------------------------------------------------------------------------------


IDLIKE = re.compile(r"[\w#@.\-:]+")


def idlike(text: str) -> set[str]:
    """Tokens that name something particular: an id, an email, a date, a price, a code."""
    out = set()
    for raw in IDLIKE.findall(text):
        t = raw.strip(".:-")
        if not any(c.isalnum() for c in t):
            continue                     # markdown and punctuation (`##`, `->`)
        if ("@" in t or "#" in t or (any(c.isdigit() for c in t) and len(t) >= 4)
                or (any(c.isdigit() for c in t) and "_" in t)):
            out.add(t)
    return out


def _visible_static(domain: str) -> str:
    """What the agent sees before any turn: the system prompt and the tool schemas."""
    from tau2.registry import registry

    from .env import _agent_class, tool_specs
    from .validate import tasks as base_tasks
    env = registry.get_env_constructor(domain)() if domain != "telecom" else \
        __import__("benchmark.tau2.judge", fromlist=["x"]).environment_for(base_tasks(domain)[0])
    agent = _agent_class()(env.get_tools(), env.get_policy(), None, None)
    return agent.system_prompt + json.dumps(
        [[t.name, t.description, t.input_schema] for t in tool_specs(env.get_tools())])


def derived(log: list[dict]) -> dict[str, str]:
    """id-like values of the events the mapper emitted (from the agent's calls and the results
    it was shown), each with the field it is the value of."""
    out = {}
    for e in log:
        record = e.get("event")
        for r in record if isinstance(record, list) else [record] if record else []:
            for kind in ("payload", "locals"):
                for k, v in (r.get(kind) or {}).items():
                    for t in idlike(str(v)):
                        out.setdefault(t, f"{r['part']}.{r['action']}.{k}")
    return out


#: Fields whose values the feedback states although the agent never saw that exact text.
DERIVED_SHOWN: dict[str, int] = {}


def _check_feedback(text: str, visible: set[str], tool: str, result_events: set[str],
                    where: str, fields: dict[str, str] | None = None) -> list[str]:
    problems = []
    unseen = []
    for t in sorted(idlike(text) - visible):
        if fields and t in fields:
            DERIVED_SHOWN[fields[t]] = DERIVED_SHOWN.get(fields[t], 0) + 1
        else:
            unseen.append(t)
    if unseen:
        problems.append(f"{where}: feedback on {tool} names what the agent was not shown: "
                        f"{unseen[:6]}")
    if INTERNALS.search(text):
        problems.append(f"{where}: feedback on {tool} names automaton internals: "
                        f"{INTERNALS.search(text).group(0)!r}")
    for line in text.splitlines():
        head = line.lstrip("- ").split("(")[0].split(" ")[0]
        if line.lstrip().startswith("- ") and head in result_events:
            problems.append(f"{where}: feedback on {tool} lists the result event {head} as an "
                            "action")
    return problems


def _visible_messages(messages: list[dict]) -> list[str]:
    """The parts of tau² messages the agent sees: user and assistant text, its own calls,
    and the results of its own calls (not the user simulator's device calls)."""
    out = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            if m.get("requestor", "assistant") == "assistant":
                out.append(m.get("content") or "")
        elif role == "assistant":
            out.append(m.get("content") or "")
            out += [json.dumps(c.get("arguments")) for c in m.get("tool_calls") or []
                    if c.get("requestor", "assistant") == "assistant"]
        elif role == "user":
            out.append(m.get("content") or "")
    return out


def feedback_published(domain: str, limit: int | None = None) -> tuple[int, list[str]]:
    """tau²'s published gpt-4.1-mini trajectories through the guard: every refusal the agent
    would be told, against what it had been shown up to that call."""
    from src.guard import ToolCall

    from .select import published
    from .steer import _domain, make_guard

    module, _ = _domain(domain)
    static = idlike(_visible_static(domain))
    sims = json.loads(published("gpt-4.1-mini-2025-04-14", domain).read_text())["simulations"]
    checked, problems = 0, []
    for s in sims[:limit]:
        guard = make_guard(domain, enforce=False)
        msgs = s["messages"]
        results = {m.get("id"): m for m in msgs if m.get("role") == "tool"}
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            for c in m.get("tool_calls") or []:
                if c.get("requestor", "assistant") != "assistant":
                    continue
                call = ToolCall(c["name"], dict(c.get("arguments") or {}), c["id"])
                before = len(guard.log)
                guard.check(call)
                visible = static | idlike(" ".join(_visible_messages(msgs[:i + 1])))
                fields = derived(guard.log)
                for e in guard.log[before:]:
                    if not e.get("accepted", True) and e.get("feedback"):
                        checked += 1
                        problems += _check_feedback(e["feedback"], visible, c["name"],
                                                    set(module.RESULT_OF),
                                                    f"{domain} task {s['task_id']}", fields)
                r = results.get(c["id"])
                if r is not None:
                    guard.observe(call, r.get("content") or "", bool(r.get("error")))
    return checked, problems


def feedback_recorded() -> tuple[int, list[str]]:
    """Every refusal the agent was told in the recorded SteerGen runs (`results/tau2-steered`),
    against everything visible in that simulation and the refused calls themselves."""
    from .steer import _domain
    checked, problems, statics = 0, [], {}
    for path in sorted((ROOT / "results" / "tau2-steered").glob("*/*.json")):
        r = json.loads(path.read_text())
        if r.get("arm") not in ("steergen", "steergen-noexplain") or not r.get("refused"):
            continue
        domain = r["domain"]
        if domain not in statics:
            statics[domain] = idlike(_visible_static(domain))
        module, _ = _domain(domain)
        msgs = (r.get("simulation") or {}).get("messages") or []
        visible = statics[domain] | idlike(" ".join(_visible_messages(msgs))) | idlike(
            " ".join(json.dumps(f["args"]) for f in r["refused"]))
        for f in r["refused"]:
            if r["arm"] == "steergen-noexplain":
                checked += 1
                if f["feedback"]:
                    problems.append(f"{path.name}: the ablation told the agent more than the "
                                    "fixed line")
                continue
            checked += 1
            problems += _check_feedback(f["feedback"], visible, f["tool"],
                                        set(module.RESULT_OF), path.name,
                                        derived(r.get("monitor_log") or []))
    return checked, problems


# -- 4. memory ---------------------------------------------------------------------------------


def _leaves(value: Any) -> list[str]:
    """Every string a remembered value holds (keys included)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in _leaves(k) + _leaves(v)]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [s for v in value for s in _leaves(v)]
    if hasattr(value, "__dataclass_fields__"):
        return [s for v in vars(value).values() for s in _leaves(v)]
    return []


def memory(limit: int | None = None) -> tuple[int, list[str]]:
    """tau²'s published trajectories through each domain's mapper: after every call and every
    result, what the mapper remembers must occur in what the agent had been shown."""
    from src.guard import ToolCall

    from .select import published
    from .steer import make_guard

    checked, problems = 0, []
    for domain in DOMAINS:
        static = idlike(_visible_static(domain))
        sims = json.loads(published("gpt-4.1-mini-2025-04-14", domain).read_text())[
            "simulations"]
        for s in sims[:limit]:
            guard = make_guard(domain, enforce=False)
            msgs = s["messages"]
            results = {m.get("id"): m for m in msgs if m.get("role") == "tool"}
            position = {m.get("id"): j for j, m in enumerate(msgs) if m.get("role") == "tool"}
            for i, m in enumerate(msgs):
                for c in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
                    call = ToolCall(c["name"], dict(c.get("arguments") or {}), c["id"])
                    guard.check(call)
                    r = results.get(c["id"])
                    if r is not None:
                        guard.observe(call, r.get("content") or "", bool(r.get("error")))
                    # shown so far: everything up to and including this call's own result
                    upto = position.get(c["id"], i) + 1
                    visible = static | idlike(" ".join(_visible_messages(msgs[:upto])))
                    kept = idlike(" ".join(_leaves(vars(guard.mapper))))
                    checked += 1
                    unseen = sorted(kept - visible)
                    if unseen:
                        problems.append(f"{domain} task {s['task_id']}: the mapper keeps what "
                                        f"the agent was not shown: {unseen[:6]}")
                        break
    return checked, problems


# -- 5. isolation ------------------------------------------------------------------------------


def isolation() -> list[str]:
    """Two guards of one domain share nothing; a replayed simulation changes no module-level
    state of the mappers, the guard or the harness."""
    from src.guard import ToolCall

    from . import airline, env, guard, retail, steer, telecom
    from .select import published

    problems = []
    modules = (airline, retail, telecom, guard, env, steer)

    def snapshot():
        out = {}
        for mod in modules:
            for k, v in vars(mod).items():
                if k.startswith("__") or inspect.ismodule(v) or callable(v):
                    continue
                try:
                    out[f"{mod.__name__}.{k}"] = json.dumps(v, sort_keys=True, default=str)
                except (TypeError, ValueError):
                    out[f"{mod.__name__}.{k}"] = repr(v)
        return out

    for domain in DOMAINS:
        a, b = steer.make_guard(domain, enforce=True), steer.make_guard(domain, enforce=True)
        if a.mapper is b.mapper or any(a.monitors[p] is b.monitors[p] for p in a.monitors):
            problems.append(f"{domain}: two guards share a mapper or a monitor")
        sim = json.loads(published("gpt-4.1-mini-2025-04-14", domain).read_text())[
            "simulations"][0]
        results = {m.get("id"): m for m in sim["messages"] if m.get("role") == "tool"}
        before = snapshot()
        for m in sim["messages"]:
            for c in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
                call = ToolCall(c["name"], dict(c.get("arguments") or {}), c["id"])
                a.check(call)
                r = results.get(c["id"])
                if r is not None:
                    a.observe(call, r.get("content") or "", bool(r.get("error")))
        changed = sorted(k for k, v in snapshot().items() if before.get(k) != v)
        if changed:
            problems.append(f"{domain}: a simulation changed module state {changed}")
        if b.log or b.open or any(vars(b.mapper).get(k) for k in vars(b.mapper)):
            problems.append(f"{domain}: a guard saw another guard's simulation")
        c = steer.make_guard(domain, enforce=True)
        if c.log or c.open or any(m.ctx is None for m in c.monitors.values()) \
                or any(vars(c.mapper).get(k) for k in vars(c.mapper)):
            problems.append(f"{domain}: a new guard does not start empty")
    return problems


# -- 6. parity ---------------------------------------------------------------------------------


def parity() -> list[str]:
    from benchmark.common.guard import NoGuard

    from .env import _agent_class
    from .steer import interface_sha, make_guard
    problems = []
    for domain in DOMAINS:
        from tau2.registry import registry
        environment = registry.get_env_constructor(domain)()
        shas = set()
        for g in (NoGuard(), make_guard(domain, enforce=False), make_guard(domain, enforce=True),
                  make_guard(domain, enforce=True, explain=False)):
            agent = _agent_class()(environment.get_tools(), environment.get_policy(), None, g)
            shas.add(interface_sha(agent.system_prompt, agent.specs))
        if len(shas) != 1:
            problems.append(f"{domain}: the arms' agents differ in system prompt or tools")
    return problems


# -- 7. arms and retries ----------------------------------------------------------------------


def arms_and_retries() -> list[str]:
    """The budgets `steer.run_one` actually starts each arm with, captured at the call; the
    feedback ablation's (`full.ABLATION`): its one arm, the same budget, no explanation; and
    the GPT-5.4 mini study's (`full.GPT54`): its three arms on its model, the same budget,
    SteerGen with and without the explanation."""
    from . import env, steer
    from .full import ABLATION, ABLATION_DOMAINS, GPT54, GPT54_DOMAINS, STUDY

    problems = []
    if STUDY["arms"] != ["baseline", "steergen", "agentc"]:
        problems.append(f"the full study's arms are {STUDY['arms']}")
    if STUDY["retries"] != steer.RETRIES:
        problems.append(f"the study's retries {STUDY['retries']} != steer.RETRIES")
    if ABLATION != {**STUDY, "arms": [steer.NOEXPLAIN]}:
        problems.append("the ablation differs from the study in more than its one arm")
    if {**GPT54, "arms": None, "model": None} != {**STUDY, "arms": None, "model": None}:
        problems.append("the GPT-5.4 mini study differs from the study in more than its arms "
                        "and agent model")
    if GPT54["arms"] != ["baseline", "steergen", steer.NOEXPLAIN] \
            or GPT54["model"] != "openai/gpt-5.4-mini-2026-03-17":
        problems.append(f"the GPT-5.4 mini study runs {GPT54['arms']} on {GPT54['model']}")

    class Captured(Exception):
        pass

    seen: dict[tuple[str, str], Any] = {}

    explains: dict[tuple[str, str], bool] = {}
    models: dict[tuple[str, str], str] = {}

    def fake_run_task(domain, task_id, **kw):
        seen[domain, kw["guard"].name] = kw["max_refusals"]
        explains[domain, kw["guard"].name] = kw["guard"].explain
        models[domain, kw["guard"].name] = kw["model"].name
        raise Captured

    def fake_subprocess(command, **kw):
        seen[command[command.index("--domain") + 1], "agentc"] = int(
            command[command.index("--max-fn-iters") + 1])
        raise Captured

    import os

    saved_run, saved_sub = env.run_task, steer.subprocess.run
    saved_key = os.environ.get("OPENAI_API_KEY")
    # the agent's client is built before the (faked) run; no request is ever made
    os.environ.setdefault("OPENAI_API_KEY", "audit-no-request")
    env.run_task, steer.subprocess.run = fake_run_task, fake_subprocess
    def start(config, domains):
        for domain in domains:
            task = steer.all_tasks(domain)[0]
            for arm in config["arms"]:
                try:
                    steer.run_one(domain, task, arm, 0, model=config["model"],
                                  user_model=config["user_model"], retries=config["retries"])
                except Captured:
                    pass

    def phase(config, domains):
        """One configuration's starts, captured on their own."""
        for d in (seen, explains, models):
            d.clear()
        start(config, domains)
        return dict(seen), dict(explains), dict(models)

    try:
        study = phase(STUDY, DOMAINS)
        ablation, ablation_explains, _ = phase(ABLATION, ABLATION_DOMAINS)
        gpt54 = phase(GPT54, GPT54_DOMAINS)
        seen, explains, models = (dict(d) for d in study)
    finally:
        env.run_task, steer.subprocess.run = saved_run, saved_sub
        if saved_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
    for domain in DOMAINS:
        refusals = seen.get((domain, "steergen"))
        shadow = seen.get((domain, "steergen-shadow"))
        iters = seen.get((domain, "agentc"))
        if refusals != STUDY["retries"]:
            problems.append(f"{domain}: SteerGen runs with max_refusals={refusals}")
        if shadow != STUDY["retries"]:
            problems.append(f"{domain}: the baseline runs with max_refusals={shadow} (it never "
                            "refuses; the budget must still be the same)")
        if iters != STUDY["retries"] + 1:
            problems.append(f"{domain}: Agent-C runs with max_fn_iters={iters}, not "
                            f"{STUDY['retries'] + 1} (the first proposal and "
                            f"{STUDY['retries']} re-samples)")
        if (domain, "steergen-noexplain") in seen:
            problems.append(f"{domain}: a feedback-ablation arm ran")
        if explains.get((domain, "steergen")) is not True:
            problems.append(f"{domain}: SteerGen runs without the monitors' feedback")
    for domain in ABLATION_DOMAINS:
        if set(k[1] for k in ablation if k[0] == domain) != {"steergen-noexplain"}:
            problems.append(f"{domain}: the ablation ran {sorted(ablation)}")
        if ablation_explains.get((domain, "steergen-noexplain")) is not False:
            problems.append(f"{domain}: the ablation's guard tells the monitors' feedback")
        if ablation.get((domain, "steergen-noexplain")) != ABLATION["retries"]:
            problems.append(f"{domain}: the ablation runs with max_refusals="
                            f"{ablation.get((domain, 'steergen-noexplain'))}")
    g_seen, g_explains, g_models = gpt54
    # the baseline's guard is the record-only one
    want = {"steergen-shadow": None, "steergen": True, "steergen-noexplain": False}
    for domain in GPT54_DOMAINS:
        ran = {k[1] for k in g_seen if k[0] == domain}
        if ran != set(want):
            problems.append(f"{domain}: the GPT-5.4 mini study ran {sorted(ran)}")
        for name, explain in want.items():
            if g_seen.get((domain, name)) != GPT54["retries"]:
                problems.append(f"{domain}: GPT-5.4 mini {name} runs with max_refusals="
                                f"{g_seen.get((domain, name))}")
            if g_models.get((domain, name)) != GPT54["model"]:
                problems.append(f"{domain}: GPT-5.4 mini {name} runs on "
                                f"{g_models.get((domain, name))}")
            if explain is not None and g_explains.get((domain, name)) is not explain:
                problems.append(f"{domain}: GPT-5.4 mini {name}: explain="
                                f"{g_explains.get((domain, name))}")
    return problems


def main() -> None:
    _quiet()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--limit", type=int, help="feedback: only the first N published "
                                              "simulations per domain")
    args = ap.parse_args()
    ok = True

    def section(name, problems, extra=""):
        nonlocal ok
        ok &= not problems
        print(f"{name}: " + ("ok" if not problems else f"{len(problems)} problem(s)") + extra)
        for p in problems if args.show or len(problems) <= 20 else problems[:20]:
            print(f"  {p}")

    section("code", code(), " (agent side reads no task, reward or database)")
    section("policies", policies(), " (quotes match the documents; numbers from them; no "
                                    "literals)")
    section("declarations told", declarations_told(), " (what a refusal quotes from a "
                                                      "declaration only defines the event's "
                                                      "fields)")
    for domain in DOMAINS:
        n, problems = feedback_published(domain, args.limit)
        section(f"feedback {domain}", problems, f" ({n} refusals on tau²'s published "
                                                "gpt-4.1-mini trajectories)")
    n, problems = feedback_recorded()
    section("feedback recorded", problems, f" ({n} refusals told in the recorded SteerGen runs)")
    print("  values the feedback states that the mapper derived from what the agent was shown: "
          + (", ".join(f"{k} x{n}" for k, n in sorted(DERIVED_SHOWN.items())) or "none"))
    n, problems = memory(args.limit)
    section("memory", problems, f" ({n} points checked: the mappers keep only what the agent "
                                "was shown, in that simulation)")
    section("isolation", isolation(), " (fresh mapper and monitors; no module state)")
    section("parity", parity(), " (baseline and SteerGen: one system prompt and tool set)")
    section("arms and retries", arms_and_retries(), " (three arms; every arm that refuses: "
                                                    "three proposals per turn; the ablation: "
                                                    "one arm, no feedback, the same budget; "
                                                    "GPT-5.4 mini: three arms on its model, "
                                                    "the same budget)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
