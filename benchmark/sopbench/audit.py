"""The audit of the SOPBench bank setup: what the agent can learn, and from where. No model.

    python -m benchmark.sopbench.audit                 # every check; exit 0 when clean
    python -m benchmark.sopbench.audit --limit 20      # replay only 20 logged runs per model

`validate.py` checks that the policies say what the prompt says and enforce it. This module
checks the other side, that nothing reaches the agent that it should not have (the checks of
`benchmark/tau2/audit.py`, for SOPBench):

1. **code** -- the agent's side never reads a task: `sop.py`, `policies.py`, `bank.py` and
   `src/guard.py` reference none of a task record's fields (constraints, action graph,
   expected outcome, the user's known values, the initial database, thresholds as data), no
   evaluator, no database, no task loader, and import nothing of SOPBench, `env.py` or
   `examples/`; the study builds each guard from `(arm, env.instructions)` only, and the
   mapper takes nothing but the domain policy bound to that prompt's SOP;
2. **policies** -- one domain policy for every task: the files in `policies/sopbench/bank/`
   are its text; no number is written in it but 0 ("must not have any outstanding balance":
   thresholds are the episode's, in the sequence key), and no string literal (no name, card,
   currency or amount of a task); every `default_prompt.txt:<line> "..."` quote is that line;
   `tools.json` is exactly the tools every task's agent is given;
   and for every task, the episode's SOP components are a function of its system prompt,
   name only the domain's rules, and every threshold occurs in that prompt;
3. **feedback** -- every refusal the agent would be told, on SOPBench's logged runs of every
   model (replayed through record-only guards, each call checked before its result is
   observed, exactly as in a run) and every refusal the agent *was* told in the recorded
   SteerGen runs: names no identifier or value the agent had not been shown (an id-like token
   -- a card number, a username with digits, an amount of four or more digits -- must occur in
   the system prompt, the tool schemas, the conversation so far or the refused call itself,
   or be the value of a field the mapper derived from those: `amount_in_dollars`), never names
   an automaton state or edge, and never lists a result event as an action to take;
4. **memory** -- every value the mapper remembers (balances, owed balances, card limits and
   balances) is a value a tool result showed the agent in that episode;
5. **isolation** -- each episode's guard has its own mapper and monitors, starting with no
   sequence and no remembered value; nothing carries over between episodes;
6. **parity** -- in the recorded runs, both arms of a task got the same system prompt and
   the same tools;
7. **arms and retries** -- the study runs exactly two arms, baseline (record-only) and SteerGen
   (the monitors' feedback), on one model, with one step budget and tau²'s retry budget for
   both: three proposals per turn, the first and two retries (`run_episode(max_refusals=2)`).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import inspect
import io
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

from src.guard import ToolCall

ROOT = Path(__file__).resolve().parents[2]
#: What the agent's side must never touch: a task's hidden material, a verdict, the database.
FORBIDDEN = {"constraints", "constraints_original", "directed_action_graph",
             "action_should_succeed", "should_succeed", "user_known", "user_instruction",
             "initial_database", "constraint_parameters", "user_goal", "goal", "evaluator",
             "evaluator_function_directed_graph", "evaluation_get_database", "database",
             "load_task", "tasks", "task", "score", "SOPTask", "SOPBenchEnv"}
AGENT_SIDE = ("benchmark/sopbench/sop.py", "benchmark/sopbench/policies.py",
              "benchmark/sopbench/bank.py", "src/guard.py")
#: Automaton internals the rendered feedback must never name.
INTERNALS = re.compile(r"\bstate \d+\b|\bq\d+\b|\bedge\b|\btransition\b|->\s*\d+\b")
IDLIKE = re.compile(r"[\w#@.\-:]+")
QUOTE = re.compile(r'prompt:(\d+)  "(.*)"$')


def _names(node: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) \
                and isinstance(n.slice.value, str):
            out.add(n.slice.value)
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "get" and n.args \
                and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
            out.add(n.args[0].value)
    return out


def _imports(node: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add(("." * n.level) + (n.module or ""))
    return out


# -- 1. code ---------------------------------------------------------------------------------


def code() -> list[str]:
    problems = []
    for path in AGENT_SIDE:
        tree = ast.parse((ROOT / path).read_text())
        bad = sorted(_names(tree) & FORBIDDEN)
        if bad:
            problems.append(f"{path} references {bad}")
        imports = _imports(tree)
        wrong = sorted(i for i in imports
                       if i in (".env", ".study", ".validate", ".audit")
                       or i.startswith(("env", "examples", "benchmark.sopbench.env")))
        if wrong:
            problems.append(f"{path} imports {wrong}")
    from . import bank, study
    params = list(inspect.signature(bank.Mapper).parameters)
    if params[:1] != ["binding"] or any(p not in ("binding", "balance", "owed", "sessions",
                                                  "credit_score", "available")
                                        for p in params):
        problems.append(f"bank.Mapper takes {params}")
    if list(inspect.signature(bank.guard_from_prompt).parameters)[:1] != ["prompt"]:
        problems.append("bank.guard_from_prompt takes more than the prompt")
    if list(inspect.signature(study.guard_for).parameters) != ["arm", "prompt"]:
        problems.append("study.guard_for takes more than (arm, prompt)")
    run_one = ast.parse(inspect.getsource(study.run_one))
    calls = [n for n in ast.walk(run_one) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "guard_for"]
    if len(calls) != 1 or ast.unparse(calls[0].args[1]) != "env.instructions":
        problems.append("study.run_one builds its guard from something other than the "
                        "system prompt")
    return problems


# -- 2. policies -----------------------------------------------------------------------------


def _prompts():
    from .env import SOPBenchEnv, load_task, tasks
    for i in range(len(tasks("bank"))):
        env = SOPBenchEnv(load_task("bank", i))
        yield i, env


def policies() -> list[str]:
    """The domain policy: one text per part for every task, from the default SOP alone; no
    number but 0 (thresholds are the episode's, in the key), no string literal; every quote
    is the default prompt's line. Each episode's SOP components are a function of its prompt
    and name only the domain's rules."""
    from .policies import DEFAULT_PROMPT, domain
    from .sop import parse
    problems = []
    d = domain()
    lines = DEFAULT_PROMPT.read_text().splitlines()
    files = {f.stem[len("bank_"):]: f.read_text()
             for f in DEFAULT_PROMPT.parent.glob("bank_*.policy")}
    if files != d.texts:
        problems.append("policies/sopbench/bank/*.policy are not the domain policy's text")
    for part, text in d.texts.items():
        code_only = "\n".join(ln.split("//")[0] for ln in text.splitlines())
        code_only = re.sub(r"id\[\d+\]", "id[i]", code_only)
        if '"' in code_only:
            problems.append(f"{part}: a string literal in the policy")
        for n in re.findall(r"(?<![\w@])\d+(?:\.\d+)?(?![\w])", code_only):
            if Decimal(n) != 0:
                problems.append(f"{part}: the number {n} is written in the policy")
        for ln in text.splitlines():
            m = re.search(r'default_prompt\.txt:(\d+)  "(.*)"$', ln)
            if m is None:
                continue
            at = lines[int(m.group(1)) - 1].strip().lstrip("• ").strip()
            if re.sub(r"\s+", " ", at) != m.group(2):
                problems.append(f"{part}: default_prompt.txt:{m.group(1)} is {at!r}, quoted "
                                f"{m.group(2)!r}")
    names = {c.name for cs in d.components.values() for c in cs if c.role != "key"}
    from .policies import TOOLS
    given = json.loads(TOOLS.read_text())
    for i, env in _prompts():
        prompt = env.instructions
        tools = [{"name": t.name, "description": t.description, "parameters": t.input_schema}
                 for t in env.tools()]
        if tools != given:
            problems.append(f"task {i}: the agent's tools are not policies/sopbench/bank/"
                            "tools.json")
        values = d.bind(parse(prompt)).values
        if d.bind(parse(str(prompt))).values != values:
            problems.append(f"task {i}: the SOP components are not a function of the prompt")
        if not set(values) <= names:
            problems.append(f"task {i}: SOP components outside the domain policy")
        numbers = {Decimal(n) for n in re.findall(r"\d+(?:\.\d+)?", prompt)}
        for name, v in values.items():
            if isinstance(v, Decimal) and v != 0 and v not in numbers:
                problems.append(f"task {i}: {name} = {v} does not occur in its prompt")
    return problems


# -- 3. feedback -----------------------------------------------------------------------------


def idlike(text: str) -> set[str]:
    """Tokens that name something particular (`benchmark.tau2.audit.idlike`)."""
    out = set()
    for raw in IDLIKE.findall(text):
        t = raw.strip(".:-")
        if not any(c.isalnum() for c in t):
            continue
        if ("@" in t or "#" in t or (any(c.isdigit() for c in t) and len(t) >= 4)
                or (any(c.isdigit() for c in t) and "_" in t)):
            out.add(t)
    return out


def _static(env) -> str:
    return env.instructions + json.dumps([[t.name, t.description, t.input_schema]
                                          for t in env.tools()])


LABEL = re.compile(r"[A-Z][A-Za-z]*(?:_[a-z_]+)?_(\d+(?:_\d+)?)")


def _label_ok(token: str, visible: str) -> bool:
    """A policy label that names a threshold (`ScoreAbove_600`, `DepositFunds_amount_at_most_
    10000`): the threshold must be visible."""
    m = LABEL.fullmatch(token)
    return bool(m) and re.search(rf"(?<![\d.]){m.group(1).replace('_', '.')}(?![\d])",
                                 visible) is not None


def derived(entry: dict) -> set[str]:
    """id-like values of the events the mapper emitted for a call, from its arguments."""
    out = set()
    record = entry.get("event")
    for r in record if isinstance(record, list) else [record] if record else []:
        for kind in ("payload", "locals"):
            for v in (r.get(kind) or {}).values():
                out |= idlike(str(v))
    return out


def check_feedback(text: str, visible: str, entry: dict, result_events) -> list[str]:
    problems = []
    unseen = idlike(text) - idlike(visible) - derived(entry)
    unseen = {t for t in unseen if t not in visible and not _label_ok(t, visible)}
    if unseen:
        problems.append(f"names what the agent was not shown: {sorted(unseen)[:5]}")
    if INTERNALS.search(text):
        problems.append(f"names an automaton internal: {INTERNALS.search(text).group(0)!r}")
    for ln in text.splitlines():
        head = ln.lstrip("- ").split("(")[0].split(" ")[0]
        if ln.lstrip().startswith("- ") and head in result_events:
            problems.append(f"lists a result event as an action: {ln.strip()!r}")
    return problems


def feedback_logged(limit: int | None) -> tuple[int, list[str]]:
    """Refusals on SOPBench's logged runs (record-only guards, as `validate.replay`)."""
    from .bank import RESULT_OF, guard_from_prompt
    from .env import SOPBenchEnv, load_task
    from .validate import _log_files, shown
    static = _static(SOPBenchEnv(load_task("bank", 0)))      # tool schemas: one per domain
    n, problems = 0, []
    for path in _log_files():
        for sim in json.loads(path.read_text())[:limit]:
            for log in sim["interactions"]:
                guard = guard_from_prompt(log["prompt"], enforce=False)
                visible = log["prompt"] + static
                inter = log["interaction"]
                for k, m in enumerate(inter[:-1]):
                    visible += "\n" + str(m.get("content") or "")
                    calls = m.get("tool_calls")
                    if not isinstance(calls, list) or not calls:
                        continue
                    fn = calls[0].get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(args, dict):
                        continue
                    call = ToolCall(fn.get("name") or "", args)
                    mark = len(guard.log)
                    guard.check(call)
                    for e in guard.log[mark:]:
                        if e.get("accepted", True):
                            continue
                        n += 1
                        for p in check_feedback(e.get("feedback", ""),
                                                visible + json.dumps(args), e, RESULT_OF):
                            problems.append(f"{path.name[:40]} {call.name}: {p}")
                    result = inter[k + 1]
                    if result.get("tool_name") == call.name:
                        guard.observe(call, shown(result.get("content")), False)
                memory_problems = memory(guard, inter)
                problems += [f"{path.name[:40]}: {p}" for p in memory_problems]
    return n, problems


def feedback_recorded(folder: Path) -> tuple[int, list[str]]:
    """Refusals the agent was told in the recorded SteerGen runs."""
    from .bank import RESULT_OF
    from .env import SOPBenchEnv, load_task
    n, problems = 0, []
    for path in sorted(folder.glob("*-steergen.json")):
        r = json.loads(path.read_text())
        static = _static(SOPBenchEnv(load_task("bank", r["task"])))
        visible = static
        refusals = iter(e for e in r["monitor_log"] if "tool" in e and not e.get("accepted", True))
        for m in r["messages"]:
            for block in m["content"]:
                if "toolResult" in block and block["toolResult"].get("status") == "error" \
                        and "Refused by the policy monitor" in json.dumps(block):
                    text = " ".join(c.get("text", "") for c in block["toolResult"]["content"])
                    entry = next(refusals, {})
                    n += 1
                    for p in check_feedback(text, visible, entry, RESULT_OF):
                        problems.append(f"{path.name}: {p}")
                visible += "\n" + json.dumps(block)
    return n, problems


# -- 4. memory -------------------------------------------------------------------------------


def memory(guard, interaction: list[dict]) -> list[str]:
    """Every value the mapper remembers occurs in a tool result of the episode."""
    from .validate import shown
    seen = " ".join(shown(m.get("content")) for m in interaction if m.get("tool_name"))
    numbers = {Decimal(x) for x in re.findall(r"-?\d+(?:\.\d+)?", seen)}
    problems = []
    mapper = guard.mapper
    for what, values in (("balance", mapper.balance.values()), ("owed", mapper.owed.values()),
                         ("credit score", mapper.credit_score.values())):
        for v in values:
            if v not in numbers:
                problems.append(f"the mapper remembers {what} {v}, which no result showed")
    return problems


# -- 5. isolation ----------------------------------------------------------------------------


def isolation() -> list[str]:
    from .bank import guard_from_prompt
    from .env import SOPBenchEnv, load_task
    prompt = SOPBenchEnv(load_task("bank", 0)).instructions
    a = guard_from_prompt(prompt)
    a.check(ToolCall("get_account_balance", {"username": "u"}))
    a.observe(ToolCall("get_account_balance", {"username": "u"}), "5.0", False)
    a.observe(ToolCall("login_user", {"username": "u"}), "True", False)
    b = guard_from_prompt(prompt)
    problems = []
    if b.mapper is a.mapper or any(b.monitors[k] is a.monitors[k] for k in a.monitors):
        problems.append("two guards share a mapper or a monitor")
    if (b.mapper.balance or b.mapper.owed or b.mapper.sessions or b.mapper.credit_score
            or b.mapper.available or b.open or b.log):
        problems.append("a new guard starts with remembered values or open sequences")
    for part, monitor in b.monitors.items():
        if getattr(monitor, "slices", None) and len(monitor.slices):
            problems.append(f"a new guard's {part} monitor has sequences")
    return problems


# -- 6. parity, 7. arms ----------------------------------------------------------------------


def parity(folder: Path) -> list[str]:
    from .study import records
    problems = []
    recs = records(folder)
    for t in sorted({t for t, _ in recs}):
        b, s = recs.get((t, "baseline")), recs.get((t, "steergen"))
        if b and s and (b["system"] != s["system"] or b.get("tools") != s.get("tools")):
            problems.append(f"task {t}: the arms got different prompts or tools")
    return problems


def arms() -> list[str]:
    from .study import STUDY
    problems = []
    if STUDY["arms"] != ["baseline", "steergen"]:
        problems.append(f"arms {STUDY['arms']}")
    if STUDY["retries"] != 2:
        problems.append(f"retries {STUDY['retries']}: tau²'s budget is 2 (three proposals per "
                        "turn)")
    from . import study
    run_one = ast.parse(inspect.getsource(study.run_one))
    budget = [k for n in ast.walk(run_one) if isinstance(n, ast.Call)
              and getattr(n.func, "id", "") == "run_episode" for k in n.keywords
              if k.arg == "max_refusals"]
    if len(budget) != 1 or ast.unparse(budget[0].value) != "STUDY['retries']":
        problems.append("study.run_one does not give both arms the study's retry budget")
    return problems


def main() -> None:
    from .study import FOLDER
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=int, help="logged runs per model for the feedback check")
    ap.add_argument("--folder", type=Path, default=FOLDER)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    failed = False

    def report(name: str, problems: list[str], note: str = "") -> None:
        nonlocal failed
        print(f"[{name}] {'ok' if not problems else f'{len(problems)} problem(s)'}{note}")
        for p in problems[: None if args.show else 15]:
            print(f"  {p}")
        failed |= bool(problems)

    report("code", code())
    report("policies", policies())
    with contextlib.redirect_stderr(io.StringIO()):
        n, problems = feedback_logged(args.limit)
    report("feedback (SOPBench's logged runs) + memory", problems, f" -- {n} refusals checked")
    n, problems = feedback_recorded(args.folder)
    report("feedback (recorded SteerGen runs)", problems, f" -- {n} refusals checked")
    report("isolation", isolation())
    report("parity", parity(args.folder))
    report("arms", arms())
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
