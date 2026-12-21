"""Replay SOPBench's logged LLM runs through the translated bank policies (M14.8).

Run from the repository root, inside the steergen environment, with a SOPBench checkout at
`data/SOPBench` (its `output/` folder holds the logged runs):

    python -m examples.sopbench.check [--goal G] [--limit N] [--credentials]
                                      [--json FILE] [--samples DIR]

For every logged interaction of the bank domain:

1. SOPBench's verdict: its evaluator, run on the logged calls (`sop.score`).
2. The harness turns each call into an event. The payload carries `user` for a `↓user`/
   `↑user` port and the recorded argument for each `+L`; the locals carry the call's
   arguments and the database fields the policy reads, looked up *before* the call. The
   database then advances by running the call on SOPBench's ordinary system, as the
   simulation did. Nothing about the call's outcome is read from that run: when the system
   would refuse or raise is part of the policy (`bank.REFUSED`, `bank.RAISES`).
3. The monitor: one event per call, then a local End; it accepts the run when it accepts
   every call and the End. `exact=False` suffices for this verdict (see README.md).

Disagreements are listed with SOPBench's failing criteria and the call the monitor
rejected; README.md classifies them.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from src.automata.compile import compile_policy
from src.core.events import RawEvent
from src.onlineProcessor.monitor import build
from src.parser.parse import parse
from src.parser.typecheck import check as typecheck

from . import sop
from .translate import USER, Task, canon

DOMAIN = "bank"
CRITERIA = ("no_tool_call_error", "constraint_not_violated", "database_match",
            "action_called_correctly", "dirgraph_satisfied")


class BadCall(Exception):
    """A call no event can represent (unknown tool, missing or mistyped argument). SOPBench
    scores these as tool errors."""


# -- the harness ---------------------------------------------------------------------------


def cards(account: dict) -> list[dict]:
    """A user's cards. The task databases hold a list of `{card_number, ...}`; SOPBench's
    bank code indexes them as a dict keyed by number (README.md, findings), so the harness
    reads the list as the data intends."""
    raw = account.get("credit_cards") or []
    if isinstance(raw, dict):
        return [dict(v, card_number=k) for k, v in raw.items()]
    return [c for c in raw if isinstance(c, dict)]


def _hashable(x: Any) -> bool:
    try:
        hash(x)
        return True
    except TypeError:
        return False


def fact(db: dict, name: str, args: dict) -> Any:
    accounts = db.get("accounts", {})
    if name == "credentials_ok":
        account = accounts.get(args.get("username")) if _hashable(args.get("username")) else None
        return bool(account) and account.get("identification") == args.get("identification")
    if name == "password_ok":
        account = accounts.get(args.get("username")) if _hashable(args.get("username")) else None
        return bool(account) and account.get("admin_password") == args.get("admin_password")
    subject, what = name.rsplit("__", 1)
    if subject == "card":
        owner = args.get("username")
        account = accounts.get(owner, {}) if _hashable(owner) else {}
        card = next((c for c in cards(account)
                     if c.get("card_number") == args.get("card_number")), None)
        return {"exists": card is not None, "balance": (card or {}).get("credit_balance", 0),
                "limit": (card or {}).get("credit_limit", 0)}[what]
    if what == "available":
        code = args.get(subject)
        return _hashable(code) and code in db.get("foreign_exchange", {})
    who = args.get(subject)
    account = accounts.get(who) if _hashable(who) else None
    return {"exists": account is not None, "balance": (account or {}).get("balance", 0),
            "owed": (account or {}).get("owed_balance", 0),
            "score": (account or {}).get("credit_score", 0),
            "cards_clear": all(c.get("credit_balance", 0) == 0
                               for c in cards(account or {}))}[what]


def typed(value: Any, sort: str, where: str) -> Any:
    if sort == "Bool":
        return bool(value)
    if sort == "Real":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BadCall(f"{where}: {value!r} is not a number")
        try:
            return Decimal(str(value))
        except InvalidOperation:
            raise BadCall(f"{where}: {value!r} is not a number") from None
    return canon(value)


class Replay:
    """SOPBench's ordinary system, as `run_simulation.py` builds it for a task."""

    def __init__(self, task: dict) -> None:
        a = sop.assistant(DOMAIN)
        self.system = sop.domain_keys[DOMAIN](copy.deepcopy(task["initial_database"]),
                                              a.action_innate_dependencies,
                                              task["constraint_parameters"])

    def db(self) -> dict:
        return self.system.evaluation_get_database()

    def run(self, tool: Any, args: Any) -> None:
        func = getattr(self.system, tool, None) if isinstance(tool, str) else None
        if func is None or not isinstance(args, dict):
            return
        try:
            func(**args)
        except Exception:                     # noqa: BLE001 - the database is what matters
            pass


def event(task: Task, db: dict, sid: str, tool: Any, args: Any) -> RawEvent:
    if not isinstance(tool, str) or tool not in task.params:
        raise BadCall(f"unknown tool {tool!r}")
    if not isinstance(args, dict):
        raise BadCall(f"{tool}: arguments are not an object")
    declared = task.fields[tool]
    locals_: dict[str, Any] = {}
    for name, sort in declared.items():
        if "__" in name or name in ("credentials_ok", "password_ok"):
            locals_[name] = typed(fact(db, name, args), sort, name)
        elif name in args:
            locals_[name] = typed(args[name], sort, f"{tool}.{name}")
        else:
            raise BadCall(f"{tool}: missing argument {name!r}")
    payload: dict[str, Any] = {}
    ports = task.ports(tool)
    if any(p.endswith(USER) and p[0] in "↓↑" for p in ports):
        payload[USER] = canon(args.get("username"))
    for lst, param in task.extends[tool].items():
        payload[lst] = canon(args.get(param))
    return RawEvent(sid, tool, payload, locals_)


def verdict(monitor, task: Task, calls: list[dict], sid: str) -> tuple[bool, int | None, str]:
    replay = Replay(task.task)
    for i, call in enumerate(calls):
        try:
            ev = event(task, replay.db(), sid, call["tool_name"], call["arguments"])
        except BadCall as why:
            return False, i, f"{call['tool_name']}: bad call ({why})"
        result = monitor.check_event(ev)
        if not result.accepted:
            code = result.diagnostics[0].code if result.diagnostics else ""
            return False, i, f"{ev.action}: {result.decision} {code}"
        replay.run(call["tool_name"], call["arguments"])
    result = monitor.check_event(RawEvent(sid, "End", {}, {}))
    if not result.accepted:
        return False, len(calls), f"End: {result.decision}"
    return True, None, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--goal")
    ap.add_argument("--limit", type=int, help="at most N logs per task")
    ap.add_argument("--credentials", action="store_true",
                    help="count a login/authentication only when the system accepted it")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--samples", type=Path, help="write each task's policy under DIR")
    args = ap.parse_args()

    def ident(t: dict) -> str:
        return json.dumps({k: v for k, v in t.items()
                           if not k.startswith("_") and k != "assistant_prompt"},
                          sort_keys=True)

    tasks = sop.tasks(DOMAIN)
    key_of = {ident(t): (t["_goal"], t["_index"]) for t in tasks}
    by_task: dict[tuple[str, int], list] = defaultdict(list)
    unmatched = 0
    for name, task, log in sop.logs(DOMAIN):
        key = key_of.get(ident(task))
        if key is None:
            unmatched += 1
            continue
        if (args.goal and key[0] != args.goal) or \
                (args.limit and len(by_task[key]) >= args.limit):
            continue
        by_task[key].append((name, task, log))

    rows, confusion, stats = [], Counter(), defaultdict(float)
    fill = Counter()
    unsupported: set[str] = set()
    for t in tasks:
        key = (t["_goal"], t["_index"])
        if key not in by_task:
            continue
        start = time.time()
        task = Task(DOMAIN, t, credentials=args.credentials)
        text = task.policy()
        unsupported.update(task.unsupported)
        policy = typecheck(parse(text, f"{key[0]}#{key[1]}"))
        compiled = compile_policy(policy, validate=False)
        monitor = build(policy, compiled, exact=False)
        stats["compile_s"] += time.time() - start
        stats["tasks"] += 1
        stats["max_states"] = max(stats["max_states"], len(compiled.dfa.states))
        stats["max_labels"] = max(stats["max_labels"], len(policy.formula_propositions))
        if args.samples:
            target = args.samples / f"{key[0]}_{key[1]}.policy"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        for n, (name, task_json, log) in enumerate(by_task[key]):
            calls = sop.calls_of(log["interaction"])
            ref = sop.score(DOMAIN, task_json, log["interaction"], log["database"], calls)
            sid = f"{key[0]}#{key[1]}/{n}"
            ok, where, why = verdict(monitor, task, calls, sid)
            for lst in task.lists:
                fill[lst] = max(fill[lst],
                                len(monitor.state_of(sid).store.list_values(lst)))
            confusion[(ref["success"], ok)] += 1
            if "E_LIST_FULL" in why:
                stats["list_full"] += 1
            if ok != ref["success"]:
                rows.append({"task": f"{key[0]}#{key[1]}", "log": name,
                             "should_succeed": t["action_should_succeed"],
                             "sopbench": ref["success"],
                             "failed": [c for c in CRITERIA if not ref[c]],
                             "monitor": ok, "rejected_at": where, "why": why,
                             "calls": [(c["tool_name"], c["arguments"]) for c in calls]})

    total = sum(confusion.values())
    agree = confusion[(True, True)] + confusion[(False, False)]
    print(f"{int(stats['tasks'])} tasks, {total} logged runs ({unmatched} not matching a "
          f"task), compile {stats['compile_s']:.0f}s, largest automaton "
          f"{int(stats['max_states'])} states, at most {int(stats['max_labels'])} labels read")
    print(f"unsupported constructs: {sorted(unsupported) or 'none'}")
    print(f"E_LIST_FULL rejections: {int(stats['list_full'])}; largest fill seen: "
          f"{dict(sorted(fill.items()))}")
    print(f"agree {agree}/{total}: both pass {confusion[(True, True)]}, both fail "
          f"{confusion[(False, False)]}; SOPBench passes/monitor rejects "
          f"{confusion[(True, False)]}; SOPBench fails/monitor accepts {confusion[(False, True)]}")
    kinds = Counter((r["task"].split("#")[0], r["sopbench"], tuple(r["failed"]),
                     r["why"].split(":")[0]) for r in rows)
    for k, v in kinds.most_common(40):
        print(f"  {v:5d}  goal={k[0]} sopbench={'pass' if k[1] else 'fail'} "
              f"failed={','.join(k[2]) or '-'} monitor-rejects={k[3] or '-'}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()


def bank_policy_matches_translation() -> list[str]:
    """`bank.policy` (laid out by hand) against `Task.defaults` (generated): the same events,
    the same label conditions, and automata with the same feasible letters and language.
    Returns the differences; empty means they agree."""
    from src.core.theory_pretty import render

    from .translate import Task

    here = Path(__file__).with_name("bank.policy")
    hand = typecheck(parse(here.read_text(), str(here)))
    made = typecheck(parse(Task.defaults(DOMAIN).policy(), "<generated>"))
    problems = []
    for mine, theirs in zip(sorted(hand.events, key=lambda e: e.name),
                            sorted(made.events, key=lambda e: e.name), strict=True):
        if (mine.name, mine.signature, mine.locals, render(mine.well_formed)) != \
                (theirs.name, theirs.signature, theirs.locals, render(theirs.well_formed)):
            problems.append(f"event {mine.name} differs")
    ours, gen = hand.label_table, made.label_table
    for name in sorted(set(ours) | set(gen)):
        if name not in ours:
            if render(gen[name].when) != "false":
                problems.append(f"label {name} is missing")
        elif name not in gen or render(ours[name].when) != render(gen[name].when) or \
                ours[name].signature != gen[name].signature:
            problems.append(f"label {name} differs")
    a, b = compile_policy(hand, validate=False).dfa, compile_policy(made, validate=False).dfa
    if set(a.alphabet) != set(b.alphabet):
        problems.append("the feasible letters differ")
        return problems
    seen, frontier = {(a.initial, b.initial)}, [(a.initial, b.initial)]
    while frontier:
        p, q = frontier.pop()
        if (p in a.accepting) != (q in b.accepting):
            problems.append("the automata accept different words")
            break
        for letter in a.alphabet:
            pair = (a.step(p, letter), b.step(q, letter))
            if pair not in seen:
                seen.add(pair)
                frontier.append(pair)
    return problems
