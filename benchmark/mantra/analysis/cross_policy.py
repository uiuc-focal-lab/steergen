"""Check that a domain's split policies cannot produce conflicting future extensions.

Each policy has its own monitor and explains its refusals alone, so the split is sound only
if no policy can require or offer a step that another refuses. Everything here is read from
the policy sources, the compiled artifacts and the mapper; nothing is run.

0. **Ids and monitors.** Each policy declares exactly one slice id, and the parts, policy
   files, artifacts and monitors correspond one to one (each artifact compiled from exactly
   its policy's source).

1. **Obligations.** Every action a policy can still owe (an event under a future operator,
   `F`/`U`/`X`, in its formula) is declared by that policy alone: no other policy can refuse
   the step that discharges it, and every other policy's formula is past-time, so it never
   blocks an end.
2. **Shared events.** An event declared by several policies carries the same conditions on
   the slice id (the request's facts) in each: no policy offers it where another refuses it.
3. **Results.** A result event carries the same conditions on the slice id as the call that
   produces it (`RESULT_CALL`, from the mapper's tools): no policy offers a result whose
   call is refused.
4. **Automata.** In each compiled automaton, every state from which a legal ending is
   reachable is either terminal (the sequence may end there) or reaches a terminal state
   through the agent's own calls that no other policy active with it declares, and the
   results those calls return in that policy (whose values the environment decides); for
   sneaky-sasquatch the mapper is also asked where it sends those calls.
5. **Routing** (with recorded runs): no event was ever sent to a policy that does not
   declare it (`E_UNKNOWN_ACTION` in a monitor log).

Policies that are never active together (cabin-safety's emergency and routine splits) are
checked within their own group.

    python -m benchmark.mantra.analysis.cross_policy [domain] [output.json ...]
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict

from src import api
from src.core import theory_ast as T
from src.core.theory_pretty import render
from src.onlineProcessor.concrete_step import conjuncts
from src.parser.parse import parse
from src.parser.typecheck import check

import json
from pathlib import Path

from benchmark.mantra.steer import _sop
from examples.mantra.sop import sasquatch as S

#: sneaky-sasquatch: result event -> (the call that produces it, a condition on that call's locals that the
#: result stands for, or None). Read off `sasquatch.Mapper.results`.
RESULT_CALL = {
    "patient_heard": ("listen_to_patient", None), "patient_seen": ("inspect_patient", None),
    "stock_shown": ("check_inventory", None),
    "examination_skipped": ("skip_test", "listen"), "inspection_skipped": ("skip_test", "inspect"),
    "stock_skipped": ("skip_test", "inventory"), "vitamin_skipped": ("skip_test", "vitamin"),
    "mineral_skipped": ("skip_test", "mineral"), "blood_skipped": ("skip_test", "blood"),
    "vitamin_tested": ("run_vitamin_test", None), "mineral_tested": ("run_mineral_test", None),
    "blood_tested": ("run_blood_test", None),
}
FUTURE = re.compile(r"\b(F|X|U|W|R)\s+\(?\s*([A-Z]\w*)\[")


def id_only(formula) -> set[str]:
    """The conjuncts of `formula` that read nothing but the slice id."""
    return {render(c) for c in conjuncts(formula)
            if T.free_vars(c) and all(v.kind == T.SLICE for v in T.free_vars(c))}


def skip_gate(formula, test: str) -> set[str]:
    """skip_test's condition for one test name with reason prev_run, as an id-only text."""
    out = set()
    for c in conjuncts(formula):
        text = render(c)
        m = re.search(rf'test == "{test}" and (id\.\d+)', text)
        if m:
            out.add(m.group(1))
    return out


def groups(module) -> list[tuple[str, ...]]:
    """The sets of parts active together in one case."""
    if hasattr(module, "EMERGENCY_PARTS") and hasattr(module, "ROUTINE_PARTS"):
        return [tuple(module.EMERGENCY_PARTS), tuple(module.ROUTINE_PARTS)]
    return [tuple(module.PARTS)]


def result_calls(domain: str, module) -> dict[str, tuple[str, str | None]]:
    """result event -> (the tool that produces it, the skip it stands for)."""
    if domain == "sneaky-sasquatch":
        return RESULT_CALL
    return {r: (tool.split(" or ")[0].strip(), None) for r, tool in module.RESULT_OF.items()}


def main() -> int:
    args = sys.argv[1:]
    domain = args.pop(0) if args and not args[0].endswith(".json") else "sneaky-sasquatch"
    M, _ = _sop(domain)
    print(f"#### {domain}")
    problems = 0
    for group in groups(M):
        if len(groups(M)) > 1:
            print(f"### parts active together: {', '.join(group)}")
        problems += check_group(domain, M, group)
    if args:
        print("== 5. routing: events sent to a policy that does not declare them")
        unknown = 0
        for output in args:
            for a in json.loads(Path(output).read_text())["attempts"]:
                for e in a.get("monitor_log", []):
                    unknown += "E_UNKNOWN_ACTION" in str(e.get("feedback", ""))
        problems += unknown
        print(f"   {unknown} in {len(args)} run(s) {'ok' if not unknown else 'CONFLICT'}")
    print(f"== {problems} conflict(s)")
    return 1 if problems else 0


def check_group(domain: str, M, parts: tuple[str, ...]) -> int:
    policies = {p: check(parse(M.policy_path(p).read_text(), str(M.policy_path(p))))
                for p in parts}
    sources = {p: M.policy_path(p).read_text() for p in parts}
    declared = defaultdict(dict)                     # event -> part -> schema
    for p, pol in policies.items():
        for e in pol.events:
            declared[e.name][p] = e
    not_calls = set(M.RESULT_OF) | {"user_request"}
    problems = 0

    print("== 0. ids and monitors")
    artifacts = {}
    for p in parts:
        ids = re.findall(r"^\s*id\s*:", sources[p], re.M)
        artifacts[p] = api.load_artifact(M.artifact_path(p), source=sources[p])  # raises if stale
        ok = len(ids) == 1
        problems += not ok
        print(f"   {p}: {len(ids)} id declaration ({policies[p].slice_key.describe()[:60]}); "
              f"policy {M.policy_path(p).name} -> artifact {M.artifact_path(p).name} -> one "
              f"monitor {'ok' if ok else 'CONFLICT'}")
    paths = {M.artifact_path(p) for p in parts}
    ok = len(paths) == len(parts) == len({M.policy_path(p) for p in parts})
    problems += not ok
    print(f"   {len(parts)} parts, {len(paths)} artifacts: {'one to one' if ok else 'CONFLICT'}")

    print("== 1. obligations")
    for p, pol in policies.items():
        formula = sources[p][re.search(r"^\s*formula\s*$", sources[p], re.M).start():]
        formula = "\n".join(line.split("//")[0] for line in formula.splitlines())
        owed = {m.group(2) for m in FUTURE.finditer(formula)}
        labels = {lab.name: lab.matches for lab in pol.labels}
        for label in sorted(owed):
            event = labels.get(label, label)
            others = sorted(set(declared[event]) - {p})
            ok = not others
            problems += not ok
            print(f"   {p}: owes {label} ({event}); declared elsewhere: "
                  f"{', '.join(others) or 'nowhere'} {'ok' if ok else 'CONFLICT'}")
        if not owed:
            print(f"   {p}: past-time only (owes nothing at an end)")

    print("== 2. shared events: the same id-only conditions in every policy")
    for event, parts in sorted(declared.items()):
        if len(parts) < 2:
            continue
        gates = {p: id_only(s.well_formed) for p, s in parts.items()}
        same = len({frozenset(g) for g in gates.values()}) == 1
        problems += not same
        print(f"   {event}: " + "; ".join(f"{p} {sorted(g) or '-'}" for p, g in gates.items())
              + ("" if same else "  CONFLICT"))

    print("== 3. results: the same id-only condition as their call")
    for result, (call, test) in sorted(result_calls(domain, M).items()):
        for p, schema in declared.get(result, {}).items():
            call_schema = next(iter(declared[call].values()), None) if call in declared else None
            if call_schema is None:
                print(f"   {result} ({p}): its tool {call} is no event of these policies "
                      f"(nothing to be inconsistent with) ok")
                continue
            want = skip_gate(call_schema.well_formed, test) if test else id_only(call_schema.well_formed)
            have = id_only(schema.well_formed)
            ok = have == want
            problems += not ok
            print(f"   {result} ({p}): {sorted(have) or '-'}; {call}"
                  f"{f' ({test})' if test else ''}: {sorted(want) or '-'} {'ok' if ok else 'CONFLICT'}")
    print("== 4. automata: live states may end, or reach an end by owner-only events")
    for p, art in artifacts.items():
        dfa, live, terminal = art.dfa, art.structural, art.dfa.terminal_states()
        owing = sorted(live - terminal)
        if not owing:
            print(f"   {p}: all {len(live)} live states may end")
            continue
        mine = {lab.name for lab in policies[p].labels
                if set(declared[lab.matches]) == {p}}
        # calls only: a result is not the agent's to choose, so an obligation must be
        # dischargeable by the agent's own calls
        owner_only = sorted(e for e, where in declared.items()
                            if set(where) == {p} and e not in not_calls)
        # and the results those calls return, in this policy: the agent triggers them by
        # its own call (the values they show are the environment's)
        produced = {r for r, (tool, _) in result_calls(domain, M).items()
                    if tool in owner_only and set(declared.get(r, {})) == {p}}
        owner_only = sorted(set(owner_only) | produced)
        mine = {lab.name for lab in policies[p].labels if lab.matches in owner_only}
        # the letters those events really produce (the artifact's feasible letters), with
        # the hidden `@` labels the automaton does not read dropped
        feasible = art.explanations.letters if art.explanations else None
        letters = ({frozenset(x for x in letter if not x.startswith("@"))
                    for e in owner_only for letter in feasible.of(e)} if feasible
                   else {frozenset()} | {frozenset({m}) for m in mine})
        stuck = []
        for q in owing:
            seen, frontier = {q}, [q]
            while frontier:
                r = frontier.pop()
                for letter in letters:
                    t = dfa.step(r, letter)
                    if t is not None and t in live and t not in seen:
                        seen.add(t)
                        frontier.append(t)
            if not seen & terminal:
                stuck.append(q)
        problems += bool(stuck)
        print(f"   {p}: {len(owing)} of {len(live)} live states owe an action; each reaches an "
              f"end by {sorted(mine)} alone: {'ok' if not stuck else f'CONFLICT at {stuck}'}")
        if domain != "sneaky-sasquatch":
            continue                # each call of these mappers is one event in one part
        for event in sorted({lab.matches for lab in policies[p].labels if lab.name in mine}):
            if event in S.RESULT_OF:            # a result: emitted from a tool's output
                sent = [e for tool in S.TREATMENTS for e in S.Mapper().results(
                    tool, {"patient_id": "PT-0"}, {"status": "CURED"}) if e.action == event]
            else:
                sent = S.Mapper().call(event, {"patient_id": "PT-0"}) or []
            where = sorted({e.part for e in sent})
            ok = where == [p]
            problems += not ok
            print(f"      the mapper sends {event} to {where} {'ok' if ok else 'CONFLICT'}")
    return problems


if __name__ == "__main__":
    sys.exit(main())
