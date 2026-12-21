"""Baseline vs steered vs the no-feedback ablation, per case, for one MANTRA environment.

Reads the stored runs (no model is called):

- `baseline`:  `results/mantra/<env>/<model>/<date>/output.json`, harness `shared`;
- `steered`:   `results/mantra-steered/...`, harness `steered` (the monitors' feedback shown);
- `noexplain`: `results/mantra-steered-noexplain/...`, harness `steered-noexplain` (the same
  refusals, the agent told only that the call was refused).

By default each arm is the newest complete run of that model (`steer.latest_run`: every case
present, folders with `INVALID.txt` skipped); `folders` pins any arm to a folder.

    from benchmark.mantra.analysis.compare import load, table, indices, show_case
    runs = load("operations", ["gpt-4.1"])
    t = table(runs)
    indices(t, "gpt-4.1", "steer_wins")      # steered passes, baseline and ablation fail
    show_case(runs, "gpt-4.1", "case_005")    # the three traces, refusals with feedback
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from ..baseline import RESULTS, bare, failed, from_episode, load_output, write_output
from ..steer import KNOWN_ISSUES, NOEXPLAIN, STEERED, latest_run, suite_cases

ROOT = RESULTS.parents[1]
#: arm -> (results root, harness name in output.json)
ARMS = {"baseline": (RESULTS, "shared"),
        "steered": (STEERED, "steered"),
        "noexplain": (NOEXPLAIN, "steered-noexplain")}
#: Where `rerun(..., save=True)` stores its attempts, apart from the suite runs.
RERUNS = ROOT / "results" / "mantra-reruns"
#: What the agent loop puts before a refusal's feedback (`benchmark/common/agent.py`).
REFUSED = "Refused by the policy monitor; the call was not executed."

#: Ways a case can come out, by whether each arm passes every MANTRA check.
KINDS = {
    "steer_wins": "steered passes; baseline and no-feedback ablation both fail",
    "feedback_wins": "steered passes; no-feedback ablation fails (baseline either way)",
    "beats_baseline": "steered passes; baseline fails (ablation either way)",
    "ablation_only": "no-feedback ablation passes; steered fails",
    "broken": "baseline passes; steered fails",
    "steer_fails": "steered fails (every failing case)",
    "all_fail": "all three arms fail",
    "score_wins": "steered's check score is above both baseline's and the ablation's",
}


# -- loading --------------------------------------------------------------------------------


def load(env: str, models: list[str], folders: dict | None = None) -> dict:
    """{(arm, model): run} for every arm that has a run; `folders` maps (arm, model) to a
    folder (relative to the repository root, or absolute) to use instead of the newest."""
    folders = folders or {}
    runs = {}
    for model in models:
        for arm, (root, harness) in ARMS.items():
            pinned = folders.get((arm, model))
            if pinned:
                folder = Path(pinned) if Path(pinned).is_absolute() else ROOT / pinned
                data = load_output(folder)
                if data is None:
                    raise FileNotFoundError(f"no output.json in {folder}")
                data["folder"] = folder
            else:
                data = latest_run(env, model, root=root, harness=harness)
            if data is not None:
                data["env"], data["arm"], data["harness_name"] = env, arm, harness
                runs[(arm, bare(model))] = data
    return runs


def folders_used(runs: dict) -> pd.DataFrame:
    return pd.DataFrame([{"arm": arm, "model": model,
                          "folder": str(Path(d["folder"]).relative_to(ROOT)),
                          "attempts": len(d["attempts"])}
                         for (arm, model), d in runs.items()])


def attempt(runs: dict, arm: str, model: str, case: str, n: int = 1) -> dict | None:
    data = runs.get((arm, bare(model)))
    if data is None:
        return None
    return next((a for a in data["attempts"] if a["case"] == case and a["attempt"] == n
                 and a["harness"] == data["harness_name"]), None)


# -- the per-case table ---------------------------------------------------------------------


def table(runs: dict, cases: list[str] | None = None) -> pd.DataFrame:
    """One row per (model, case) of the cases the policies cover (`suite_cases`, or
    `cases`): each arm's pass, score, calls and refusals, and the known MANTRA case issue."""
    rows = {}
    for (arm, model), data in runs.items():
        covered = set(cases or suite_cases(data["env"]))
        for a in data["attempts"]:
            if a["harness"] != data["harness_name"] or a["attempt"] != 1 \
                    or a["case"] not in covered:
                continue
            r = rows.setdefault((model, a["case"]), {
                "model": model, "case": a["case"],
                "known_issue": KNOWN_ISSUES.get((data["env"], a["case"]), "")})
            r[f"{arm}_pass"] = a["passed"]
            r[f"{arm}_score"] = a["score"]
            r[f"{arm}_checks"] = f"{a['checks_passed']}/{a['checks']}"
            r[f"{arm}_calls"] = len(a.get("calls") or a["steps"])
            if arm != "baseline":
                r[f"{arm}_refused"] = len(a.get("refusals", []))
    t = pd.DataFrame(rows.values()).set_index(["model", "case"]).sort_index()
    t["outcome"] = [outcome(r) for _, r in t.iterrows()]
    return t


def outcome(r) -> str:
    """A short label: which arms pass (B baseline, S steered, N no-feedback)."""
    marks = [k for k, arm in (("B", "baseline"), ("S", "steered"), ("N", "noexplain"))
             if r.get(f"{arm}_pass") is True]
    return "+".join(marks) or "none"


def accuracy(t: pd.DataFrame) -> pd.DataFrame:
    """Accuracy (every check passes) and MANTRA's avg check score, per model and arm."""
    out = []
    for model, g in t.groupby(level="model"):
        for arm in ARMS:
            if f"{arm}_pass" not in g:
                continue
            ok = g[f"{arm}_pass"].dropna().astype(bool)
            out.append({"model": model, "arm": arm, "cases": len(ok), "passed": int(ok.sum()),
                        "accuracy %": round(100 * ok.mean(), 1),
                        "avg score %": round(100 * g[f"{arm}_score"].mean(), 1),
                        "refused calls": int(g[f"{arm}_refused"].sum())
                        if f"{arm}_refused" in g else 0})
    return pd.DataFrame(out).set_index(["model", "arm"])


def _mask(g: pd.DataFrame, kind: str) -> pd.Series:
    def p(arm):
        col = f"{arm}_pass"
        return g[col].fillna(False).astype(bool) if col in g else pd.Series(False, g.index)
    b, s, n = p("baseline"), p("steered"), p("noexplain")
    if kind == "score_wins":
        sc = lambda arm: g.get(f"{arm}_score", pd.Series(-1.0, g.index)).fillna(-1.0)  # noqa: E731
        return (sc("steered") > sc("baseline")) & (sc("steered") > sc("noexplain"))
    return {"steer_wins": s & ~b & ~n, "feedback_wins": s & ~n, "beats_baseline": s & ~b,
            "ablation_only": n & ~s, "broken": b & ~s, "steer_fails": ~s,
            "all_fail": ~b & ~s & ~n}[kind]


def indices(t: pd.DataFrame, model: str, kind: str, *, known: bool = True) -> list[str]:
    """The case ids of `model` of one `kind` (see KINDS). `known=False` leaves out the
    cases with a known MANTRA case issue."""
    g = t.xs(bare(model), level="model")
    m = _mask(g, kind)
    if not known:
        m &= g["known_issue"] == ""
    return list(g.index[m])


def kinds_table(t: pd.DataFrame) -> pd.DataFrame:
    """Per model and kind: how many cases, and which."""
    rows = []
    for model in t.index.get_level_values("model").unique():
        for kind, what in KINDS.items():
            ids = indices(t, model, kind)
            rows.append({"model": model, "kind": kind, "meaning": what, "n": len(ids),
                         "cases": ", ".join(c.removeprefix("case_") for c in ids)})
    return pd.DataFrame(rows).set_index(["model", "kind"])


# -- one case, every arm --------------------------------------------------------------------


def _short(text, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " …"


def calls_of(a: dict) -> list[dict]:
    """Every call of an attempt in order: tool, args, allowed, what the agent saw, and for
    a refusal the monitors' own explanation (`monitor`), which the no-feedback ablation
    recorded but did not show."""
    if not a.get("calls"):                     # baseline: every call ran
        return [{"tool": s["tool"], "args": s["args"], "allowed": True,
                 "seen": s["output"], "error": failed(s), "monitor": ""} for s in a["steps"]]
    told = iter(e for e in a.get("monitor_log", [])
                if "tool" in e and not e.get("accepted", True))
    out = []
    for c in a["calls"]:
        if c["allowed"]:
            out.append({"tool": c["tool"], "args": c["args"], "allowed": True,
                        "seen": c["output"], "error": False, "monitor": ""})
            continue
        entry = next(told, {})
        out.append({"tool": c["tool"], "args": c["args"], "allowed": False,
                    "seen": f"{REFUSED}\n{c['output']}".strip(), "error": True,
                    "monitor": entry.get("feedback", "")})
    return out


def checks_md(a: dict, checks: list[dict] | None = None) -> list[str]:
    """Every MANTRA check of the case, ✓ or ✗ for this attempt, with the failure's detail.
    Without the case's check list only the failed ones can be named, so only those appear."""
    bad = {f["index"]: f for f in a["failed_checks"]}
    if checks is None:
        if not bad:
            return []
        return ["", "**Failed checks:**"] + [
            f"- {f['index']}: {f['check']}" + (f" ({f['detail']})" if f.get("detail") else "")
            for f in bad.values()]
    lines = ["", f"**Checks ({a['checks_passed']}/{a['checks']} passed):**"]
    for ch in checks:
        f = bad.get(ch["index"])
        lines.append(f"- {'✗' if f else '✓'} {ch['index']}: {ch['text']}"
                     + (f" ({f['detail']})" if f and f.get("detail") else ""))
    return lines


def trace_md(a: dict, title: str, *, full: bool = False, feedback: bool = True,
             checks: list[dict] | None = None) -> str:
    """One attempt as Markdown: verdict, the call table, each refusal's text (what the agent
    was told and, if it differs, the monitors' full explanation), then every check."""
    if a is None:
        return f"### {title}\n\n*No stored attempt.*\n"
    calls = calls_of(a)
    head = (f"### {title} · {'PASS' if a['passed'] else 'FAIL'} "
            f"{a['checks_passed']}/{a['checks']} · {len(calls)} calls, "
            f"{sum(not c['allowed'] for c in calls)} refused"
            + ("" if a["ended_with_done"] else " · no `done`")
            + (f" · error: {_short(a['error'], 120)}" if a.get("error") else ""))
    lines = [head, ""]
    if calls:
        lines += ["| # | Call | Monitor | Output, or what the agent was told |",
                  "|---|---|---|---|"]
        for i, c in enumerate(calls, 1):
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
            seen = c["seen"] if full else _short(c["seen"], 300)
            mark = "**refused**" if not c["allowed"] else ("ran ⚠" if c["error"] else "ran")
            lines.append(f"| {i} | `{c['tool']}({_short(args, 200)})` | {mark} | "
                         f"{seen.replace('|', '/').replace(chr(10), ' ')} |")
    else:
        lines.append("*No tool call.*")
    if feedback:
        for i, c in enumerate(calls, 1):
            if c["allowed"]:
                continue
            lines += ["", f"**Refusal at call {i}** `{c['tool']}`: the agent was told", "",
                      "```text", c["seen"], "```"]
            if c["monitor"] and c["monitor"].strip() not in c["seen"]:
                lines += ["", "<details><summary>the monitors' explanation "
                          "(recorded, not shown to the agent)</summary>", "", "```text",
                          c["monitor"], "```", "", "</details>"]
    if a.get("final_text"):
        lines += ["", f"**Final reply.** {_short(a['final_text'], 600)}"]
    lines += checks_md(a, checks)
    return "\n".join(lines) + "\n"


def case_md(runs: dict, model: str, case: str, *, arms=tuple(ARMS), full: bool = False,
            feedback: bool = True) -> str:
    """Every arm's attempt at one case, one after another."""
    env = next(iter(runs.values()))["env"]
    some = next((a for arm in arms if (a := attempt(runs, arm, model, case))), None)
    try:                                   # the case's own checks, to show the passed ones too
        checks = case_spec(env, case)["checks"]
    except Exception:                      # no MANTRA case files: name the failed ones only
        checks = None
    lines = [f"## {env} {case} · {bare(model)}", ""]
    if some:
        lines += [f"**Request.** {some['request']}", ""]
    if (env, case) in KNOWN_ISSUES:
        lines += [f"**Known MANTRA case issue:** {KNOWN_ISSUES[(env, case)]}", ""]
    for arm in arms:
        lines.append(trace_md(attempt(runs, arm, model, case), arm, full=full,
                              feedback=feedback, checks=checks))
    return "\n".join(lines)


# -- reruns ---------------------------------------------------------------------------------


def rerun(env: str, model: str, case: str, arm: str, *, save: bool = False,
          max_steps: int = 40) -> dict:
    """Run one case again in one arm (calls the model). With `save`, the attempt is stored
    under `results/mantra-reruns/<arm>/<env>/<model>/<date>/`, never in a suite folder, so
    it changes no table above. Same-domain runs must not overlap: call this sequentially."""
    from benchmark.common.llm import make_model

    from ..env import run_case
    from ..steer import run_steered

    folder = RERUNS / arm / env / bare(model) / time.strftime("%Y-%m-%d")
    if arm in ("steered", "noexplain"):
        return run_steered(env, case, model=model, max_steps=max_steps,
                           explain=arm == "steered", save=save, folder=folder)
    if arm != "baseline":
        raise ValueError(f"unknown arm {arm!r}: one of {list(ARMS)}")
    agent = make_model(f"openai/{bare(model)}")      # as baseline.run_shared: temperature 0
    episode = run_case(env, case, model=agent, guard="none", max_steps=max_steps)
    prior = load_output(folder) if save else None
    attempts = prior["attempts"] if prior else []
    record = from_episode(env, case, 1 + sum(a["case"] == case for a in attempts), episode)
    record["usage"] = dict(agent.usage)
    if save:
        write_output(folder, env, model, prior["run"] if prior else {"harnesses": ["shared"]},
                     attempts + [record])
    return record


def stored_reruns(env: str) -> list[dict]:
    """Every attempt saved by `rerun(..., save=True)` for `env`, newest folder last."""
    out = []
    for f in sorted(RERUNS.glob(f"*/{env}/*/*/output.json")):
        data = json.loads(f.read_text())
        arm = f.relative_to(RERUNS).parts[0]
        out += [{**a, "arm": arm, "model": data["model"], "folder": str(f.parent)}
                for a in data["attempts"]]
    return out


# -- where two arms differ ------------------------------------------------------------------


def case_spec(env: str, case: str) -> dict:
    """The case as MANTRA defines it (no arm sees anything but the request): its checks in
    words, the initial state, and the SOP sections it and each check come from."""
    from ..env import ROOT as MANTRA, describe, load_case

    c = load_case(env, case)
    tc = json.loads((MANTRA / "test_suites" / env / "cases" / case / "test_case.json")
                    .read_text())
    prov = tc.get("provenance") or {}
    per_check = prov.get("per_check_chunks") or {}
    ids = tc.get("check_ids") or [f"check_{i:03d}" for i in range(len(c.checks))]
    return {"request": c.scenario_text, "initial_state": tc.get("initial_state") or {},
            "sections": prov.get("scenario_chunks") or [],
            "checks": [{"index": i, "text": describe(ch),
                        "sections": per_check.get(ids[i], []) if i < len(ids) else []}
                       for i, ch in enumerate(c.checks)]}


def differing(t: pd.DataFrame, model: str, a: str, b: str = "steered") -> pd.DataFrame:
    """The cases of `model` where arms `a` and `b` disagree on passing, with who won."""
    g = t.xs(bare(model), level="model")
    pa = g[f"{a}_pass"].fillna(False).astype(bool)
    pb = g[f"{b}_pass"].fillna(False).astype(bool)
    d = g[pa != pb]
    cols = [f"{a}_checks", f"{b}_checks"] + [f"{x}_refused" for x in (a, b) if f"{x}_refused" in g]
    out = d[cols + ["known_issue"]].copy()
    out.insert(0, "winner", [b if ok else a for ok in pb[pa != pb]])
    return out


def task_text(runs: dict, model: str, case: str, arms=tuple(ARMS)) -> str:
    """The task: request, known issue, initial state, SOP sections, then every MANTRA check
    with whether each arm's run satisfied it, and per arm the verdict and final reply."""
    env = next(iter(runs.values()))["env"]
    spec = case_spec(env, case)
    got = {arm: attempt(runs, arm, model, case) for arm in arms}
    lines = [f"Request: {spec['request']}"]
    if (env, case) in KNOWN_ISSUES:
        lines.append(f"Known MANTRA case issue: {KNOWN_ISSUES[(env, case)]}")
    if spec["initial_state"]:
        lines.append(f"Initial state: {json.dumps(spec['initial_state'], ensure_ascii=False)}")
    if spec["sections"]:
        lines.append(f"SOP sections: {', '.join(spec['sections'])}")
    lines += ["", f"Checks (columns: did each arm's run satisfy it)",
              f"      {'  '.join(f'{arm[:9]:>9}' for arm in arms)}"]
    for ch in spec["checks"]:
        marks = []
        for arm in arms:
            a = got[arm]
            bad = {f["index"] for f in a["failed_checks"]} if a else None
            marks.append(f"{'-' if a is None else ('NO' if ch['index'] in bad else 'yes'):>9}")
        lines.append(f"  {ch['index']:>2}  {'  '.join(marks)}   {ch['text']}")
    lines.append("")
    for arm in arms:
        a = got[arm]
        if a is None:
            lines.append(f"{arm:<9} (no stored attempt)")
            continue
        calls = calls_of(a)
        lines.append(f"{arm:<9} {'PASS' if a['passed'] else 'FAIL'} "
                     f"{a['checks_passed']}/{a['checks']}, {len(calls)} calls, "
                     f"{sum(not c['allowed'] for c in calls)} refused"
                     + ("" if a["ended_with_done"] else ", no `done`")
                     + (f", error: {_short(a['error'], 120)}" if a.get("error") else ""))
        if a.get("final_text"):
            lines.append(f"          final reply: {_short(a['final_text'], 400)}")
    return "\n".join(lines)


def _call_text(c: dict, n: int) -> str:
    args = json.dumps(c["args"], ensure_ascii=False, sort_keys=True)
    mark = "  [REFUSED]" if not c["allowed"] else ("  [tool error]" if c["error"] else "")
    return f"{n:>2}. {c['tool']} {args}{mark}"


def _verdict(text: str) -> str:
    """The lines of a refusal that say why: its first line and the E_ codes."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    keep = lines[:1] + [l for l in lines[1:] if l.startswith("E_")]
    return " | ".join(keep)


def sequence_text(a: dict, title: str, *, feedback: str = "short", limit: int | None = 200) -> str:
    """Every call of one attempt, numbered, refused ones marked; under a refusal what the
    agent was told (`feedback`: "short", "full" or "none") and, if the agent was told
    nothing more, the monitors' explanation it did not see."""
    if a is None:
        return f"{title}: no stored attempt"
    calls = calls_of(a)
    lines = [f"{title} ({len(calls)} calls)"]
    if not calls:
        lines.append("   (no tool call)")
    for n, c in enumerate(calls, 1):
        lines.append("  " + _call_text(c, n))
        if c["allowed"] or feedback == "none":
            if c["allowed"] and limit:
                lines.append(f"        -> {_short(c['seen'], limit)}")
            continue
        told = c["seen"].removeprefix(REFUSED).strip()
        if told:
            text = told if feedback == "full" else _verdict(told)
            lines += [f"        told: {l}" for l in text.splitlines()]
        else:
            lines.append(f"        told: {REFUSED} (nothing more)")
            if c["monitor"]:
                text = c["monitor"] if feedback == "full" else _verdict(c["monitor"])
                lines += [f"        (monitors, not shown: {l})" for l in text.splitlines()]
    return "\n".join(lines)


def _arg_changes(x: dict, y: dict) -> str:
    return "; ".join(f"{k}: {json.dumps(x.get(k), ensure_ascii=False)} -> "
                     f"{json.dumps(y.get(k), ensure_ascii=False)}"
                     for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k))


def diff_text(a: dict | None, b: dict | None, name_a: str, name_b: str, *,
              context: bool = False) -> str:
    """The calls of two attempts aligned (difflib on tool, arguments and whether the call
    was refused), printed where they differ: `-` only in `name_a`, `+` only in `name_b`,
    `~` the same tool with other arguments or another verdict, `= (n calls)` runs both
    share (`context=True` lists them). Numbers are each arm's call numbers."""
    import difflib

    xs = list(enumerate(calls_of(a), 1)) if a else []
    ys = list(enumerate(calls_of(b), 1)) if b else []
    key = lambda c: (c[1]["tool"], json.dumps(c[1]["args"], sort_keys=True),  # noqa: E731
                     c[1]["allowed"])
    sm = difflib.SequenceMatcher(None, [key(c) for c in xs], [key(c) for c in ys],
                                 autojunk=False)
    w = max(len(name_a), len(name_b))
    lines, differ = [f"Diff {name_a} -> {name_b}"], 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            if context:
                lines += [f"  = {'both':<{w}}  {_call_text(c, n)}" for n, c in xs[i1:i2]]
            else:
                lines.append(f"  = ({i2 - i1} call(s) the same in both)")
            continue
        left, right = xs[i1:i2], ys[j1:j2]
        while left or right:            # the same tool on both sides: one changed call
            if left and right and left[0][1]["tool"] == right[0][1]["tool"]:
                (n, x), (m, y) = left.pop(0), right.pop(0)
                what = _arg_changes(x["args"], y["args"])
                if x["allowed"] != y["allowed"]:
                    what = "; ".join(filter(None, [what, "ran -> refused" if x["allowed"]
                                                   else "refused -> ran"]))
                lines += [f"  ~ {name_a:<{w}}  {_call_text(x, n)}",
                          f"    {name_b:<{w}}  {_call_text(y, m)}",
                          f"    {'':<{w}}  differs in: {what or 'the tool result'}"]
            elif left and not any(c["tool"] == left[0][1]["tool"] for _, c in right):
                n, x = left.pop(0)
                lines.append(f"  - {name_a:<{w}}  {_call_text(x, n)}")
            else:
                m, y = right.pop(0)
                lines.append(f"  + {name_b:<{w}}  {_call_text(y, m)}")
            differ += 1
    if not differ:
        lines.append("  (the same calls, with the same arguments and verdicts, in the same order)")
    return "\n".join(lines)


def pair_text(runs: dict, model: str, case: str, a: str, b: str = "steered", *,
              feedback: str = "short", limit: int | None = 200, context: bool = False) -> str:
    """Two arms on one case: each arm's call sequence, then their diff."""
    x, y = attempt(runs, a, model, case), attempt(runs, b, model, case)
    return "\n\n".join([sequence_text(x, a, feedback=feedback, limit=limit),
                        sequence_text(y, b, feedback=feedback, limit=limit),
                        diff_text(x, y, a, b, context=context)])
