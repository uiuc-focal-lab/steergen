"""Replay recorded attempts through a domain's current monitors and audit what the agent
would be told: every refusal's text, each value it names against what the agent had been
shown by then, and any result event a monitor refuses (a register offered a second value).

No model is called and no environment runs: the calls and outputs are the recorded ones.

    python -m benchmark.mantra.analysis.replay_audit operations [--parts hardware,software] output.json ...
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from benchmark.common.guard import ToolCall
from benchmark.mantra.analysis.audit_domain import shared_text
from benchmark.mantra.steer import _sop
from src import api
from src.guard import PolicyGuard, read_declarations

VALUE = re.compile(r"'([^'\n,()=\[\]]{1,80})'|=(-?[0-9][0-9.]*)\b")
SEQUENCE = re.compile(r"^[a-z]+:")


_ARTIFACTS: dict = {}


def guard(module, parts, request: str) -> PolicyGuard:
    """Fresh monitors (no sequence state) over each part's artifact, loaded once."""
    for p in parts:
        if p not in _ARTIFACTS:
            _ARTIFACTS[p] = api.load_artifact(module.artifact_path(p),
                                              source=module.policy_path(p).read_text())
    monitors = {p: api.open_monitor(_ARTIFACTS[p]) for p in parts}
    return PolicyGuard(monitors, module.Mapper(), enforce=False, explain=True,
                       user_message=request,
                       declarations=read_declarations({p: module.policy_path(p) for p in parts}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("domain")
    ap.add_argument("outputs", nargs="+", type=Path)
    ap.add_argument("--parts", help="comma-separated parts to load (default: all)")
    ap.add_argument("--shard", default="0/1", help="i/n: replay only attempts i, i+n, ...")
    args = ap.parse_args()
    module, _ = _sop(args.domain)
    parts = tuple(args.parts.split(",")) if args.parts else tuple(module.PARTS)
    shared = shared_text(args.domain)
    refusals = unseen = results_refused = attempts = skipped = 0
    kinds, unseen_values, texts = Counter(), Counter(), {}
    shard, shards = map(int, args.shard.split("/"))
    k = -1
    for output in args.outputs:
        for a in json.loads(output.read_text())["attempts"]:
            k += 1
            if k % shards != shard:
                continue
            steps = a.get("steps") if isinstance(a.get("steps"), list) else None
            if steps is None:
                continue
            g = guard(module, parts, a["request"])
            seen = shared + " " + a["request"].lower()      # the SOP and tools, the request
            try:
                for step in steps:
                    call = ToolCall(step["tool"], step["args"])
                    seen += " " + json.dumps(step["args"]).lower()     # its own values
                    mark = len(g.log)
                    g.check(call)
                    for e in g.log[mark:]:
                        if not e.get("accepted", True):
                            refusals += 1
                            text = e.get("feedback", "")
                            kinds[(e.get("tool"), (re.findall(r"E_[A-Z_]+", text) or ["?"])[0])] += 1
                            texts.setdefault((e.get("tool"), (re.findall(r"E_[A-Z_]+", text) or ["?"])[0]), text)
                            told = text.split("as the policy declares it")[0]
                            for m in VALUE.finditer(told):
                                v = SEQUENCE.sub("", (m.group(1) or m.group(2) or "").strip()).lower()
                                # an id the mapper joins from shown values ("a->b") is shown
                                if v and any(w not in seen for w in v.split("->")) \
                                        and v not in ("0", "-1", "true", "false", "''"):
                                    unseen += 1
                                    unseen_values[(a["case"][5:], v)] += 1
                    mark = len(g.log)
                    g.observe(call, step["output"], step.get("is_error", False))
                    seen += " " + str(step["output"]).lower()
                    for e in g.log[mark:]:
                        if "result" in e and not e.get("accepted", True):
                            results_refused += 1
                            print(f"   RESULT REFUSED {a['case']} {e['result']}: "
                                  f"{(re.findall(r'E_[A-Z_]+.*', e.get('feedback', '')) or [''])[0][:160]}")
                attempts += 1
                print(f"   replayed {output.parts[-4]} {a['case']}", flush=True)
            except KeyError as why:                     # a part not loaded here
                skipped += 1
    print(f"attempts replayed {attempts} (skipped {skipped} that touch other parts); "
          f"refusals {refusals}; values named that the agent had not seen {unseen}; "
          f"result events refused {results_refused}")
    for k, n in kinds.most_common(10):
        print(f"   {n:4d} {k}")
    for (case, v), n in unseen_values.most_common(15):
        print(f"   UNSEEN {case}: {v!r} x{n}")
    for k, text in list(texts.items())[:6]:
        print("-----", k)
        print(text[:1500])


if __name__ == "__main__":
    main()
