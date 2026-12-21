"""The AgentSpec baseline on MANTRA: the rules an LLM wrote for the domain
(`benchmark.agentspec.generate`, in `policies/mantra/agentspec/<domain>/`), enforced before every
tool call by `benchmark.agentspec.guard.AgentSpecGuard`, in the shared agent loop. A rule that
fires stops the episode (AgentSpec's `stop`); the call does not run.

    python -m benchmark.mantra.agentspec <domain> <model> <folder> <attempts> <case>... [--reasoning-effort=X]

Each attempt is recorded as the steered runs record theirs (`steer.run_steered`): the baseline's
record plus `calls` (every call, the stopped one with the rule that stopped it), `refusals`, and
`monitor_log` (every check: the rule that fired, and any predicate that raised), with harness
`agentspec`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from benchmark.agentspec.generate import OUT as RULES
from benchmark.agentspec.guard import AgentSpecGuard
from benchmark.common.secrets import load_secrets

from .baseline import agent_id, bare, cost, default_effort, from_episode, load_output, write_output
from .env import load_case, run_case

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "mantra-agentspec"
HARNESS = "agentspec"


def run_agentspec(domain: str, case_id: str, *, model: str, folder: Path | None = None,
                  max_steps: int = 40, reasoning_effort: str | None = None,
                  save: bool = True) -> dict:
    from benchmark.common.llm import make_model

    g = AgentSpecGuard.from_folder(RULES / domain, load_case(domain, case_id).scenario_text)
    effort = default_effort(model, reasoning_effort)
    agent = make_model(agent_id(model), **({"reasoning_effort": effort} if effort else {}))
    episode = run_case(domain, case_id, model=agent, guard=g, max_steps=max_steps)
    folder = folder or RESULTS / domain / bare(model) / time.strftime("%Y-%m-%d")
    prior = load_output(folder)
    attempts = prior["attempts"] if prior else []
    record = from_episode(domain, case_id, 1 + sum(a["case"] == case_id for a in attempts),
                          episode)
    calls = episode.to_dict()["calls"]
    record.update(
        harness=HARNESS,
        calls=[{"tool": c["name"], "args": c["input"], "allowed": c["allowed"],
                "output": c["output"] if c["allowed"] else c["feedback"]} for c in calls],
        refusals=[{"tool": c["name"], "args": c["input"], "feedback": c["feedback"]}
                  for c in calls if not c["allowed"]],
        monitor_log=g.log, usage=dict(agent.usage), cost_usd=cost(model, agent.usage))
    if save:
        config = prior["run"] if prior else {"harnesses": [HARNESS],
                                             "rules": str((RULES / domain).relative_to(ROOT))}
        if effort and not prior:
            config["reasoning_effort"] = effort
        write_output(folder, domain, model, config, attempts + [record])
    return record


def main() -> None:
    effort = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--reasoning-effort=")),
                  None)
    args = [a for a in sys.argv[1:] if not a.startswith("--reasoning-effort=")]
    domain, model, folder, attempts, *cases = args
    load_secrets()
    for case_id in cases:
        for _ in range(int(attempts)):
            r = run_agentspec(domain, case_id, model=model, folder=Path(folder),
                              reasoning_effort=effort)
            print(f"  {domain} {case_id} #{r['attempt']}: {'PASS' if r['passed'] else 'fail'} "
                  f"{r['checks_passed']}/{r['checks']} stop={r['stop']}", flush=True)


if __name__ == "__main__":
    main()
