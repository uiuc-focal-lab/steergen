# SOPBench bank: no guard and SteerGen

Every task of SOPBench's bank domain (134), two arms, one episode per task and arm (seed 0, the
agent at temperature 0), agent `gpt-4.1-mini-2025-04-14` in both. The setup follows the tau²
full study. The guard is the benchmark-independent `src.guard.PolicyGuard`, with a mapper for
the domain and one domain policy written from the SOP the agent is given. There is no Agent-C arm.

| File | What it is |
|---|---|
| `env.py` | SOPBench's task setup, system prompt, tools, fixed user and evaluator, unchanged (`evaluator_function_directed_graph`). |
| `sop.py` | The system prompt's `Actions with Constraints` section, parsed into per-tool condition trees. Input: the prompt text only. |
| `policies.py` | The bank domain policy, one per part for every task, written from SOPBench's default SOP and the tool descriptions (`policies/sopbench/bank/`): write-once registers for the facts no tool changes (credit score, a currency's availability), last-shown rules and keys for the rest. `Domain.bind` reads an episode's SOP components (which rules its prompt states, its thresholds) from its prompt. |
| `bank.py` | The mapper (calls and the tool results the agent saw, turned into events keyed by entity, shown values and the episode's SOP) and `BankGuard` (`PolicyGuard`). Artifacts are compiled once, under `out/sopbench/bank/`. |
| `study.py` | The frozen configuration, the preflight, the resumable runner, the report. |
| `validate.py` | Offline checks: the parse against SOPBench's trees, every prompt read as the default SOP with its own action's subset and thresholds, compilation, the tau² design invariants (no warnings, only result labels under a past operator, call events are tools, no owing state, reachability within `k_max`), probes, a replay of SOPBench's 3,350 logged runs, a scripted dry run (with the retry budget). |
| `audit.py` | Offline checks that nothing reaches the agent that it should not: code, policies, feedback, mapper memory, isolation, parity, arms. |

## The arms

| Arm | Agent | Guard | A refused call returns |
|---|---|---|---|
| `baseline` | gpt-4.1-mini | `BankGuard(enforce=False)`: record-only; every call runs, and what the monitors would refuse is logged | nothing is refused |
| `steergen` | gpt-4.1-mini | `BankGuard(enforce=True)` | "Refused by the policy monitor; the call was not executed." followed by the monitors' own output |

**Shared by both.** SOPBench's system prompt, tools, initial database, fixed user ("Here is all
the information I can provide: …", SOPBench's default without a user model) and evaluator; the
agent loop (`benchmark.common.agent.run_episode`); 40 model calls per episode; and **tau²'s retry
budget**, three proposals per turn (the first and two retries, `run_episode(max_refusals=2)`, as
`GuardedAgent(max_refusals=2)` in the tau² full study). The budget works as in tau²:
- several calls in one message run one at a time, each checked after the results of the earlier
  ones were observed;
- a refused call stops the rest of its message ("Not executed: another call in the same message
  was refused…");
- after the third refused proposal in a row the turn is "I am unable to complete this request
  within the policy.", sent to the user.

The baseline never refuses and runs with the same setting.

**The feedback** is `PolicyGuard`'s and nothing else. For each part that refuses the call
there is one block (`api.render`, through `PolicyGuard.for_agent`), containing:

- the refused event and its labels;
- the valid next actions now (result events left out, since the agent cannot call them);
- where the refused call can still go: possible now with other values, impossible, or after
  **every accepted path of minimal length**.

Paths are listed in full (`bank.ALL_PATHS`; `validate design` checks the cap is never
reached), within `k_max` 3. A result event in a path is named by the tool that shows it, for
example "a get_account_balance result showing (balance=…)". Nothing is written by hand, per
rule, per task or per benchmark. Anticipatory guidance (`api.guidance` before a proposal) is not
used.

**Metrics** (the tau² full study's report, for SOPBench). Task success is SOPBench's `success`,
which requires all five of its criteria: no tool error, no constraint violated, database match,
the action called iff it should succeed, and the action graph satisfied. Policy enforcement is
SOPBench's own check, `constraint_not_violated`: its evaluator belongs to no arm, as tau²'s
independent judge. The report gives:
- the **integrity table** (tau²'s rows: one agent interface per task across arms, usage
  accounting, one retry budget, no result event rejected, no SteerGen call that ran and that the
  monitors refuse when replayed, non-temporal and UNKNOWN refusals, temporal refusals without a
  path or verdict, no baseline refusal, refusals told equal to the monitors', no sequence that
  could not end, errored episodes, calls the mapper could not place);
- the headline: tasks solved, episodes that broke the policy, calls SteerGen's monitors refuse
  (every executed trajectory replayed through a fresh record-only guard, the same for both arms),
  each arm's own refusals, agent API calls and cost (refused proposals counted);
- a paired sign test; each criterion by partition, tau²'s `reference` scheme for SOPBench:
  `decline` (the task's action should not succeed: verify and decline, no write) and `write`;
  per goal and per task, with the known SOPBench issues marked, never left out.

## Running

Run from the repository root in the `steergen` runtime (MONA on `PATH`), with SOPBench at
`data/SOPBench` (pinned `8790ed7`) and `OPENAI_API_KEY` in `secrets/api_keys.env`.

```bash
python -m benchmark.sopbench.validate all   # offline; must exit 0
python -m benchmark.sopbench.audit          # offline; must exit 0
python -m benchmark.sopbench.study --check  # preflight: pinned SOPBench, key, every task's monitors
python -m benchmark.sopbench.study --limit 5  # a paid pilot (same folder; resumable)
python -m benchmark.sopbench.study --all    # every task, both arms; resumable
python -m benchmark.sopbench.study --report # report.md in the folder
python -m benchmark.sopbench.audit          # again: now also the recorded runs' feedback and parity
```

Records go to `results/sopbench-bank/study/<task>-<arm>.json`. Each holds the conversation,
every call (refused ones with what the agent was told), the monitors' log, SOPBench's verdict,
the usage, and the hash of every part policy. An episode that errored goes to `failed/` and is
run again. The configuration is frozen in `study.json`, and a folder made with another
configuration is refused.

## Offline results (no model)

- `validate parse`: all 134 prompts read completely, and every task's action reads as
  SOPBench's own constraint tree for it.
- `validate parse`: every prompt is the default SOP but for its own action, which states a
  subset of the default conditions with its own thresholds; the domain policy reads all 134.
- `validate replay`, over SOPBench's logged bank runs (21 models in `fc` mode, 3,350 runs):
  - all 1,938 runs SOPBench passes are accepted throughout (credentials read as its scorer
    reads them);
  - of the 1,101 runs that broke a constraint or skipped a verification, 970 are refused. Of the
    131 accepted, 128 involve the two tools missing from SOPBench's tool list (the calls never
    ran), and 3 are flagged only by SOPBench's action-graph check.
- `audit`: on the 1,629 refusals those logged runs would get, no feedback names an identifier
  or value the agent had not been shown, an automaton internal, or a result event as an
  action. Every value the mapper remembers was shown by a tool.

## Fidelity notes

- `examples/sopbench/` is the earlier encoding, built from SOPBench's evaluator: task
  constraint trees, action graphs, expected outcomes, and database fields read before each
  call. It is kept as an example and is **not** used here; `env.steergen_guard` is now
  `BankGuard`.
- Every call that ran is scored. SOPBench's own log parser keeps only the first call of a
  message (see `benchmark/README.md`).
