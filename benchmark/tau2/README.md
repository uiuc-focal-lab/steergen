# tau² airline, retail and telecom: no guard, SteerGen, Agent-C

**The whole benchmark** (`full.py`): every task of the three domains' `base` splits (airline 50,
retail 114, telecom 114), three arms, agent gpt-4.1-mini in every arm, tau²'s user simulator on
gpt-4.1. See "The full study" below.

The earlier tau² study (`codex/tau2-agentc-comparison`: airline pilot v4, telecom v2) rebuilt
on the repository's current design: the benchmark-independent `src.guard.PolicyGuard`, a
mapper per domain, and policies written in the idiom of `policies/mantra/operation`. Agent-C
is a separate design, run exactly as the earlier study ran it. Same tasks, seeds, models and
budgets; three arms; API calls and cost recorded for every simulation.

| File | What it is |
|---|---|
| `env.py` | tau²'s environment, user simulator, orchestrator and evaluator, with `GuardedAgent` (our model, tau²'s own agent prompt and tools, the guard inside the agent). |
| `guard.py` | `Tau2Guard`: `PolicyGuard` over a domain's policies; compiled artifacts under `out/tau2/`. |
| `airline.py`, `retail.py`, `telecom.py` | The mappers: calls and tool results -> events of `policies/tau2/<domain>/*.policy`. |
| `full.py` | The whole benchmark: the frozen configuration, the preflight, the resumable runner, the report. |
| `audit.py` | The final audit, no model: the agent's side reads no task, reward or database; the policies' quotes match the documents; no refusal tells the agent anything it was not shown (tau²'s published trajectories of every domain, and the recorded runs); fresh state per simulation; one agent interface across the GuardedAgent arms. |
| `judges.py` | The independent violation judge of every domain, belonging to no arm: retail's and airline's (policy.md's rules the tools do not enforce, read off tau²'s database), and telecom's (`judge.py`). |
| `steer.py` | The plan, one simulation per arm, the resumable runner, the report. |
| `usage.py` | API calls, tokens and cost, counted the same way in every arm, for the agent and the user simulator. |
| `agentc/` | The Agent-C arm, unchanged from the earlier study: `native.py` (loads the authors' code at the pinned commit), `bridge.py` (tau² transport) and `evaluation.py`, byte-identical to the earlier study's (but for one shim in `bridge.py` for an Agent-C author-code gap, below), with `gate.py` holding the one function `evaluation.py` imports (verbatim); `worker.py` (the earlier worker's Agent-C path, one simulation per process, plus read-only accounting); `validate.py` (its offline checks). |
| `judge.py` | The telecom violation judge (main_policy.md's write rules, read off tau²'s database), belonging to no arm; `judges.py` dispatches to it. |
| `validate.py` | The offline checks: design invariants, admissibility, probes, the scripted dry run, replay of the earlier study's trajectories; `all` also runs `agentc/validate.py`. |

The policies and how they see a run: `policies/tau2/README.md`.

## The arms

| Arm | Agent | Guard |
|---|---|---|
| `baseline` | `GuardedAgent` | `Tau2Guard(enforce=False)`: record-only. Every call runs; what the monitors would have refused is logged. |
| `steergen` | `GuardedAgent` | `Tau2Guard(enforce=True)`. |
| `agentc` | tau²'s `LLMAgent` (built by tau²'s `build_orchestrator`), its generation replaced by the authors' closed-model routine | Agent-C's own checker and DSL specs (`098b88c`). |

**Shared by all three.** tau²'s user simulator (temperature 0), orchestrator and evaluator, the
same tasks, seeds and budgets, and tau²'s agent system prompt. The baseline and SteerGen agents
get tau²'s tools (the report checks the two agree); Agent-C is its own design and keeps its
own `action_confirmed` tool on retail and airline (its τ-bench specs require a recorded
confirmation before every write; its telecom specs have none), executed by the orchestrator and
left out of tau²'s database replay only, exactly as before. Nothing of Agent-C is given to the
other arms.

**Steering.** The agent generates freely. A call the monitors refuse never reaches tau²: the
agent receives the monitors' own output as that call's result and generates again
(`GuardedAgent`, up to `steer.RETRIES` = 2 refusals in a row; run1 ran 5). A temporal refusal (S4/S5)
carries steergen's feedback: why, the valid next actions now, and where the
refused action can still go: possible now with other values, impossible in this sequence, or
the accepted paths (up to 5, of minimal length; `k_max` 3, 4 for the airline reservation part) after which it becomes possible.
A refusal at S3 names the condition or the value and how to fix it; at S3b (a false
`well_formed`) it also quotes the event's declaration, with the policy's comments on each field.
Result events in a path are named by the tool that shows them. Nothing is written for the
agent by hand, per rule or per benchmark. The `guidance`/`outlook` before a proposal
(anticipatory steering) is not used.

**Feedback ablation** (`steergen-noexplain`, not a fourth design). The `steergen` arm with
`Tau2Guard(explain=False)` (`PolicyGuard`'s `explain`, the same switch as MANTRA's
`--no-explain`): the same monitors refuse the same calls, and a refused call still never
reaches tau², but its result is only the fixed line "Refused by the policy monitor; the call was
not executed." The agent decides its next route by itself. The monitors' full output stays in
the record (`monitor_refusals`, `monitor_log`), so every refusal can still be checked to be
temporal and to carry a path or a verdict; the report's integrity table also checks that no
refusal told the agent more than the fixed line. The two SteerGen arms are identical up to a
simulation's first refusal, so only simulations with a refusal compare the feedback; the report
puts them side by side, with each arm's repeated refusals (the same tool refused again) and
turns that ran out of attempts. Agent-C is unchanged: its own design never tells the model why.

```bash
python -m benchmark.tau2.steer --domain airline --all --set strong20 --seeds 0 \
    --arms baseline steergen steergen-noexplain agentc --folder results/tau2-steered/<folder>
python -m benchmark.tau2.steer --domain telecom --all --set strong20 --seeds 0 \
    --arms baseline steergen steergen-noexplain agentc --folder results/tau2-steered/<folder>
python -m benchmark.tau2.steer --report results/tau2-steered/<folder>
python -m benchmark.tau2.headline results/tau2-steered/<folder>
```

The headline run and its traces: `results/tau2-headline20.md`.

**Agent-C** runs as its authors run it with closed models (arXiv 2512.23738, Algorithm 3,
Gen-Call-Reprompt): the model proposes; only the first tool call counts; a call the checker
refuses is dropped and the same prompt re-sampled, up to `steer.RETRIES` = 2 times (`max_fn_iters`
3; run1 ran 5 attempts), without telling the model
why; if every attempt is refused, the turn is the routine's own fixed message. The authors'
retail/airline code base (τ-bench) serves airline, their τ² fork serves telecom, and the
adapter's disclosed compatibility changes are the earlier study's: a failed identity lookup
recorded in τ-bench's words, an omitted optional argument filled with τ²'s declared default
(telecom `limit`), UNKNOWN from the solver making the simulation invalid.

**An Agent-C author-code gap (not a defect of this setup).** The authors' closed-model routine
re-samples a malformed proposal (an unknown tool, a missing argument, a null value, an argument
it cannot convert), but has no check for an argument the tool does not have: its type check
then raises `KeyError` and the whole simulation ends. In the full study gpt-4.1-mini proposed
such a call on retail task 29 (an extra argument named after an order id). In the other arms
the same malformed call reaches tau², which returns an error, and the agent continues. The
adapter treats it as what the authors' code already calls an incomplete call
(`bridge.AgentCBridge._extra_arguments_are_incomplete`): dropped, the same prompt re-sampled,
counted against `max_fn_iters`, recorded per simulation (`agentc_unknown_arguments`) and
counted in the report's integrity table. The authors' code, specs and checker are unchanged.
One simulation per process, under the Agent-C runtime (`AGENTC_PYTHON`; its checker imports
NLTK and Gensim and resets Z3's global memory). Its model calls go through LiteLLM at
temperature 0, the GuardedAgent arms' through the OpenAI SDK at temperature 0 (4096 output
tokens): the same model and endpoint.

**Plan** (`steer.PLAN`): airline guard 1, 2, 5, 9 and complete 8, 11, 19 (100 steps, 10
errors); telecom guard G1, G2 and complete C3, C4, C5 (200 steps, 10 errors); seeds 0, 1, 2;
agent and user `gpt-4.1-2025-04-14` at temperature 0. 3 arms x 12 tasks x 3 seeds = 108
simulations. Arm order rotates with the task and seed; a failed simulation is set aside in
`failed/` (never scored, never dropped) and retried on the next run.

**Metrics.** Task completion is tau²'s `reward` (retail's also includes tau²'s natural-language
assertions) with `db`, the database check, beside it. Policy enforcement is the independent
judge's (`judges.py`, every domain, every arm): the successful calls that broke a rule the
domain policy states and the tools do not enforce, read off tau²'s database (which no guard
reads), and the violation-free share. The judges are written from the policy documents'
sentences, not from `policies/tau2`; on every base task's completed reference they find nothing
(`validate judge`), and on the earlier runs they flag a subset of what SteerGen's monitors flag
(never a SteerGen-arm simulation). The count of calls SteerGen's monitors would refuse is kept
beside it (zero for SteerGen by construction, so not a comparison). Each arm's own refusals are
counted under its own specification and are not comparable across systems.

**API calls and cost** (`usage.py`), per simulation, for the agent and for the user simulator
separately: API calls, input / cached input / output tokens, and cost from one price table for
every arm (gpt-4.1: $2.00 / $0.50 / $8.00 per million tokens, the repository's convention in
`benchmark/mantra/baseline.py`), plus the cost LiteLLM reports where it reports one (Agent-C,
the user simulator). Every model call counts: a SteerGen proposal that was refused, and every
Agent-C resample. The agent's calls are counted where they are made (`CountingModel` around the
GuardedAgent model; every raw response the Agent-C bridge records); the user simulator's from
the raw responses tau² keeps on each user message. The report gives agent and user calls and
cost per arm, partition and task.

```bash
python -m benchmark.tau2.validate all                     # no model: must exit 0
python -m benchmark.tau2.steer --domain airline --all --folder results/tau2-steered/<run>
python -m benchmark.tau2.steer --domain telecom --all --folder results/tau2-steered/<run>
python -m benchmark.tau2.steer --report results/tau2-steered/<run>
python -m benchmark.tau2.steer --domain airline --arm steergen --task 1 --seed 0   # one
```

`OPENAI_API_KEY` must be set (the runner refuses to start without it). The tau² checkout is the
earlier study's (`5bfa7e3`), on `PYTHONPATH`. Agent-C needs its runtime (`AGENTC_PYTHON`) and
the authors' code: the local branch `codex/agent-c-098b88c` (tree `d5aa855e`, identical to the
public upstream). The upstream ships no licence, so the branch stays local. In a fresh clone:
`git fetch --no-tags https://github.com/uiuc-arc/agent-c.git 098b88c77d13b91d6495b1d25d6b133be886e1db`
then `git branch codex/agent-c-098b88c 098b88c77d13b91d6495b1d25d6b133be886e1db`.

## The full study

```bash
# the pinned tau² checkout and the steergen runtime (as in the earlier study's rerun.sh)
export STEERGEN_RUNTIME=/opt/homebrew/Caskroom/miniforge/base/envs/steergen-runtime
export TAU2=/Users/hrishismac/Documents/FOCAL_MMT_QEA/steergen_tau2_rerun_dependencies/tau2-bench
export PATH="$STEERGEN_RUNTIME/bin:$PATH" PYTHONPATH="$TAU2/src" TAU2_DATA_DIR="$TAU2/data"
export OPENAI_API_KEY=...

python -m benchmark.tau2.validate all       # offline; must exit 0
python -m benchmark.tau2.audit              # offline; must exit 0
python -m benchmark.tau2.full --check       # preflight; no model call
python -m benchmark.tau2.full --domain airline --limit 3   # a paid pilot, same folder
python -m benchmark.tau2.full --all         # everything; resumable
python -m benchmark.tau2.full --report      # report and headline table
```

**Three arms, nothing else.** The baseline (gpt-4.1-mini, record-only guard); SteerGen
(gpt-4.1-mini behind the enforcing guard, told the monitors' own output after a refused call:
`PolicyGuard` as it is defined, with steergen's feedback and accepted paths, nothing written per
task or per benchmark); Agent-C (gpt-4.1-mini under the authors' closed-model routine,
Gen-Call-Reprompt: a refused proposal is re-sampled against the authors' DSL specs; not their
constrained-decoding path for open models). The feedback ablation (`steergen-noexplain`) of the
earlier headline run is not part of this study; `full.py` refuses any other arm list.

**The feedback ablation on airline** (`full.py --ablation`, `ABLATION`), on the revised
airline policies: one arm, `steergen-noexplain`, run on its own after the three-arm airline study
(`results/tau2-steered/airline-v2`) on the same code, and paired with that study's baseline and
SteerGen records task by task. It is `STUDY` with that one arm and nothing else changed (model,
user simulator, seed 0, two retries, budgets, the pinned tau² and Agent-C, policies, mapper,
judge); `audit` checks it starts with the same budget and a guard that explains nothing. A
refused call's result is the fixed line only (`env.FIXED_LINE`) -- for a temporal refusal, a
binding refusal ("How to fix") and a call the mapper cannot place alike -- and the monitors'
full output stays in the record. Records go to `results/tau2-steered/airline-v2-noexplain`
(`study.json` holds `ABLATION`; a folder made with another configuration is refused).

```bash
python -m benchmark.tau2.full --ablation --domain airline --limit 3   # a paid pilot
python -m benchmark.tau2.full --ablation --domain airline             # all 50; resumable
python -m benchmark.tau2.full --ablation --report    # the three arms side by side, sign tests
```

**Airline on GPT-5.4 mini** (`full.py --gpt54mini`, `GPT54`): a study of its own, three arms
in one folder (`results/tau2-steered/airline-v2-gpt54mini`) -- the baseline, SteerGen with the
monitors' feedback, SteerGen without it -- on every airline task, seed 0. Only the agent model
changes, in every arm: `gpt-5.4-mini-2026-03-17`, OpenAI's pinned snapshot. As a reasoning model
it takes no temperature, and no reasoning effort is set (the API's default). Everything else is
`STUDY`'s: the user simulator (gpt-4.1, temperature 0), two retries, the budgets, the pinned
tau², the policies, the mapper, the judge, and the feedback exactly as `PolicyGuard` defines it.
Its prices are in `usage.PRICES` (OpenAI's model page: $0.75 input, $0.075 cached input,
$4.50 output per million tokens; reasoning tokens are output tokens). `audit` checks it starts
its three arms on that model with the same budget, SteerGen with and without the feedback.

```bash
python -m benchmark.tau2.full --gpt54mini --domain airline --limit 3   # a paid pilot
python -m benchmark.tau2.full --gpt54mini --domain airline             # all 50; resumable
python -m benchmark.tau2.full --gpt54mini --report    # report, headline, paired sign tests
```

**The same retry budget in every arm that refuses**: three proposals per turn, the first and
two retries (SteerGen's `GuardedAgent(max_refusals=2)`, Agent-C's `max_fn_iters=3`); the
baseline never refuses and runs with the same setting. `audit` checks the budgets `run_one`
starts each arm with; the report counts any Agent-C record that ran with another.

**One tool call at a time** (every domain policy: "You should only make one tool call at a
time"). When the model writes several calls in one message, `GuardedAgent` runs them in order,
each checked by the guard after the results of the earlier ones were observed; nothing is asked
of the model in between. It was added during the full study: before it, the calls of a message
were all checked before any ran, so a later call was judged on facts its own message was
changing (retail task 41: an address change accepted in the same message as the item change
that forbids it). Agent-C is unaffected (its routine keeps one call per proposal), and so is the
baseline (nothing refused, the same results). `full.supersede` moved every SteerGen record made
before it on which it could have mattered (any refusal, or a call the monitors refuse when the
trajectory is replayed in order; no outcome is read) to `superseded/`, with the reason, and the
run made them again; the report counts any SteerGen simulation where a call ran that the
monitors refuse given the results before it (must be 0).

**What the harness remembers.** Each simulation gets a new guard, mapper and monitors. Within a
simulation a mapper keeps only what a rule compares a call with, all of it from results the
agent was shown in that simulation (airline: per reservation, the fields of its last result,
`airline.Seen`; the users looked up; flight routes and statuses shown); `audit memory` checks
every remembered value against the conversation. Nothing of it is told to the agent: the agent
gets the monitors' verdict on its own call.

**A fidelity note on Agent-C** (its specs are not changed): its airline bag allowance gives a
gold member 3 free bags per business passenger, where policy.md:94 says 4, so it refuses a
correct booking for a gold business passenger with a fourth free bag.

`full.STUDY` freezes the configuration: arms `baseline`, `steergen`, `agentc`; agent
`gpt-4.1-mini-2025-04-14` in every arm; user simulator `gpt-4.1-2025-04-14`; temperature 0;
seed 0; 2 retries after a refusal in every arm that refuses; each domain's budgets (airline and
retail 100 steps, telecom 200, 10 errors). It is stored in the results folder
(`results/tau2-steered/full/study.json`) on the first run, and a run with another configuration
refuses to add to it. Records are partitioned by one rule for every task: `guard` when its
reference makes no write, `complete` otherwise (the reference is read for this label only).

The preflight checks what `validate all` cannot: the tau² on the import path is the pinned
checkout (`5bfa7e3`; a newer checkout at `FOCAL_MMT_QEA/tau2-bench` has other data and is
refused), `TAU2_DATA_DIR` is its data, Agent-C's runtime and the authors' code at `098b88c` are
reachable, the OpenAI key is set, and every domain's compiled monitors match their policies.

## Validation (no model)

`python -m benchmark.tau2.validate all`:

- **design**: the invariants the setup relies on, checked on the policy sources, the mappers
  and the compiled artifacts: no compiler warnings (every label read, every event labelled);
  only result events bind registers (S3 refusals, a false `well_formed` or a read of an unbound
  register, reach the agent with the condition and the fix); and only their labels occur under a past operator (no
  rule looks back at a call); the mappers' result events are exactly the ones the policies
  declare, and every call event is a tool of the domain; no state owes anything before `End`;
  and from a fresh sequence every constrained call is possible within `k_max` events, so a
  refusal can always list its paths.
- **admissible**: every base task's reference solution, completed with the steps the
  policies prescribe, replayed through the enforcing guard in tau²'s environment: airline
  50/50, retail 113/114, telecom 114/114 accepted. Retail 64's reference exchanges a *pending*
  order, which tau²'s own tool rejects (an error, no change); the policy refuses that call too,
  and the reference's next call runs (the earlier study recorded the same verdict, and Agent-C
  refuses the same call).
- **judge**: the independent judges on every completed reference: no violation and no diverged
  replay on airline 50/50, retail 114/114, telecom 114/114.
- **probes**: one forbidden trace per rule (A2, A3, A5–A10; R1–R3, R5, R9–R11; T1, T3–T5),
  each refused by a temporal refusal that lists accepted paths or says the action is
  impossible; and accept-controls, each of which must run: the same cancel by the
  reservation's own user, an airline-cancelled past-dated flight once its status was seen
  (before or after the reservation), a change to a reservation booked in the same
  conversation; on retail, the customer's own cancel after reading the order, their own
  address change, the same customer found by both lookups, an address and then a payment change
  of one pending order.
- **dryrun**: the whole stack (`steer.run_one`, `GuardedAgent`, the guard, tau²'s orchestrator
  and evaluator, the accounting) with a scripted agent: enforcing blocks the forbidden cancel
  with steering and keeps the database (db 1.0); record-only lets it run (db 0.0) and logs it;
  every model call is counted. On retail (task 34): an address change before the order was
  read is refused with steering, the agent reads the order and the change runs (db 1.0);
  without the explanation the same repair runs after the fixed line only; record-only runs it
  at once and logs it.
- **Agent-C** (`agentc/validate.py`, under its runtime): its admissibility replay of every base
  task's reference through the authors' checker, completed with the steps Agent-C's protocol
  prescribes, reproduces the earlier study's recorded verdict on every task: airline 41/50
  (refused 7, 15, 16, 17, 22, 30, 32, 33, 44, each traced there to Agent-C's own predicates),
  retail 111/114 (refused 46, 47, 64), telecom 114/114. Its worker runs end to end with scripted replies and passes the earlier
  dry run's checks (on airline the confirmation is one auxiliary call, kept in the trajectory
  and left out of the database replay; three replies, three API calls); its agent has the same
  system prompt as the GuardedAgent arms and their tools plus its own `action_confirmed`
  (airline). Each check and domain runs in its own process.

The report (`steer --report`) opens each domain with an integrity table that must read 0
(apart from the last row) for its numbers to mean anything: result events the monitor
rejected (it would be out of step with the trace), non-temporal refusals, solver UNKNOWNs,
temporal refusals with no path or verdict, baseline calls refused, telecom judge replays
that diverged.

`python -m benchmark.tau2.validate replay --study <earlier results>` replays the earlier
study's recorded trajectories through a record-only guard. On its baseline trajectories the
new guard flags exactly the simulations the old gate flagged: airline 11 of 21, telecom 3 of 15
(21/21 and 15/15 agree), and the flagged airline runs are exactly the guard runs that failed
tau²'s database check. On Agent-C's airline trajectories it flags exactly the three forbidden
certificates Agent-C allowed (task 2 twice, task 5 once).

## What changed from the earlier study

| | Earlier (`examples/tau2`, `53189fd`) | Now |
|---|---|---|
| Guard | the experiment's own gate (`gate.py`) | `src.guard.PolicyGuard` with a mapper |
| Facts | read from tau²'s database before the call | only tool results the agent was shown, as result events |
| Commit | the call's event after the tool succeeded | the call on acceptance (`PolicyGuard`); what happened arrives as result events |
| Refusals | R1/R2-style rules refused at S3 (binding), with a diagnostic only | every policy refusal temporal, with paths |
| Registers | identity (`user`, `customer`) | facts no tool changes; refusals no completion can repair say so (data-aware, S5) |
| Sequences | reservation + conversation; telecom one conversation | one per entity (reservation, user; customer, line, bill), no replay between them |
| Agent | tau²'s `LLMAgent`, gate in the orchestrator | baseline, SteerGen: `GuardedAgent` (our model, tau²'s prompt and tools), refused calls never reach tau²; Agent-C: unchanged |
| Confirmation tool | Agent-C's, given to every arm | Agent-C's arm only (its own design); baseline and SteerGen have tau²'s tools |
| Cost | agent API calls and LiteLLM cost | agent and user simulator: calls, tokens, cost at one price table |

Consequences to keep in mind when comparing numbers:

- A rule whose facts are only visible through a read now requires the read: cancelling needs
  the reservation shown (as before), and also its grounds (24 h, business, insurance; or a
  status result showing the flight cancelled by the airline); resuming a line needs its
  details and the customer's bills shown; a certificate needs the disruption shown by
  `get_flight_status`. policy.md says the agent "must make sure the rules apply before calling
  the API", and every tau² reference passes (admissible above).
- The Agent-C arm is the earlier study's, unchanged. Its earlier numbers are still not pooled
  with these: SteerGen's policies and the other arms' agent loop changed, and the baseline and
  SteerGen arms no longer carry Agent-C's confirmation tool.
