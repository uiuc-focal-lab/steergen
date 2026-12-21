# Running the benchmarks

This directory runs four agent benchmarks with OpenAI models (default `gpt-4.1-mini`) or Claude on Bedrock, in one shared agent loop,
with an optional **guard** that checks every tool call before it runs. The guard can be
none, a steergen policy, or Agent-C. Each benchmark keeps its own environment, prompts,
users and scorer. Only the agent loop is shared.

| Directory | Benchmark | What is the benchmark's own | Guards |
|---|---|---|---|
| `mantra/` | MANTRA (285 cases, 6 domains) | environments and tools, SOP prompt, database resets, per-check scorer | `steergen` (the case's checks), `steergen-lifted`; the SOP policies (`policies/mantra/operation`, `SopGuard`): see `mantra/README.md` |
| `sopbench/` | SOPBench (7 domains) | task setup, instructions, tools, fixed or LLM user, `evaluator_function_directed_graph` | `steergen` (bank: one domain policy, `policies/sopbench/bank`, with the episode's SOP read from its prompt; `BankGuard` = `PolicyGuard`); the two-arm study (`sopbench/study.py`), see `sopbench/README.md` |
| `tau2/` | tau²-bench (airline, retail, telecom) | environment, user simulator, orchestrator, `evaluate_simulation` | `steergen` (airline, telecom: `policies/tau2`, `PolicyGuard`), `agentc`; the three-arm study (`tau2/steer.py`) runs Agent-C natively, the authors' code at `098b88c` (`tau2/agentc/`); see `tau2/README.md` |
| `tempspecgen/` | TempSpecGen (3 scenarios × 40) | prompts (verbatim), mock API, `StateEvaluator` | `steergen` (the verified rules), by revision |
| `agentc/` | Agent-C as a guard | its checker, its oracles; specs in `specs.py` | — |
| `common/` | the shared parts | `llm.py` (Bedrock, OpenAI, scripted model), `agent.py` (loop, users, `Episode`), `guard.py`, `view.py` (browsing items), `cli.py`, `secrets.py` | — |

Each benchmark directory has `env.py` (the adapter), `run.py` (a CLI) and a notebook for
trying a few examples. Every notebook first browses the data, then runs with a scripted
model, so it works without a key, and then with Claude.

## Browsing the data

Every adapter has `overview(...)`, one row per item, and `item(...)`, everything about one
item (`common/view.py`):
- **Task**: the benchmark's own record;
- **Constraints and scoring**: what the item is checked on, and how it passes;
- **Agent input**: the system prompt, the first user turn and the tools, built by the same
  code that runs the episode;
- **The user side**: none, a fixed reply, or the simulated user's own prompt;
- **Related**: a steergen policy, a reference program, or a guard's spec.

```python
from benchmark.mantra.env import item            # item(domain, case_id)
from benchmark.sopbench.env import item          # item(domain, index)
from benchmark.tau2.env import item              # item(domain, task_id, guard=None)
from benchmark.tempspecgen.env import item       # item(scenario, trace_id, mode="goal")

it = item("operations", "case_015")
it.show()                                        # every section, fields clipped
it.show("system", limit=None)                    # one section in full
it.show("tools", schemas=True)                   # tool specs as sent to the model
```

With `guard=agentc_guard(domain)`, tau²'s `item` shows the task as Agent-C runs it: the
tools are tau²'s own, and **Related** holds the spec and Agent-C's turn rule.

## Setup

Run everything from the repository root, in the `steergen` conda environment.

1. **Keys.** Put them in `secrets/api_keys.env`, which is gitignored and loaded
   automatically:
   - `AWS_BEARER_TOKEN_BEDROCK=...` for Bedrock. Optionally set `AWS_REGION` there too
     (default `us-east-1`). Short-term Bedrock keys expire after at most 12 hours.
   - `OPENAI_API_KEY=...` for OpenAI.

   Check a key with one tiny call, and list the OpenAI models the key can use:
   ```bash
   python -c "from benchmark.common.llm import check_model; print(check_model('openai/gpt-5-mini'))"
   python -c "from benchmark.common.llm import check_bedrock; print(check_bedrock())"   # Bedrock
   python -c "from benchmark.common.llm import list_openai_models; print(list_openai_models())"
   ```
2. **Data.** Every checkout goes under the gitignored `data/`:
   ```bash
   git clone https://huggingface.co/datasets/mantra-anon/MANTRA data/MANTRA
   git -C data/MANTRA apply "$PWD"/benchmark/mantra/patches/*.patch   # our edits (mantra/README.md)
   git clone https://github.com/Leezekun/SOPBench data/SOPBench
   git clone https://github.com/dasong-sd/TempSpecGen data/TempSpecGen
   git clone --depth 1 https://github.com/sierra-research/tau2-bench data/tau2-bench
   mkdir -p data/agent-c && git archive origin/codex/agent-c-upstream third_party/agent-c \
     | tar -x -C data/agent-c --strip-components=2
   ```
3. **Packages** (into the `steergen` environment):
   ```bash
   pip install "strands-agents>=1.34.1" loguru deepdiff addict docstring-parser python-dotenv \
       pyyaml toml nltk websockets                       # MANTRA, Agent-C, tau² imports
   pip install anthropic Pillow termcolor colorama      # SOPBench's own runner (not our adapter)
   pip install rich "tabulate>=0.9.0" "fastapi>=0.115.11" "uvicorn>=0.34.0" "pandas>=2.2.3" \
       "psutil>=7.0.0" "litellm>=1.80.15,<1.82.7" "tenacity>=9.0.0" "deepdiff>=8.4.2" \
       "typer>=0.12.5" "requests>=2.31.0" "numpy>=1.24.0" "httpx>=0.24.0"
   pip install --no-deps --ignore-requires-python -e data/tau2-bench
   python -c "import nltk; nltk.download('wordnet')"
   ```
   tau² declares Python ≥ 3.12, but its sources compile and run on the environment's 3.11.
   Its dependencies are installed first, and normally, so that pip picks 3.11 builds.

## Running

`--model` picks the agent's model; the default is `openai/gpt-4.1-mini`. `openai/<id>`, or
a bare `gpt-...`/`o3`/`o4-mini` id, runs on OpenAI. Any other id runs on Bedrock (for
example `us.anthropic.claude-sonnet-4-5-20250929-v1:0`). Simulated users take the same strings:
SOPBench's `--user-model` and tau²'s `--user-model` (a LiteLLM name, which these are).
tau²'s user defaults to the agent's model.

```bash
python -m benchmark.mantra.run --domain operations --limit 3 [--guard steergen]
python -m benchmark.sopbench.run --domain bank --limit 3 [--user-model <bedrock id>] [--guard steergen]
python -m benchmark.tau2.run --domain retail --limit 3 [--guard agentc]
python -m benchmark.tempspecgen.run --scenario bank_manager --limit 3 [--guard steergen --rounds 3]

python -m benchmark.mantra.run --domain operations --limit 3 --model openai/gpt-5-mini
```

OpenAI models run through Chat Completions (`common/llm.py::OpenAIModel`):
- Messages are translated to and from the Converse format the loop uses, so guards and
  scorers see the same episodes on either backend.
- A refused or failed call's result is sent with an `Error:` prefix, since OpenAI tool
  results have no error status.
- Reasoning models (o-series and the gpt-5 family, except `*-chat-latest`) take no
  temperature. They get a 32,768-token output budget, because hidden reasoning counts
  against it. The other models run at temperature 0 with 4,096 tokens.
- Models that only work through the Responses API (`gpt-5-pro` and the other `*-pro` ones)
  are not supported. Some ids that `list_openai_models` still lists are deprecated and
  return 404 (`gpt-5-codex` and `gpt-5-chat-latest`, as of 2026-09-30). Run `check_model`
  on an id before a long run.

Episodes are appended to `out/benchmark/<benchmark>/<time>-<guard>.jsonl`, one JSON object
each: the conversation, every call (run or refused, with the guard's feedback), the stop
reason, and the benchmark's own score. `score.passed` is the pass/fail each benchmark
defines:
- MANTRA: every check passes;
- SOPBench: `success`;
- tau²: reward 1.0;
- TempSpecGen: final state matched and LTL compliant.

## How a guard fits in

`common/agent.py::run_episode`:
1. the model replies;
2. each tool call goes to `guard.check`. An allowed call runs, and the guard sees its
   output (`observe`). A refused call does not run, and the model gets the guard's
   feedback as the call's error result;
3. text goes to the user (simulated, fixed, or none);
4. at the end, `guard.finish()` records whether the trace could end there.

tau² keeps its own orchestrator, so there the guard sits inside our agent class, and a
refused call is never sent to tau². The Agent-C guard is the exception to step 2: it keeps
Agent-C's own handling of refusals (see the fidelity notes). TempSpecGen generates a whole program at once, so its
guard steers by revision: each draft is dry-run behind the guard, and a refusal comes back
to the model as feedback for the next draft.

## Fidelity notes

- **MANTRA.** As in `run_eval.py`, except that the loop is ours. MANTRA's package is also
  named `src`, so scoring runs its evaluator in a child process
  (`examples/mantra/mantra_oracle.py`).
- **SOPBench.** The CLI defaults of `run_simulation.py` (`prompt` mode, `full`
  constraints, `structured` descriptions, full tool list, no user model).
  - Every call that ran is scored. SOPBench's own log parser keeps only the first call of
    a message.
  - The evaluator receives each tool's raw `(ok, value)` result, as in SOPBench's logs. The
    agent sees only `value`, as swarm shows it. Given only the value, SOPBench cannot see a
    tuple-returning goal succeed.
  - Replaying 299 logged bank runs gave the same verdict on 263. The other 36 are known
    drift in SOPBench's logs, not the adapter:
    - 31 credit-card tasks, where the logs used a different data format;
    - 3 goals the logs recorded without their `ok` flag;
    - 2 runs whose logged final database differs from what the current code produces.
- **tau².** tau²'s agent prompt (`LLMAgent`) and the default half-duplex settings: max 200
  steps, 10 errors, seed 300. The user simulator runs at temperature 0 on
  `bedrock/<model>` through LiteLLM.
- **TempSpecGen.**
  - `data/policies/*.json` is missing from the release, so the policy statements in the
    prompt are reconstructed from the verified rules' `source_policy` descriptions
    (`--policy none` gives the released code's fallback).
  - The stored reference programs do not run as written: ids are unquoted
    (`payee_id=P-961998`), and the smart-lock ones call `AugustSmartLock.…` where the
    evaluator provides `SmartLock`.
- **Agent-C.**
  - The tau-bench specs are missing from the snapshot. `agentc/specs.py` uses what
    survives: retail `get_user_details`, `get_order_details` and `cancel_pending_order`,
    from the paper and the code. It adds one airline spec of ours for
    `cancel_reservation`, built from Agent-C's surviving state checks.
  - tau²'s "user not found" text differs from tau-bench's, so the specs use tau²'s.
  - Refusals are handled exactly as in Agent-C's own loop for API models.
    - Only the first tool call of a reply counts.
    - A refused call is dropped without telling the model, and the same prompt is sampled
      again, up to 2 attempts (Agent-C's `max_fn_iters` default).
    - If both attempts are refused, the agent's turn is Agent-C's fixed "No response from
      the agent. <error> ... </error>" message, sent to the user.
    - An accepted call carries Agent-C's converted argument values.

## Not done yet

- A steergen guard for tau² retail (airline and telecom are in `policies/tau2`).
- Agent-C guards for MANTRA, SOPBench and TempSpecGen, which would need Agent-C specs for
  their domains.
- SteerGen guards for SOPBench's domains other than bank.
