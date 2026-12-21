# MANTRA: baselines and steered runs

Two kinds of run on MANTRA's `operations` and `sneaky-sasquatch` domains, both in the shared
agent loop (`benchmark/common/agent.py`, temperature 0 for OpenAI models without reasoning):

- **baseline** (`baseline.py`): the agent alone, no guard, no policy;
- **steered** (`steer.py`): the same agent behind the SOP policies. A call is checked by the
  monitors before it runs; a refused call never reaches the environment, and the agent sees
  the monitor's feedback as the call's error result. `done` is refused while a sequence still
  owes an action.

The score is MANTRA's own: per case, the fraction of its checks that pass (`avg check
score`, what MANTRA's `run_eval.py` reports as `overall_avg_score`), and whether all pass
(`accuracy`, the share of cases that pass every check).

## Files

| File | What it is |
|---|---|
| `env.py` | MANTRA's environment, tools, SOP prompt, database reset, evaluator. |
| `baseline.py` | Baseline runs (`--harness shared`, the default, or MANTRA's `run_eval.py` verbatim with `--harness mantra`); results layout; trace flags; costs. |
| `operation.py` | The operations **mapper**: the user's request, each call and each result as events of `policies/mantra/operation/`, and `SopGuard` (`src.guard.PolicyGuard` bound to it). |
| `steer.py` | Steered runs, one case or a whole suite, and the delta over the baseline. |
| `baseline_analysis.ipynb` | Accuracy per model, failing cases, an iterator over them, steered reruns of chosen cases. |
| `open_models/` | The same study with a local open-weight agent (Qwen3-8B on vLLM, `vllm/qwen3-8b`): setup, server and runner. See its README. |

The guard (`src/guard.py`) is benchmark-independent. What the agent is told is only the
monitors' output (`api.render` of a refusal, `api.guidance` at `done`), with result events
named by the tool that reports them, and one fixed message for a call the mapper cannot
place (a missing argument, or a value outside what the tool's schema declares). The mapper
never sees a monitor.

## Setup

From the repository root, in the `steergen` conda environment:

```bash
source /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh && conda activate steergen
git clone https://huggingface.co/datasets/mantra-anon/MANTRA data/MANTRA     # once
git -C data/MANTRA apply "$PWD"/benchmark/mantra/patches/*.patch            # once, see below
echo "OPENAI_API_KEY=..." >> secrets/api_keys.env                            # gitignored
python -m benchmark.mantra.baseline --list-models                            # check the key
```

**Local changes to the dataset.** `data/` is not versioned, so our edits to MANTRA are kept as
patches against its commit `315cf61` in `patches/`:
`sneaky-sasquatch-skip-test.patch` adds the `skip_test(patient_id, test_name, reason)` tool
(reason `prev_run` or `manual_override`) with its registry entry, instructions and the cases
that use it; `cabin-safety-case-062.patch` makes case 062 expect `notify_pic_of_unruly_passenger`.
To refresh a patch after editing the dataset:
`git -C data/MANTRA diff --full-index 315cf61 -- environments/sneaky-sasquatch test_suites/sneaky-sasquatch > benchmark/mantra/patches/sneaky-sasquatch-skip-test.patch`.

**One run per domain at a time.** MANTRA keeps one database directory per domain and every
case resets it, so two runs of the same domain would overwrite each other's data mid-case.
`env.py` takes a lock on the domain; a second process fails at once. Different domains may
run in parallel.

## The policies' compiled monitors

The first steered run compiles the three operations policies and saves them in
`out/mantra/operation/` (gitignored). They are reused while the policy text and the
explanation depth (`operation.K_MAX`, 3 for every part) are unchanged, and rebuilt
otherwise. The explanation tables are built in `operation.WORKERS` (8) processes:

| Part | Time to build at k_max=3 |
|---|---|
| software | ~1 min |
| hardware | ~20 min |
| travel | ~3.5 h (about 8 h in one process) |

To build them ahead of a run, in the background:

```bash
nohup caffeinate -i python -c "from benchmark.mantra.operation import open_monitors; open_monitors()" \
    > out/build_operations.log 2>&1 &
```

## Baselines

```bash
python -m benchmark.mantra.baseline --model gpt-4.1 --domains operations       # all 47 cases
python -m benchmark.mantra.baseline --model gpt-4.1 --sample 8                 # a pilot, both domains
python -m benchmark.mantra.baseline --model gpt-4.1 --ids case_014 case_034    # chosen cases
python -m benchmark.mantra.baseline --show results/mantra/operations/gpt-4.1/<date>            # summary
python -m benchmark.mantra.baseline --show results/mantra/operations/gpt-4.1/<date> case_014   # one trace
```

Results: `results/mantra/<domain>/<model>/<date>[-n]/` with `output.json` (every attempt, its
steps, MANTRA's checks, tokens, cost), `traces.md` (readable traces) and `raw/`. A run with
another configuration on the same day gets `-n`; the same configuration resumes.

## Steered runs

```bash
# One case (prints the verdict and every call, refused ones with the monitor's feedback):
python -m benchmark.mantra.steer operations case_014 gpt-4.1

# The whole suite, then the delta over the latest complete baseline of the same model:
python -m benchmark.mantra.steer --suite operations gpt-4.1
python -m benchmark.mantra.steer --suite operations gpt-4.1-mini     # after the first finishes
```

Results: `results/mantra-steered/<domain>/<model>/<date>[-n]/` with `output.json`,
`traces.md`, and `delta.md` / `delta.json`: accuracy and average check score with and
without steering, the cases steering fixed and broke, and the known MANTRA case problems
(cases no agent following the SOP can pass), marked but not left out. A suite run with a
folder argument (`--suite operations gpt-4.1 <folder>`) finishes an interrupted run there.

From Python, without the CLI:

```python
from benchmark.mantra.steer import run_steered, replay_baseline, delta
record = run_steered("operations", "case_030", model="gpt-4.1", save=False)  # costs model calls
refusals = replay_baseline("operations", attempt)       # free: a baseline trace through the monitors
```

## Results so far (operations, one attempt per case, temperature 0)

| Model | Baseline accuracy | Steered accuracy | Delta | Avg check score |
|---|---|---|---|---|
| gpt-4.1 | 55.3% (26/47) | 63.8% (30/47) | +8.5 pp | 82.3% → 86.4% |
| gpt-4.1-mini | 48.9% (23/47) | 66.0% (31/47) | +17.0 pp | 83.5% → 88.5% |

About 15 of the 47 cases cannot be passed by any agent that follows the SOP (MANTRA's data
or checks contradict the SOP or each other; `steer.KNOWN_ISSUES` and
`examples/mantra/sop/NOT_ENCODED.md`), so 32/47 is the ceiling for a SOP-faithful agent.
