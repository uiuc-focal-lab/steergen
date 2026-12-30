# MANTRA on a local open-weight model (Qwen3-8B)

The MANTRA study of `benchmark/mantra/README.md` — baseline, SteerGen with the monitors'
feedback, SteerGen without it — with the agent an open-weight model served on a GPU of the
lab server instead of an OpenAI model. Nothing of the study changes but the agent: the same
loop (`benchmark/common/agent.py`), the same SOP policies and `PolicyGuard`, the same MANTRA
checkout and scorer, 40 model calls per case. The model runs as its authors intend: thinking,
with its own sampling settings.

The agent is `vllm/<served name>` (`benchmark/common/llm.py::VLLMModel`): vLLM's
OpenAI-compatible server, reached through the same message translation as `OpenAIModel`, so
the guard and the scorer see the same episodes. Results go where the OpenAI runs' go, under
the served name: `results/mantra/<domain>/qwen3-8b/…`, `results/mantra-steered/<domain>/qwen3-8b/…`,
`results/mantra-steered-noexplain/<domain>/qwen3-8b/…`.

| File | What it is |
|---|---|
| `setup.sh` | Once: the `steergen` conda environment with MONA built into it, a separate `vllm` environment, MANTRA at commit `315cf617` (the one every earlier MANTRA run used), and the server's address and key in `secrets/api_keys.env`. Rerunnable. |
| `serve.sh` | The vLLM server for Qwen3-8B on one GPU, listening on 127.0.0.1 only, with an API key. Refuses a GPU someone else is using. |
| `run.sh` | The three arms per domain, one after another; resumable; writes a manifest of the setup first. |

## Models

`serve.sh` has one preset per model, each set as its model card says (`PRESET=...`):

| Preset | Weights (shared cache, pinned) | Tool-call parser | Context | Thinking-mode sampling |
|---|---|---|---|---|
| `qwen3-8b` (default) | `Qwen/Qwen3-8B` `b968826d` | `hermes` | 40,960 | its `generation_config.json`: temperature 0.6, top-p 0.95, top-k 20 |
| `qwen3.5-9b` | `Qwen/Qwen3.5-9B` `c2022362`, text only | `qwen3_coder` | 262,144 | none shipped, so set on the server: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 1.5, 32,768 output tokens |
| `qwen3.5-27b` | `Qwen/Qwen3.5-27B` (not in the cache: ~56 GB, two GPUs) | `qwen3_coder` | 262,144 | as 9B |

```bash
PRESET=qwen3.5-9b GPU=1 PORT=8012 benchmark/mantra/open_models/serve.sh
PORT=8012 MODEL=vllm/qwen3.5-9b benchmark/mantra/open_models/run.sh operations cabin-safety sneaky-sasquatch
```

Qwen3.5 needs no YaRN for cabin-safety: its native context holds the SOP.

## MANTRA's patches

Sneaky-sasquatch's policies assume the dataset edits kept in `benchmark/mantra/patches/` on
`main` (`skip_test` and its cases; cabin-safety case 062's check), applied to the checkout
once, as `benchmark/mantra/README.md` says. Every run's manifest records the MANTRA commit it
used. A run folder marked `INVALID.txt` is never resumed or chosen as the latest run.

## Choices

- **Weights.** Qwen3-8B from the server's shared Hugging Face cache
  (`/share/huggingface/transformers/hub/models--Qwen--Qwen3-8B`), pinned to snapshot
  `b968826d`, bf16, nothing downloaded. Another model: `MODEL_PATH=… SERVED_NAME=… serve.sh`
  and `MODEL=vllm/<served name> run.sh`.
- **Run as intended: thinking on.** Qwen3 thinks by default, and the agent leaves it so. The
  request sets no sampling and no output limit, so the model's own `generation_config.json`
  applies (temperature 0.6, top-p 0.95, top-k 20, as the model card recommends for thinking)
  and a turn may think as long as the context allows. As the model card asks for multi-turn
  use, a turn's reasoning is never fed back; it is kept in the trace (a `reasoningContent`
  block of the assistant message) for analysis. `vllm/qwen3-8b+nothink` turns thinking off,
  with the card's sampling for that mode (temperature 0.7, top-p 0.8, top-k 20), and is
  stored apart.
- **Sampled, so not repeatable.** Unlike the earlier gpt-4.1-mini runs at temperature 0, two
  runs of a case differ, as with the gpt-5.4-mini tau² runs. Compare arms over several runs
  (`run.sh` again on another day makes a new folder per arm), not one.
- **Tool calls.** vLLM parses Qwen3's tool calls with the `hermes` parser and splits the
  reasoning off the reply with `qwen3`.
- **Context.** 40,960 tokens, the model config's own limit (32,768 native plus room for
  thinking), for operations (system prompt and tools 3,867 tokens, by Qwen's tokenizer) and
  sneaky-sasquatch (4,783). Cabin-safety's is 28,788, which leaves too little for 40 turns, so
  it is served with Qwen's static YaRN at factor 2 (65,536 tokens, `YARN=2 serve.sh`), under
  its own name `qwen3-8b-yarn64k`: its results are stored apart and never mixed with the
  native model's. A case whose conversation still outgrows the context ends with the server's
  error, recorded in the attempt as any agent error is.
- **Cost.** Local: `cost_usd` is empty; tokens are still counted.

## Running

On the server (`ssh focal`), from `~/steergen`, with the VPN up:

```bash
benchmark/mantra/open_models/setup.sh                    # once (~30 min)
tmux new -s qwen                                          # everything below inside tmux
nvidia-smi                                                # pick a free GPU
GPU=0 benchmark/mantra/open_models/serve.sh               # window 1; ready at "Application startup complete"
```

The steered arms need the policies' compiled monitors. The first steered run builds any
that are missing; operations' travel policy takes ~3.5 h, so build them ahead, while the
baselines run (window 2):

```bash
conda activate steergen
python -c "from benchmark.mantra.steer import monitors; [monitors(d) for d in ('operations', 'sneaky-sasquatch', 'cabin-safety')]" \
    2>&1 | tee out/build_monitors.log
```

Then the study (window 3; one domain per window to run domains in parallel):

```bash
benchmark/mantra/open_models/run.sh operations sneaky-sasquatch      # native context
ARMS=baseline benchmark/mantra/open_models/run.sh operations         # one arm
python -m benchmark.mantra.steer operations case_014 vllm/qwen3-8b   # one case, printed
```

Cabin-safety, on a second GPU and port (its own server, its own model name):

```bash
YARN=2 PORT=8012 GPU=1 benchmark/mantra/open_models/serve.sh
PORT=8012 MODEL=vllm/qwen3-8b-yarn64k benchmark/mantra/open_models/run.sh cabin-safety
```

Each steered suite ends with `delta.md` beside its `output.json`: accuracy and check score
against the same model's latest complete baseline, cases fixed and broken, and MANTRA's known
case problems marked.
