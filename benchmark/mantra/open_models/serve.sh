#!/usr/bin/env bash
# Serve an open-weight model with vLLM's OpenAI-compatible server, for `vllm/<name>` agents
# (README.md in this directory). Run it in its own tmux window; it stays in the foreground.
# The address and key are secrets/api_keys.env's (setup.sh writes them); the server listens
# on 127.0.0.1 only.
#
#   GPU=0 serve.sh                                   Qwen3-8B (the default preset)
#   PRESET=qwen3.5-9b GPU=1 PORT=8012 serve.sh       Qwen3.5-9B
#   PRESET=qwen3.5-27b GPU=0,1 PORT=8013 serve.sh    Qwen3.5-27B, over two GPUs
#
# Each preset is the model as its model card says to run it: the weights (pinned to one
# revision of the server's shared Hugging Face cache), vLLM's tool-call and reasoning parsers,
# the context, and the thinking-mode sampling. The sampling is the server's default
# (`generation_config.json`, or `--override-generation-config` for a model that ships none),
# so the agent sends none of its own (`benchmark/common/llm.py::VLLMModel`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CONDA_BASE="${CONDA_BASE:-$( (command -v conda >/dev/null && conda info --base) || echo /opt/anaconda)}"
VLLM_ENV="${VLLM_ENV:-vllm}"
HUB=/share/huggingface/transformers/hub
PRESET="${PRESET:-qwen3-8b}"
#: Qwen3.5's model card, thinking mode for general tasks, and its recommended output length.
QWEN35_SAMPLING='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0, "max_new_tokens": 32768}'
case "$PRESET" in
    qwen3-8b)        # sampling: its generation_config.json (temperature 0.6, top-p 0.95, top-k 20)
        DEFAULT_PATH="$HUB/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
        DEFAULT_NAME=qwen3-8b; TOOL_PARSER=hermes; DEFAULT_LEN=40960; GEN_OVERRIDE=""; TEXT_ONLY=() ;;
    qwen3.5-9b)
        DEFAULT_PATH="$HUB/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        DEFAULT_NAME=qwen3.5-9b; TOOL_PARSER=qwen3_coder; DEFAULT_LEN=262144
        GEN_OVERRIDE="$QWEN35_SAMPLING"; TEXT_ONLY=(--language-model-only) ;;
    qwen3.5-27b)
        DEFAULT_PATH="$(ls -d "$HUB"/models--Qwen--Qwen3.5-27B/snapshots/* 2>/dev/null | head -1)"
        DEFAULT_NAME=qwen3.5-27b; TOOL_PARSER=qwen3_coder; DEFAULT_LEN=262144
        GEN_OVERRIDE="$QWEN35_SAMPLING"; TEXT_ONLY=(--language-model-only) ;;
    *) echo "unknown PRESET $PRESET (qwen3-8b, qwen3.5-9b, qwen3.5-27b)"; exit 1 ;;
esac
MODEL_PATH="${MODEL_PATH:-$DEFAULT_PATH}"
ls "$MODEL_PATH"/*.safetensors >/dev/null 2>&1 \
    || { echo "no weights at $MODEL_PATH (download the model into the shared cache first)"; exit 1; }

#: YARN=2 (Qwen3-8B only) stretches the context to 2 x 32,768 with Qwen's static YaRN rope
#: scaling, for cabin-safety, whose SOP alone is ~31k tokens. It changes the model slightly
#: (Qwen notes a small cost on short texts), so it is served under its own name and its
#: results are kept apart; run it on its own port (PORT=8012, here and for run.sh).
YARN="${YARN:-}"
if [ -n "$YARN" ]; then
    [ "$PRESET" = qwen3-8b ] || { echo "YARN is for Qwen3-8B; Qwen3.5 has 262k natively"; exit 1; }
    SERVED_NAME="${SERVED_NAME:-qwen3-8b-yarn$((32 * YARN))k}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((32768 * YARN))}"
    # Transformers 5's form (vLLM >= 0.2x): `rope_parameters`, which replaces the config's
    # (so it repeats its rope_theta), and max_position_embeddings already scaled, as YaRN
    # expects.
    THETA="$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['rope_theta'])" \
        "$MODEL_PATH/config.json")"
    ROPE=(--hf-overrides "{\"max_position_embeddings\": $((32768 * YARN)), \"rope_parameters\": {\"rope_type\": \"yarn\", \"factor\": $YARN.0, \"original_max_position_embeddings\": 32768, \"rope_theta\": $THETA}}")
else
    SERVED_NAME="${SERVED_NAME:-$DEFAULT_NAME}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_LEN}"
    ROPE=()
fi
GENERATION=()
[ -z "$GEN_OVERRIDE" ] || GENERATION=(--override-generation-config "$GEN_OVERRIDE")
GPU="${GPU:-0}"                             # one GPU, or several (0,1) for tensor parallelism
GPU_MEMORY="${GPU_MEMORY:-0.85}"
TP="$(echo "$GPU" | tr ',' '\n' | grep -c .)"

secret() { grep "^$1=" "$ROOT/secrets/api_keys.env" | tail -1 | cut -d= -f2-; }
BASE_URL="$(secret VLLM_BASE_URL)"
API_KEY="$(secret VLLM_API_KEY)"
[ -n "$BASE_URL" ] && [ -n "$API_KEY" ] || { echo "run setup.sh first"; exit 1; }
DEFAULT_PORT="${BASE_URL##*:}"; DEFAULT_PORT="${DEFAULT_PORT%%/*}"
PORT="${PORT:-$DEFAULT_PORT}"

for g in ${GPU//,/ }; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")"
    if [ "$used" -gt 1024 ] && [ -z "${FORCE:-}" ]; then
        echo "GPU $g already has $used MiB in use by someone else. Pick a free one (GPU=<n>):"
        nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
        exit 1
    fi
done

# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$VLLM_ENV"
# The key goes in the environment (vLLM reads VLLM_API_KEY), not on the command line, where
# every user of the server could read it with ps.
export CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 VLLM_API_KEY="$API_KEY"
exec vllm serve "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size "$TP" --dtype bfloat16 --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY" \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" --reasoning-parser qwen3 \
    --seed 0 ${TEXT_ONLY[@]+"${TEXT_ONLY[@]}"} ${GENERATION[@]+"${GENERATION[@]}"} \
    ${ROPE[@]+"${ROPE[@]}"}
