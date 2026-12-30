#!/usr/bin/env bash
# MANTRA with a local open-weight model (README.md in this directory): for each domain, the
# baseline, then SteerGen with the monitors' feedback, then SteerGen without it, one after
# another (one run per domain at a time: MANTRA shares a database per domain).
#
#   benchmark/mantra/open_models/run.sh [domain ...]     default: operations sneaky-sasquatch
#   MODEL=vllm/qwen3-8b+nothink ARMS="baseline steered" benchmark/mantra/open_models/run.sh operations
#
# The vLLM server (serve.sh) must be up. A run that stops is resumed by running the same
# command again: the baseline resumes its folder of the day, a steered arm the newest
# incomplete folder of its kind. Before anything runs, a manifest of the setup (code, server,
# packages, GPU) is written to results/mantra-open-models/<model>/<time>-<domains>.txt.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CONDA_BASE="${CONDA_BASE:-$( (command -v conda >/dev/null && conda info --base) || echo /opt/anaconda)}"
STEERGEN_ENV="${STEERGEN_ENV:-steergen}"
VLLM_ENV="${VLLM_ENV:-vllm}"
MODEL="${MODEL:-vllm/qwen3-8b}"
ARMS="${ARMS:-baseline steered steered-noexplain}"
DOMAINS=("$@")
[ ${#DOMAINS[@]} -gt 0 ] || DOMAINS=(operations sneaky-sasquatch)   # cabin-safety: README

cd "$ROOT"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$STEERGEN_ENV"

secret() { grep "^$1=" secrets/api_keys.env | tail -1 | cut -d= -f2-; }
BASE_URL="$(secret VLLM_BASE_URL)"
if [ -n "${PORT:-}" ]; then                 # a second server (serve.sh with PORT=...)
    BASE_URL="http://127.0.0.1:$PORT/v1"
    export VLLM_BASE_URL="$BASE_URL"        # the environment wins over the secrets file
fi
SERVED="$(curl -sf -H "Authorization: Bearer $(secret VLLM_API_KEY)" "$BASE_URL/models")" \
    || { echo "no vLLM server at $BASE_URL: start serve.sh first"; exit 1; }
NAME="${MODEL#vllm/}"; NAME="${NAME%+think}"
echo "$SERVED" | grep -q "\"id\":\"$NAME\"" \
    || { echo "the server does not serve $NAME: $SERVED"; exit 1; }

STAMP="$(date +%Y-%m-%d-%H%M%S)"
SUFFIX="${DOMAINS[*]}"                     # runs started in the same second stay apart
MANIFEST="results/mantra-open-models/${MODEL#vllm/}/$STAMP-${SUFFIX// /+}.txt"
mkdir -p "$(dirname "$MANIFEST")"
{
    echo "# MANTRA, $MODEL, started $STAMP"
    echo "domains: ${DOMAINS[*]}"; echo "arms: $ARMS"
    echo "steergen: $(git rev-parse HEAD) on $(git branch --show-current)"
    echo "uncommitted: $(git status --short | tr '\n' ' ')"
    echo "uncommitted diff sha256: $(git diff | sha256sum | cut -c1-16)"
    echo "MANTRA: $(git -C data/MANTRA rev-parse HEAD)"
    echo "server: $BASE_URL"; echo "served: $SERVED"
    # The server on this run's port: other vLLM servers may be up on the same machine.
    echo "vllm process: $(pgrep -af 'vllm serve' | grep -- "--port $PORT\b" | head -1)"
    echo "gpu: $(nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader | tr '\n' ';')"
    echo; echo "## $STEERGEN_ENV"; pip freeze
    echo; echo "## $VLLM_ENV"; conda run -n "$VLLM_ENV" pip freeze
} > "$MANIFEST"
echo "manifest: $MANIFEST"

# The newest incomplete steered folder of this kind, to resume; empty for a fresh one.
resume_folder() {
    python - "$1" "$MODEL" "$2" <<'EOF'
import sys
from benchmark.mantra.steer import _root, latest_run, suite_cases
domain, model, harness = sys.argv[1:]
run = latest_run(domain, model, root=_root(harness == "steered"), harness=harness,
                 complete=False)
if run and len({a["case"] for a in run["attempts"]}) < len(suite_cases(domain)):
    print(run["folder"])
EOF
}

for domain in "${DOMAINS[@]}"; do
    for arm in $ARMS; do
        echo "== $domain / $arm / $MODEL  ($(date +%H:%M:%S))"
        case "$arm" in
            baseline)
                python -m benchmark.mantra.baseline --model "$MODEL" --domains "$domain" ;;
            steered | steered-noexplain)
                flag=(); [ "$arm" = steered ] || flag=(--no-explain)
                folder="$(resume_folder "$domain" "$arm")"
                python -m benchmark.mantra.steer --suite "$domain" "$MODEL" \
                    ${folder:+"$folder"} ${flag[@]+"${flag[@]}"} ;;
            *) echo "unknown arm $arm"; exit 1 ;;
        esac
    done
done
echo "== done ($(date +%H:%M:%S))"
