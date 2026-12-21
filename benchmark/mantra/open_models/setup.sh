#!/usr/bin/env bash
# One-time setup for MANTRA on a local open-weight model (README.md in this directory):
# the `steergen` conda environment (with MONA built into it), a separate `vllm` environment,
# MANTRA at its pinned commit, and the local server's address and key in
# secrets/api_keys.env. Every step is skipped when already done, so it can be rerun.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CONDA_BASE="${CONDA_BASE:-$( (command -v conda >/dev/null && conda info --base) || echo /opt/anaconda)}"
STEERGEN_ENV="${STEERGEN_ENV:-steergen}"
VLLM_ENV="${VLLM_ENV:-vllm}"
VLLM_VERSION="${VLLM_VERSION:-}"            # e.g. 0.11.0; empty installs the latest
VLLM_PORT="${VLLM_PORT:-8011}"
MANTRA_COMMIT=315cf617c813121af7c3909fcc6c48d015e58517   # the commit every earlier MANTRA run used
export PIP_NO_CACHE_DIR=1                   # the shared disk is nearly full

# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
has_env() { conda env list | awk '{print $1}' | grep -qx "$1"; }
create() { conda create -y --solver=libmamba "$@" || conda create -y "$@"; }

echo "== steergen environment ($STEERGEN_ENV)"
has_env "$STEERGEN_ENV" || create -n "$STEERGEN_ENV" -c conda-forge python=3.11 spot graphviz
conda activate "$STEERGEN_ENV"
pip install -q lark z3-solver networkx pytest hypothesis ruff ltlf2dfa graphviz openai \
    "strands-agents>=1.34.1" loguru deepdiff addict docstring-parser python-dotenv pyyaml \
    toml nltk websockets
if ! command -v mona >/dev/null; then
    echo "== MONA, built into $CONDA_PREFIX"
    rm -rf "$ROOT/build-mona"
    mkdir -p "$ROOT/out"
    git clone -q --depth 1 https://github.com/cs-au-dk/MONA.git "$ROOT/build-mona"
    (cd "$ROOT/build-mona" && ./configure -q --prefix="$CONDA_PREFIX" && make -s -j8 \
        && make -s install) > "$ROOT/out/build-mona.log" 2>&1
fi
command -v mona
conda deactivate

echo "== vLLM environment ($VLLM_ENV)"
has_env "$VLLM_ENV" || create -n "$VLLM_ENV" python=3.12
conda activate "$VLLM_ENV"
python -c "import vllm" 2>/dev/null || pip install -q "vllm${VLLM_VERSION:+==$VLLM_VERSION}"
python -c "import vllm; print('vllm', vllm.__version__)"
conda deactivate

echo "== MANTRA at $MANTRA_COMMIT"
if [ ! -d "$ROOT/data/MANTRA/.git" ]; then
    git clone -q https://huggingface.co/datasets/mantra-anon/MANTRA "$ROOT/data/MANTRA"
fi
git -C "$ROOT/data/MANTRA" checkout -q "$MANTRA_COMMIT"

echo "== secrets/api_keys.env (the local server's address and key)"
mkdir -p "$ROOT/secrets"
touch "$ROOT/secrets/api_keys.env"
chmod 600 "$ROOT/secrets/api_keys.env"
grep -q '^VLLM_BASE_URL=' "$ROOT/secrets/api_keys.env" \
    || echo "VLLM_BASE_URL=http://127.0.0.1:$VLLM_PORT/v1" >> "$ROOT/secrets/api_keys.env"
grep -q '^VLLM_API_KEY=' "$ROOT/secrets/api_keys.env" \
    || echo "VLLM_API_KEY=$(openssl rand -hex 16)" >> "$ROOT/secrets/api_keys.env"

echo "== done"
