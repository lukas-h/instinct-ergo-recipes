#!/usr/bin/env bash
# Standalone setup for running Amazon-FMR/Ergo + Amazon-FMR/Ergo-dspark on 4x AMD Instinct MI325X (gfx942).
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
WORK_DIR=${ERGO_WORK_DIR:-/workspace/ergo-rocm}
MODEL_DIR=${ERGO_MODEL_DIR:-/workspace/ergo/model}
DSPARK_DIR=${ERGO_DSPARK_DIR:-/workspace/ergo/dspark}

mkdir -p "$WORK_DIR/adapter" "$MODEL_DIR" "$DSPARK_DIR"
cd "$WORK_DIR"

export UV_CACHE_DIR="$WORK_DIR/uv-cache"
export UV_LINK_MODE=hardlink
export UV_HTTP_TIMEOUT=150

if [[ ! -x env/bin/python ]]; then
  uv venv --seed --python 3.14 --managed-python env
fi

# Pinned ROCm vLLM wheel + sentencepiece
uv pip install --python env/bin/python --index-strategy first-index \
  --index https://wheels.vllm.ai/rocm/e232e99f9c360e34d6384b82a6d4c1f10464bc46/rocm101 \
  'vllm==0.34.1rc1.dev469+ge232e99f9.rocm101' sentencepiece aiohttp

# Pinned upstream Ergo model support (vllm-project/vllm#71117)
UPSTREAM_REV=e21ff01bf2d822c6a9d176f733b168febc5549f3
mkdir -p vllm-upstream
curl -fsSL --retry 3 "https://codeload.github.com/sawsa307/vllm/tar.gz/$UPSTREAM_REV" \
  | tar -xz --strip-components=1 -C vllm-upstream

# Install the gfx942 ROCm adapter overlay into the venv
cp "$ROOT_DIR"/rocm_adapter/{activation.py,experts.py,overlay.py,rocm_model.py,upstream-files.json} adapter/
env/bin/python adapter/overlay.py vllm-upstream

# Download pinned Amazon-FMR/Ergo MXFP4 + Amazon-FMR/Ergo-dspark checkpoints
HF_HUB_DOWNLOAD_TIMEOUT=90 env/bin/python - "$MODEL_DIR" "$DSPARK_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

model_dir, dspark_dir = sys.argv[1], sys.argv[2]
snapshot_download(
    "Amazon-FMR/Ergo",
    revision="5700ec7df58ec686f71aff5705e640c03aa530f9",
    local_dir=model_dir,
    allow_patterns=["*.json", "*.model", "*.jinja", "LICENSE.md", "*.safetensors"],
    max_workers=6,
)
snapshot_download(
    "Amazon-FMR/Ergo-dspark",
    revision="dd6ea892381880c614a3b6167efb37ebd6dc781f",
    local_dir=dspark_dir,
    allow_patterns=["*.json", "*.safetensors", "LICENSE.md", "SHA256SUMS"],
    max_workers=4,
)
PY

echo "Setup complete! Launch with: recipes/serve-production.sh"
