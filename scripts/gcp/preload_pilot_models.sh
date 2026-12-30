#!/usr/bin/env bash
# Download the pilot cells' model weights, on BOTH nodes, before the queue starts.
# Mistral Small 24B alone is about 47 GB: fetched inside a cell, it would use up
# the cell's time limit while the GPUs sit idle.
#   sudo bash scripts/gcp/preload_pilot_models.sh
set -euo pipefail
VENV_PILOT="${VENV_PILOT:-/opt/spar/repo/venv-pilot}"
export HF_HOME="${HF_HOME:-${HOME:-/root}/.cache/huggingface}"
"${VENV_PILOT}/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
text = ["*.json", "*.txt", "*.model"]
for repo, files in {
    "mistralai/Mistral-Small-24B-Base-2501": text + ["model-*.safetensors"],
    "stabilityai/stable-video-diffusion-img2vid-xt": text + ["*/*.json", "*/*.fp16.safetensors"],
    "google/vit-large-patch16-224": text + ["pytorch_model.bin"],
    "facebook/convnextv2-large-22k-224": text + ["model.safetensors"],
}.items():
    print(repo, "->", snapshot_download(repo, allow_patterns=files), flush=True)
PY
