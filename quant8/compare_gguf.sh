#!/usr/bin/env bash
# Compare a GGUF in qwen38_27\models with the engine's reference tensor list (compare_gguf.py). No GPU.
#   wsl -d Ubuntu-24.04 -- bash compare_gguf.sh work-8bit/Qwen3.8-27B-BF16-mtp.gguf
set -euo pipefail
IMAGE="vllm/vllm-openai:v0.32.0-cu129-ubuntu2404"
HOSTDIR="/mnt/c/Users/vall-/Desktop/projectes/qwen38_27/models"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
docker run --rm --entrypoint python3 -v "$HOSTDIR:/models:ro" -v "$HOME/llama.cpp:/llama.cpp:ro" -v "$REPO:/repo:ro" \
  "$IMAGE" /repo/quant8/compare_gguf.py "/models/$1" /repo
