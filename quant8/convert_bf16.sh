#!/usr/bin/env bash
# BF16 safetensors (download_bf16.sh) -> BF16 GGUF with the MTP block (~54 GB), on the Windows disk.
# No GPU. Uses the vLLM image's Python (torch, transformers) and the ~/llama.cpp converter (build_llama_tools.sh).
#   wsl -d Ubuntu-24.04 -- bash convert_bf16.sh
set -euo pipefail
IMAGE="vllm/vllm-openai:v0.32.0-cu129-ubuntu2404"
HOSTDIR="/mnt/c/Users/vall-/Desktop/projectes/qwen38_27/models"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HOSTDIR/work-8bit"
docker run --rm --entrypoint python3 \
  -v "$HOSTDIR:/models" -v "$HOME/llama.cpp:/llama.cpp:ro" -v "$HERE:/quant8:ro" \
  "$IMAGE" /quant8/convert_bf16.py /models/Qwen3.8-27B-BF16-hf /models/work-8bit/Qwen3.8-27B-BF16-mtp.gguf 2>&1 \
  | grep -vE "^INFO:hf-to-gguf:(blk|output|token_embd)" | tail -n 40
ls -la "$HOSTDIR/work-8bit/"
