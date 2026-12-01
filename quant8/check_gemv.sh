#!/usr/bin/env bash
# Check the decode GEMV outputs that bench_gemv wrote (bench/out/check_*.bin) against tools/check_gemv.py's numpy
# reference (gguf-py dequantize, float64 sums), inside the vLLM image (numpy) with ~/llama.cpp/gguf-py.
#   wsl -d Ubuntu-24.04 -- bash check_gemv.sh Qwen3.8-27B/Qwen3.8-27B-Q8_0-mtp.gguf
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO"
files=$(ls bench/out/check_*.bin)
docker run --rm --entrypoint python3 -e PYTHONPATH=/llama.cpp/gguf-py \
  -v /mnt/c/Users/vall-/Desktop/projectes/qwen38_27/models:/models:ro -v "$HOME/llama.cpp:/llama.cpp:ro" -v "$REPO:/repo:ro" -w /repo \
  vllm/vllm-openai:v0.32.0-cu129-ubuntu2404 tools/check_gemv.py "/models/$1" $files 2>&1 | tail -n 30
