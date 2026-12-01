#!/usr/bin/env bash
# Fetch llama.cpp (converter + gguf-py) and build llama-quantize, CPU only, in WSL (~/llama.cpp).
#   wsl -d Ubuntu-24.04 -- bash build_llama_tools.sh
set -euo pipefail
cd ~
if [ ! -d llama.cpp ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp.git; fi
cd llama.cpp
git log -1 --format='llama.cpp %h %cd'
cmake -S . -B build-cpu -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build-cpu --target llama-quantize llama-gguf-split -j "$(nproc)" 2>&1 | tail -n 3
ls -la build-cpu/bin/
