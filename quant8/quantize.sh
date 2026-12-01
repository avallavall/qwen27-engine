#!/usr/bin/env bash
# BF16 GGUF (convert_bf16.sh) -> Q6_K and Q8_0 GGUFs for the engine, in qwen38_27\models\Qwen3.8-27B. No GPU.
# --pure: every weight matrix in the one type (no k-quant mixture), token embedding and output layer included.
# ssm_alpha / ssm_beta stay BF16 (the engine reads them as BF16, as in the GSQ-RCO file); 1-D tensors stay F32.
# No importance matrix: Q8_0 and Q6_K do not use one.
#   wsl -d Ubuntu-24.04 -- bash quantize.sh [q6_k] [q8_0]
set -euo pipefail
M="/mnt/c/Users/vall-/Desktop/projectes/qwen38_27/models"
SRC="$M/work-8bit/Qwen3.8-27B-BF16-mtp.gguf"
Q="$HOME/llama.cpp/build-cpu/bin/llama-quantize"
types=("$@"); [ ${#types[@]} -eq 0 ] && types=(q6_k q8_0)
for t in "${types[@]}"; do
  T=$(echo "$t" | tr a-z A-Z)
  OUT="$M/Qwen3.8-27B/Qwen3.8-27B-$T-mtp.gguf"
  echo "== $T -> $OUT"
  s=$(date +%s)
  "$Q" --pure --tensor-type ssm_alpha=bf16 --tensor-type ssm_beta=bf16 "$SRC" "$OUT" "$T" "$(nproc)" 2>&1 \
    | grep -vE "^\[ *[0-9]+/ *[0-9]+\]" | tail -n 12
  echo "   $(( $(date +%s) - s )) s, $(du -h "$OUT" | cut -f1)"
done
