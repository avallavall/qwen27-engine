#!/usr/bin/env bash
# Start vLLM (Docker in WSL2) for the benchmark and wait until it answers.
#
# Model: Qwen/Qwen3.8-27B-FP8 (official FP8, vision tower in BF16, MTP head), the highest quality that fits in
# 3 x 16 GB with a 180k context. vLLM 0.32 has no GGUF loader, so the engine's GGUF files cannot be used.
# Split: pipeline parallel over the 3 cards (each card holds a range of layers). Tensor parallel over 3 is
# impossible for this model: 4 KV heads and 16 Gated DeltaNet key heads do not divide by 3.
# Layers per card (VLLM_PP_LAYER_PARTITION): a layer is ~0.355 GiB in FP8. Card 0 also holds the embeddings
# (2.4 GiB), card 2 the lm_head (2.4 GiB); every card holds a copy of the vision tower (0.9 GiB, vLLM builds
# it on each stage). The image q27-vllm:0.32.0 is patched so the embeddings are built on card 0 only
# (docker/patch_qwen3_5_pp.py); without that patch 180k with an 8-bit KV cache does not fit.
# KV cache: int8 with a scale per token and head (closest to the engine's q8_0, finer than static fp8).
# No MTP by default: under pipeline parallel the drafter needs its own embedding + lm_head on card 2 (~4.7 GiB),
# which does not fit next to a 180k cache. No prefix caching: for this hybrid model it keeps extra recurrent
# states per request ('align' mode), and the benchmark sends no repeated prefixes.
#
# ONLY run this AFTER the q27 servers are stopped (it needs all the VRAM).
#   wsl -d Ubuntu-24.04 -- bash run_vllm.sh
# Overrides (env): PARTITION, KV_DTYPE, MAXLEN, GPU_UTIL, MAX_SEQS, SPEC ("off" = no MTP), EXTRA (more args)
# Exit 0 when /health answers; 1 when the container dies or is not ready in 20 min. Full container log:
# $LOG (default /tmp/q27-vllm.log), written on failure; on success `docker logs q27-vllm` has it.
set -uo pipefail
IMAGE="q27-vllm:0.32.0"            # vllm/vllm-openai:v0.32.0-cu129-ubuntu2404 minus torchcodec (Dockerfile.vllm)
NAME="q27-vllm"
PORT=8000
MODELS=/home/vall/vllm-models
DEFAULT_SPEC='{"method":"qwen3_5_mtp","num_speculative_tokens":3}'
PARTITION="${PARTITION:-19,25,20}"
KV_DTYPE="${KV_DTYPE:-int8_per_token_head}"
MAXLEN="${MAXLEN:-180224}"
# 0.86, not 0.90: at 0.90 a 100k-token prompt ran card 1 (25 layers) out of memory mid-prefill, 0.27 GiB short:
# 0.93 GiB was lost to fragmentation and CUDA/NCCL used more outside PyTorch than vLLM measured at startup.
# expandable_segments would fix the fragmentation, but under WSL it fails with "CUDA driver error: out of memory".
# At 0.90 the KV cache held 261k tokens; at 0.86 it should still hold > 180k (vLLM refuses to start if not).
GPU_UTIL="${GPU_UTIL:-0.86}"
MAX_SEQS="${MAX_SEQS:-8}"
SPEC="${SPEC:-off}"               # SPEC=mtp uses $DEFAULT_SPEC; or pass a JSON speculative config
if [ "$SPEC" = "mtp" ]; then SPEC="$DEFAULT_SPEC"; fi
LOG="${LOG:-/tmp/q27-vllm.log}"

mkdir -p "$MODELS/cache"
docker rm -f "$NAME" >/dev/null 2>&1 || true

args=(--model /models/Qwen3.8-27B-FP8 --served-model-name qwen3.8-27b-vllm
      --pipeline-parallel-size 3 --max-model-len "$MAXLEN" --kv-cache-dtype "$KV_DTYPE"
      --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens 4096
      --no-enable-prefix-caching
      --limit-mm-per-prompt '{"image":{"count":1,"width":3840,"height":2160},"video":0}')
if [ "$SPEC" != "off" ]; then args+=(--speculative-config "$SPEC"); fi
# shellcheck disable=SC2206
if [ -n "${EXTRA:-}" ]; then args+=($EXTRA); fi

echo "vLLM: PP=3 partition=$PARTITION kv=$KV_DTYPE maxlen=$MAXLEN util=$GPU_UTIL max_seqs=$MAX_SEQS spec=$SPEC ${EXTRA:-}"
docker run -d --name "$NAME" --gpus all --ipc=host -p "$PORT:8000" \
  -e VLLM_PP_LAYER_PARTITION="$PARTITION" -e HF_HUB_OFFLINE=1 \
  -v "$MODELS:/models:ro" -v "$MODELS/cache:/root/.cache" \
  "$IMAGE" "${args[@]}" >/dev/null || { echo "docker run failed"; exit 1; }

t0=$(date +%s)
while true; do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "  READY after $(( $(date +%s) - t0 )) s"
    docker logs "$NAME" 2>&1 | grep -E "KV cache|GPU KV cache size|Maximum concurrency|Model loading took|Loading weights took|Available KV|attention backend|Using .*backend|speculative|acceptance" | tail -n 20
    exit 0
  fi
  if [ -z "$(docker ps -q -f "name=^${NAME}$")" ]; then
    docker logs "$NAME" > "$LOG" 2>&1
    echo "  CONTAINER EXITED after $(( $(date +%s) - t0 )) s; full log: $LOG; last lines:"
    grep -v -E "^\s*$" "$LOG" | tail -n 40
    exit 1
  fi
  if [ $(( $(date +%s) - t0 )) -gt 1200 ]; then
    docker logs "$NAME" > "$LOG" 2>&1
    echo "  NOT READY after 1200 s; full log: $LOG; last lines:"
    tail -n 40 "$LOG"
    exit 1
  fi
  sleep 5
done
