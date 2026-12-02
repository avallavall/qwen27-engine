#!/usr/bin/env bash
# Download the checkpoint vLLM serves in the benchmark: Qwen/Qwen3.8-27B-FP8 (official Qwen FP8, ~30.9 GB,
# vision tower in BF16, MTP head included) into /home/vall/vllm-models/Qwen3.8-27B-FP8.
# Why not the GGUF: vLLM 0.32 has no GGUF loader. Why FP8: it is the highest quality that fits in
# 3 x 16 GB with a 180k context (BF16 weights would need ~55 GB).
# Uses the huggingface_hub that ships inside the vLLM image, so nothing is installed in WSL or Windows.
# Safe to run while q27 is up (no GPU). Re-running resumes / skips files already complete.
#   wsl -d Ubuntu-24.04 -- bash download_vllm_model.sh
set -euo pipefail
IMAGE="vllm/vllm-openai:v0.32.0-cu129-ubuntu2404"
REPO="Qwen/Qwen3.8-27B-FP8"
DEST="/models/Qwen3.8-27B-FP8"
mkdir -p /home/vall/vllm-models
docker run --rm --entrypoint python3 \
  -v /home/vall/vllm-models:/models \
  -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
  "$IMAGE" -c "
import time, huggingface_hub as h
t = time.time()
p = h.snapshot_download('$REPO', local_dir='$DEST', max_workers=8)
print('DOWNLOADED', p, 'in %.0f s' % (time.time() - t))
"
du -sh /home/vall/vllm-models/Qwen3.8-27B-FP8
