#!/usr/bin/env bash
# Download the original BF16 checkpoint Qwen/Qwen3.8-27B (~55 GB: text model, MTP block, vision tower) to the
# Windows disk, as the source of the 8-bit and 6-bit GGUFs. Starting from the original weights avoids quantizing
# twice (the FP8 checkpoint is already rounded).
# The files go to the Windows disk (not the WSL disk image, which never shrinks back) through /mnt/c.
# Uses the huggingface_hub inside the vLLM image, so nothing is installed in WSL or Windows. No GPU.
# Re-running resumes and skips complete files.
#   wsl -d Ubuntu-24.04 -- bash download_bf16.sh
set -euo pipefail
IMAGE="vllm/vllm-openai:v0.32.0-cu129-ubuntu2404"
REPO="Qwen/Qwen3.8-27B"
HOSTDIR="/mnt/c/Users/vall-/Desktop/projectes/qwen38_27/models"
mkdir -p "$HOSTDIR/Qwen3.8-27B-BF16-hf"
docker run --rm --entrypoint python3 \
  -v "$HOSTDIR:/models" \
  -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
  "$IMAGE" -c "
import time, huggingface_hub as h
t = time.time()
p = h.snapshot_download('$REPO', local_dir='/models/Qwen3.8-27B-BF16-hf', max_workers=8)
print('DOWNLOADED', p, 'in %.0f s' % (time.time() - t))
"
du -sh "$HOSTDIR/Qwen3.8-27B-BF16-hf"
