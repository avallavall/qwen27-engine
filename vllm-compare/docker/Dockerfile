# vLLM 0.32.0 (cu129) with two fixes for this benchmark. Build:
#   wsl -d Ubuntu-24.04 -- docker build -t q27-vllm:0.32.0 /mnt/c/Users/vall-/Desktop/projectes/qwen27-engine/vllm-compare/docker
#
# 1) The cu129 image ships torchcodec 0.17.0 built for CUDA 13 (libtorchcodec_image.so needs libnvrtc.so.13 and
#    libcudart.so.13, which the image does not have), so `import vllm` dies with an OSError: vLLM only catches
#    ImportError/RuntimeError there. torchcodec is optional (audio and video decoding; images use PIL): remove it.
# 2) Qwen3.5 builds its 2.37 GiB input embedding on every pipeline stage; patch_qwen3_5_pp.py keeps it on the
#    first stage only, like llama.py and qwen2.py. That is what lets FP8 + 180k context + int8 KV fit on 3 cards.
FROM vllm/vllm-openai:v0.32.0-cu129-ubuntu2404
RUN pip uninstall -y torchcodec
COPY patch_qwen3_5_pp.py /tmp/patch_qwen3_5_pp.py
RUN python3 /tmp/patch_qwen3_5_pp.py && rm /tmp/patch_qwen3_5_pp.py
