"""Convert the original Qwen3.8-27B checkpoint (BF16 safetensors) to a BF16 GGUF with the MTP block, in the tensor
layout the engine reads.

Runs llama.cpp's convert_hf_to_gguf.py (the ~/llama.cpp checkout) with one change: newer llama.cpp merges
attn_qkv + attn_gate into attn_qkv_gate and ssm_beta + ssm_alpha into ssm_beta_alpha (Qwen3_5TextModel.
_SHARED_INPUT_MERGES). The engine (like the GGUFs made in September 2026) expects the four tensors separately, so the
merges are turned off here. Everything else (V-head reorder, norms stored as 1 + w, MTP as blk.64.nextn.*) is the
converter's own code.

Run inside the vLLM image (it has torch and transformers), see convert_bf16.sh:
  python3 convert_bf16.py <hf dir> <out.gguf>
"""
import runpy
import sys

LLAMA = "/llama.cpp"
sys.path[:0] = [LLAMA, LLAMA + "/gguf-py"]

import conversion.qwen as q  # noqa: E402

q.Qwen3_5TextModel._SHARED_INPUT_MERGES = ()

src, out = sys.argv[1], sys.argv[2]
sys.argv = ["convert_hf_to_gguf.py", src, "--outtype", "bf16", "--outfile", out]
runpy.run_path(LLAMA + "/convert_hf_to_gguf.py", run_name="__main__")
