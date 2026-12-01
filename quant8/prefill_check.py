"""One long prompt at temperature 0 against a running q27 server: prints the prompt reading time and speed (from the
server's llama.cpp-style `timings`) and the answer, so two runs (e.g. Q27_PP_PIPE=0 and 1) can be compared.
Uses the needle prompt of vllm-compare/bench_serve.py.
  python prefill_check.py [--tokens 60000] [--url http://127.0.0.1:8080/v1] [--nonce 7]
"""
import argparse
import os
import sys

CMP = r"C:\Users\vall-\Desktop\projectes\qwen27-engine\vllm-compare"
sys.path.insert(0, CMP)
import bench_serve as bs  # noqa: E402  (also puts vllm-compare/deps on the path for requests)
import requests  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=60000)
ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
ap.add_argument("--nonce", type=int, default=7)
a = ap.parse_args()
key = os.environ.get("Q27_BENCH_KEY", "")
text, code = bs.long_prompt(a.tokens, a.nonce)
body = {
    "model": "q27",
    "messages": [{"role": "user", "content": text}],
    "max_tokens": 48,
    "temperature": 0.0,
    "top_k": 1,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
r = requests.post(a.url + "/chat/completions", json=body, headers={"Authorization": "Bearer " + key}, timeout=1800)
r.raise_for_status()
j = r.json()
t = j.get("timings", {})
ans = j["choices"][0]["message"]["content"].strip().replace("\n", " ")
print(f"prompt {t.get('prompt_n')} tokens in {t.get('prompt_ms', 0) / 1000:.1f} s = {t.get('prompt_per_second', 0):.0f} tok/s | "
      f"gen {t.get('predicted_per_second', 0):.1f} tok/s | code {code} found: {str(code) in ans}")
print("answer:", ans)
