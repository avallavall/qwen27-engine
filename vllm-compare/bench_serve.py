#!/usr/bin/env python3
"""
bench_serve.py -- concurrent-load benchmark for OpenAI-compatible chat servers (q27 engine vs vLLM).

The same client and the same request bodies go to every server. Scenarios:
  text   a short prompt (~60 tokens), --completion tokens out.
  image  one PNG (default: bench/out/vision/chart800x600.png) plus a question. Every request carries an
         image with different pixels (a counter written into the first pixels of the top row), so no server
         can reuse a cached image encoding or a cached prefix.
  long   one prompt of about --long-tokens tokens: numbered records with a secret code in the middle.
         Measures prompt reading (time to first token) at depth and checks that the answer has the code.
Thinking is off in every scenario (chat_template_kwargs.enable_thinking = false).

Targets: --base-url is the main server and takes every scenario. --extra-text-url (repeatable) adds servers
that take only the text scenario (the engine's one-card subagent server: no vision, 64k context). Each
request goes to the eligible server with the fewest requests in flight (ties go to the main server).

Token counts come from the server's usage (stream_options.include_usage), so a server that streams several
tokens per chunk (speculative decoding) is counted right; without usage it falls back to counting chunks.

Usage:
  python bench_serve.py --base-url http://127.0.0.1:8080/v1 [--extra-text-url http://127.0.0.1:8082/v1]
      --scenario text --concurrency 4 --requests 12 --completion 512 --label engine --json-out results.jsonl
The API key comes from --api-key or $Q27_BENCH_KEY (sent only when not empty).
"""
import argparse
import base64
import collections
import json
import os
import random
import statistics
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

# 'requests' is installed project-locally in <this folder>/deps, kept out of the host Python.
_DEPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deps")
if _DEPS not in sys.path:
    sys.path.insert(0, _DEPS)

import requests  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_IMAGE = os.path.join(os.path.dirname(_HERE), "bench", "out", "vision", "chart800x600.png")

_TEXT_PROMPT = (
    "You are a careful systems engineer. Explain, step by step, how a multi-GPU "
    "inference server schedules a single decode step: how the model is split across "
    "the cards, how the partial results are combined, and where the memory bandwidth "
    "is spent. Be precise and concrete, no fluff."
)
_IMAGE_QUESTION = (
    "Describe this image in detail: what kind of chart or document it is, every label, "
    "axis, value and trend you can read, and what conclusion it supports."
)
_WORDS = ("amber basalt cedar delta ember falcon granite harbor island juniper kestrel lagoon meadow "
          "nickel orchid pepper quartz raven saffron timber umber violet willow xenon yarrow zephyr "
          "anchor beacon canyon dune estuary fjord glacier heron inlet jasper krill lantern marble "
          "nectar onyx pine quill reef sable tundra urchin valley walnut yonder zinc").split()


# ---------------------------------------------------------------- PNG (stdlib only: zlib + struct)

def _png_decode(path):
    """Decode an 8-bit, non-interlaced RGB/RGBA PNG into raw pixel rows."""
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG: " + path)
    pos, idat, hdr = 8, [], None
    while pos < len(data):
        ln, typ = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        elif typ == b"IDAT":
            idat.append(body)
        elif typ == b"IEND":
            break
    w, h, depth, ctype, _, _, interlace = hdr
    if depth != 8 or ctype not in (2, 6) or interlace != 0:
        raise ValueError("only 8-bit non-interlaced RGB/RGBA PNG is supported")
    bpp = 3 if ctype == 2 else 4
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    i = 0
    for y in range(h):
        f = raw[i]
        i += 1
        line = bytearray(raw[i:i + stride])
        i += stride
        if f == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 255
        elif f == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 255
        elif f == 3:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + ((a + prev[x]) >> 1)) & 255
        elif f == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 255
        elif f != 0:
            raise ValueError("bad PNG filter %d" % f)
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return w, h, ctype, bytes(out)


def _png_encode(w, h, ctype, pix):
    bpp = 3 if ctype == 2 else 4
    stride = w * bpp
    raw = b"".join(b"\x00" + pix[y * stride:(y + 1) * stride] for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class ImageVariants:
    """Same picture, different pixels per request: the run nonce and a counter go into the top-left pixels."""

    def __init__(self, path, nonce):
        self.w, self.h, self.ctype, self.pix = _png_decode(path)
        self.nonce = nonce
        self.n = 0
        self.lock = threading.Lock()

    def next_data_url(self):
        with self.lock:
            self.n += 1
            k = self.n
        pix = bytearray(self.pix)
        stamp = struct.pack(">QQ", self.nonce, k)
        pix[0:len(stamp)] = stamp
        png = _png_encode(self.w, self.h, self.ctype, bytes(pix))
        return "data:image/png;base64," + base64.b64encode(png).decode()


# ---------------------------------------------------------------- long prompt with a needle

def long_prompt(n_tokens, nonce):
    rnd = random.Random(nonce)
    n_lines = max(10, n_tokens // 24)          # ~24 tokens per record line with this tokenizer (measured)
    needle_at = n_lines // 2
    code = rnd.randint(100000, 999999)
    lines = ["Session %d. Below is a log of numbered records. Read all of them." % nonce]
    for i in range(n_lines):
        if i == needle_at:
            lines.append("Record %06d: the secret access code is %d." % (i, code))
        else:
            lines.append("Record %06d: %s." % (i, " ".join(rnd.choice(_WORDS) for _ in range(8))))
    lines.append("")
    lines.append("Question: what is the secret access code in the records above, and in which record "
                 "is it? Answer with the code first, then one short sentence.")
    return "\n".join(lines), code


# ---------------------------------------------------------------- dispatch over servers

class Targets:
    def __init__(self, main, extra_text):
        self.main = main
        self.order = [main] + list(extra_text)
        self.inflight = {u: 0 for u in self.order}
        self.sent = collections.Counter()
        self.lock = threading.Lock()

    def acquire(self, text_only_ok):
        with self.lock:
            cands = self.order if text_only_ok else [self.main]
            u = min(cands, key=lambda x: self.inflight[x])
            self.inflight[u] += 1
            self.sent[u] += 1
            return u

    def release(self, u):
        with self.lock:
            self.inflight[u] -= 1


def one_request(url, key, body, timeout):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    out = {"ok": False, "url": url, "ttft": None, "tpot": None, "ntok": 0, "chunks": 0,
           "prompt_tokens": None, "t_total": None, "text": "", "err": None}
    t0 = time.perf_counter()
    first = last = None
    chunks = 0
    usage = None
    text = []
    try:
        with requests.post(url.rstrip("/") + "/chat/completions", headers=headers, json=body,
                           stream=True, timeout=timeout) as r:
            if r.status_code != 200:
                out["err"] = "HTTP %d: %s" % (r.status_code, r.text[:300])
                return out
            for raw in r.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                line = raw.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    content = d.get("content") or ""
                    piece = content + (d.get("reasoning_content") or d.get("reasoning") or "")
                    if piece:
                        now = time.perf_counter()
                        chunks += 1
                        if first is None:
                            first = now
                        last = now
                        text.append(content)
    except Exception as e:  # noqa: BLE001
        out["err"] = "%s: %s" % (type(e).__name__, e)
        return out
    t1 = time.perf_counter()
    ntok = (usage or {}).get("completion_tokens") or chunks
    out.update(ok=True, ntok=ntok, chunks=chunks, t_total=t1 - t0, text="".join(text),
               prompt_tokens=(usage or {}).get("prompt_tokens"))
    if first is not None:
        out["ttft"] = first - t0
    if ntok > 1 and first is not None and last is not None and last > first:
        out["tpot"] = (last - first) / (ntok - 1)
    return out


def _pcts(vals):
    if not vals:
        return None
    s = sorted(vals)

    def pct(p):
        k = (len(s) - 1) * p
        f = int(k)
        c = min(f + 1, len(s) - 1)
        return s[f] + (s[c] - s[f]) * (k - f)

    return {"p50": pct(0.5), "p95": pct(0.95), "mean": statistics.fmean(s), "min": s[0], "max": s[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="main server, e.g. http://127.0.0.1:8080/v1")
    ap.add_argument("--extra-text-url", action="append", default=[], help="text-only extra server (repeatable)")
    ap.add_argument("--api-key", default=os.environ.get("Q27_BENCH_KEY", ""))
    ap.add_argument("--scenario", choices=("text", "image", "long"), default="text")
    ap.add_argument("--concurrency", type=int, default=1, help="concurrent users (threads)")
    ap.add_argument("--requests", type=int, default=8, help="total requests in this run")
    ap.add_argument("--completion", type=int, default=512, help="max_tokens per request")
    ap.add_argument("--image", default=_DEFAULT_IMAGE)
    ap.add_argument("--long-tokens", type=int, default=100000)
    ap.add_argument("--model", default="", help="model name to send (empty: omit)")
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--timeout", type=float, default=1800)
    args = ap.parse_args()

    nonce = random.SystemRandom().randrange(1, 2 ** 40)
    targets = Targets(args.base_url, args.extra_text_url if args.scenario == "text" else [])
    images = ImageVariants(args.image, nonce) if args.scenario == "image" else None
    needle = None
    if args.scenario == "long":
        long_text, needle = long_prompt(args.long_tokens, nonce)

    def make_body(i):
        if args.scenario == "text":
            content = _TEXT_PROMPT
        elif args.scenario == "image":
            content = [{"type": "image_url", "image_url": {"url": images.next_data_url()}},
                       {"type": "text", "text": _IMAGE_QUESTION}]
        else:
            content = long_text
        body = {"messages": [{"role": "user", "content": content}],
                "max_tokens": args.completion, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                "stream": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False}}
        if args.model:
            body["model"] = args.model
        return body

    results = []
    rlock = threading.Lock()

    def worker(i):
        body = make_body(i)
        u = targets.acquire(args.scenario == "text")
        try:
            r = one_request(u, args.api_key, body, args.timeout)
        finally:
            targets.release(u)
        with rlock:
            results.append(r)

    print("\n=== %s | %s | concurrency=%d | requests=%d | completion=%d | servers=%s ==="
          % (args.label, args.scenario, args.concurrency, args.requests, args.completion,
             ",".join(targets.order)), flush=True)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker, range(args.requests)))
    wall = time.perf_counter() - t0

    ok = [r for r in results if r["ok"]]
    ttft = _pcts([r["ttft"] for r in ok if r["ttft"] is not None])
    tpot = _pcts([r["tpot"] for r in ok if r["tpot"] is not None])
    user_tps = _pcts([1.0 / r["tpot"] for r in ok if r["tpot"]])
    ntok = sum(r["ntok"] for r in ok)
    ptoks = [r["prompt_tokens"] for r in ok if r["prompt_tokens"]]
    rec = {
        "label": args.label, "scenario": args.scenario, "concurrency": args.concurrency,
        "requests": args.requests, "ok": len(ok), "failed": args.requests - len(ok),
        "completion": args.completion, "wall_s": wall, "out_tokens": ntok,
        "agg_tps": ntok / wall if wall > 0 else 0.0, "ttft_s": ttft, "tpot_s": tpot, "user_tps": user_tps,
        "prompt_tokens_mean": statistics.fmean(ptoks) if ptoks else None,
        "tokens_per_chunk": (ntok / max(1, sum(r["chunks"] for r in ok))) if ok else None,
        "sent_per_server": dict(targets.sent),
        "errors": [r["err"] for r in results if not r["ok"]][:5],
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if needle is not None:
        answers = [r["text"].strip() for r in ok]
        rec["needle"] = needle
        rec["needle_found"] = sum(str(needle) in a for a in answers)
        rec["answer"] = answers[0][:300] if answers else ""

    def f(p, scale=1.0, fmt="%.3f"):
        return "-" if not p else " / ".join(fmt % (p[k] * scale) for k in ("p50", "p95", "mean"))

    print("  requests ok/total : %d/%d" % (len(ok), args.requests))
    for e in rec["errors"]:
        print("    FAIL: %s" % e)
    print("  wall time         : %.1f s" % wall)
    print("  output tokens     : %d  (%.2f tokens per streamed chunk)" % (ntok, rec["tokens_per_chunk"] or 0))
    if rec["prompt_tokens_mean"]:
        print("  prompt tokens     : %.0f (mean)" % rec["prompt_tokens_mean"])
    print("  aggregate out t/s : %.1f" % rec["agg_tps"])
    print("  TTFT p50/p95/mean : %s s" % f(ttft))
    print("  per-user tok/s    : %s (p50/p95/mean)" % f(user_tps, fmt="%.1f"))
    print("  sent per server   : %s" % rec["sent_per_server"])
    if needle is not None:
        print("  needle %d found in %d/%d answers; answer: %s" % (needle, rec["needle_found"], len(ok),
                                                                 rec["answer"][:160].replace("\n", " ")))
    if args.json_out:
        with open(args.json_out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
