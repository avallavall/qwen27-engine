# Prompt-cache test with a small RAM budget (--cache-ram): the cases where saving the live sequence must drop other
# cache entries first. Two bugs lived here (fixed 2026-10-07; the first one crashed the server after a Qwen Code
# compaction at ~150k tokens, Windows code 0xc0000374 = heap corruption):
#   swap: a saved sequence about to be loaded back was dropped to make room for the live one (freed list node).
#   restart: the checkpoint chosen for the restart was dropped to make room, and another checkpoint's state was
#            loaded at its position (wrong output, no error).
# Starts its own server (port 8081, no API key) once per case, so the GPUs must be free.
# Usage: .venv\Scripts\python.exe bench\test_cache_budget.py <q27_server.exe> <model.gguf>
# Prints PASS / FAIL per check, exits with 1 on any failure. About 3 minutes.
#
# RAM numbers for this model (q8_0 KV, 2 cards): a saved state is 149.7 MiB (both cards), KV is 0.0353 MiB per token.
# The budgets below put each case inside the window where the drop happens (see the comments in each case).
import json, os, subprocess, sys, time, urllib.error, urllib.request

EXE, MODEL = sys.argv[1], sys.argv[2]
PORT = 8081
URL = f"http://127.0.0.1:{PORT}"
CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "tok-corpus.txt")
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "test_cache_budget.log")
fails = 0


def check(name, ok, info=""):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        fails += 1


def post(path, body, timeout=600):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "replace")}
    except (urllib.error.URLError, ConnectionError) as e:
        return 0, {"error": str(e)}


class Server:
    def __init__(self, budget_mb):
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        env.pop("Q27_API_KEY", None)
        self.log = open(LOG, "a", encoding="utf-8")
        self.log.write(f"\n==== {EXE} --cache-ram {budget_mb}\n")
        self.log.flush()
        self.p = subprocess.Popen([EXE, "-m", MODEL, "--port", str(PORT), "--ctx", "32768", "--cache-ram", str(budget_mb)],
                                  stdout=self.log, stderr=self.log, env=env)
        for _ in range(300):
            if self.p.poll() is not None:
                raise RuntimeError(f"server exited at start (code {self.p.returncode}), see {LOG}")
            try:
                with urllib.request.urlopen(URL + "/health", timeout=2) as f:
                    if f.status == 200:
                        return
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError("server did not start")

    def alive(self):
        # a crashed process can stay a few seconds while Windows writes the crash report: ask /health too
        try:
            with urllib.request.urlopen(URL + "/health", timeout=10) as f:
                return f.status == 200 and self.p.poll() is None
        except Exception:
            return False

    def stop(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        self.log.close()
        time.sleep(3)  # let the driver release the VRAM


corpus = open(CORPUS, encoding="utf-8", errors="replace").read()


def filler(offset, chars):
    return corpus[offset:offset + chars]


def body(system, user, max_tokens):
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}


def answer(r):
    return r["choices"][0]["message"]["content"] if "choices" in r else ""


QUESTION = "\n\nThe secret word is {w}. What is the secret word? Reply with the word only."

# ---- swap: A is saved to RAM when B comes, B's checkpoints fill the budget, then A comes back. Saving B needs room;
# the only thing to drop is A, the sequence being loaded. Window (A, B ~6000 tokens): A survives B's checkpoints with
# budget >= ~1260 MiB; saving B must drop A with budget < ~1620 MiB.
A = body("You are assistant A.", filler(1_000_000, 21000) + QUESTION.format(w="APPLE"), 16)
B = body("You are assistant B.", filler(3_000_000, 21000) + QUESTION.format(w="BANANA"), 16)
print("case swap (budget 1440 MiB)", flush=True)
s = Server(1440)
try:
    st, r = post("/v1/chat/completions", A)
    check("swap: first request", st == 200 and "APPLE" in answer(r), f"{r.get('usage', {}).get('prompt_tokens')} tokens")
    st, r = post("/v1/chat/completions", B)
    check("swap: second request", st == 200 and "BANANA" in answer(r), f"{r.get('usage', {}).get('prompt_tokens')} tokens")
    st, r = post("/v1/chat/completions", A)
    check("swap: first conversation again", st == 200 and "APPLE" in answer(r),
          f"status {st}, cached {r.get('timings', {}).get('cache_n')}" if st else r.get("error", ""))
    check("swap: server still running", s.alive(), f"exit code {s.p.returncode}")
finally:
    s.stop()

# ---- restart: same system prompt (~3000 tokens), two different user messages (~6000 tokens). The second request
# restarts at the end of the system turn (checkpoint 0 of 3); saving the live sequence must drop checkpoints. Old
# code: it ended with only the last checkpoint and loaded that state at the system-turn position.
# Window (~9000 tokens): saving needs ~470 MiB; drops happen below ~917 MiB; the old code keeps one checkpoint (the
# wrong one) with budget >= ~620 MiB. Reference: the same two requests with the default budget (no drops).
SYS = "You are a code reviewer. Here is the code base:\n" + filler(5_000_000, 10500)
R1 = body(SYS, filler(7_000_000, 21000) + "\n\nSummarize this file in three sentences.", 80)
R2 = body(SYS, filler(9_000_000, 21000) + "\n\nSummarize this file in three sentences.", 80)
outs = {}
for budget in (8192, 690):
    print(f"case restart (budget {budget} MiB)", flush=True)
    s = Server(budget)
    try:
        st, r = post("/v1/chat/completions", R1)
        check(f"restart {budget}: first request", st == 200, f"{r.get('usage', {}).get('prompt_tokens')} tokens")
        st, r = post("/v1/chat/completions", R2)
        cached = r.get("timings", {}).get("cache_n", 0)
        check(f"restart {budget}: second request restarts at the system turn", st == 200 and cached > 2000,
              f"status {st}, cached {cached}")
        outs[budget] = answer(r)
        check(f"restart {budget}: server still running", s.alive(), f"exit code {s.p.returncode}")
    finally:
        s.stop()
check("restart: same answer with and without drops (greedy)", outs.get(690) == outs.get(8192) and outs.get(690),
      "\n  8192: " + repr(outs.get(8192, ""))[:160] + "\n   690: " + repr(outs.get(690, ""))[:160])

print(f"\n{'ALL PASS' if fails == 0 else f'{fails} FAIL'}  (server log: {LOG})")
sys.exit(1 if fails else 0)
