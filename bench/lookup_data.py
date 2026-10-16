"""Turn Qwen Code chat histories into samples for tools/lookup_sim (prompt lookup measurement).

Usage: python bench\\lookup_data.py <out.jsonl> [chats dir]   (default: ~/.qwen/projects)

Every assistant record written by the local model becomes one sample: the messages Qwen Code sent before it
(walked up the parentUuid chain; a chat_compression record replaces everything before it with its summary) and
the record itself (reasoning, content, tool calls). Qwen Code does not send old reasoning back, so context
assistant messages carry content and tool calls only. One output line per chat file:
  {"file": name, "msgs": [OpenAI messages], "samples": [{"ctx": [message indices], "out": index}]}
The system prompt and tool list are not in the chat files; the first line holds stand-ins taken from a logged
Qwen Code request (bench/out/qwen/*/logs): {"system": text, "tools": [...]}.
"""
import glob
import json
import os
import sys

MODEL = "qwen3.8-27b-local"


def parts_of(rec):
    return (rec.get("message") or {}).get("parts") or []


def convert(role, parts, with_reasoning):
    """Gemini-style parts -> OpenAI messages (a tool_result record gives one tool message per response)."""
    out = []
    if role == "model":
        thought = "".join(p.get("text", "") for p in parts if p.get("thought") and "text" in p)
        text = "".join(p.get("text", "") for p in parts if not p.get("thought") and "text" in p)
        calls = []
        for p in parts:
            fc = p.get("functionCall")
            if fc:
                calls.append({"id": fc.get("id", ""), "type": "function",
                              "function": {"name": fc.get("name", ""), "arguments": fc.get("args") or {}}})
        m = {"role": "assistant", "content": text}
        if calls:
            m["tool_calls"] = calls
        if with_reasoning:
            m["reasoning_content"] = thought
        out.append(m)
        return out
    texts = []
    for p in parts:
        fr = p.get("functionResponse")
        if fr:
            resp = fr.get("response") or {}
            body = resp.get("output")
            if body is None:
                body = resp.get("error", json.dumps(resp, ensure_ascii=False))
            if not isinstance(body, str):
                body = json.dumps(body, ensure_ascii=False)
            out.append({"role": "tool", "tool_call_id": fr.get("id", ""), "content": body})
        elif "text" in p:
            texts.append(p["text"])
    if texts:
        out.append({"role": "user", "content": "".join(texts)})
    return out


def file_samples(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    by = {r["uuid"]: r for r in recs}
    msgs = []
    rec_msgs = {}  # uuid -> message indices of that record (context form)

    def msgs_of(r):
        if r["uuid"] in rec_msgs:
            return rec_msgs[r["uuid"]]
        idx = []
        if r.get("type") == "system" and r.get("subtype") == "chat_compression":
            for h in (r.get("systemPayload") or {}).get("compressedHistory") or []:
                for m in convert(h.get("role"), h.get("parts") or [], False):
                    msgs.append(m)
                    idx.append(len(msgs) - 1)
        elif r.get("type") in ("user", "assistant", "tool_result"):
            role = (r.get("message") or {}).get("role")
            for m in convert(role, parts_of(r), False):
                msgs.append(m)
                idx.append(len(msgs) - 1)
        rec_msgs[r["uuid"]] = idx
        return idx

    samples = []
    for r in recs:
        if r.get("type") != "assistant" or r.get("model") != MODEL:
            continue
        chain = []
        p = r.get("parentUuid")
        seen = set()
        while p and p in by and p not in seen:
            seen.add(p)
            q = by[p]
            chain.append(q)
            if q.get("type") == "system" and q.get("subtype") == "chat_compression":
                break
            p = q.get("parentUuid")
        ctx = []
        for q in reversed(chain):
            ctx.extend(msgs_of(q))
        if not ctx:
            continue
        out = convert("model", parts_of(r), True)[0]
        if not out["content"] and not out.get("tool_calls") and not out["reasoning_content"]:
            continue
        msgs.append(out)
        samples.append({"ctx": ctx, "out": len(msgs) - 1})
    return msgs, samples


def stand_ins(root):
    best = None
    for f in glob.glob(os.path.join(root, "bench", "out", "qwen", "*", "logs", "*.json")):
        try:
            j = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        req = j.get("request") or {}
        ms = req.get("messages") or []
        if not ms or ms[0].get("role") != "system" or not isinstance(ms[0].get("content"), str):
            continue
        key = (len(req.get("tools") or []), len(ms[0]["content"]))
        if best is None or key > best[0]:
            best = (key, ms[0]["content"], req.get("tools") or [])
    if best is None:
        raise SystemExit("no logged Qwen Code request with a system prompt found")
    return best[1], best[2]


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out_path = sys.argv[1]
    chats = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/.qwen/projects")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    system, tools = stand_ins(root)
    files = sorted(glob.glob(os.path.join(chats, "*", "chats", "*.jsonl")) +
                   glob.glob(os.path.join(chats, "*", "subagents", "*", "*.jsonl")))
    n_s = 0
    with open(out_path, "w", encoding="utf-8") as o:
        o.write(json.dumps({"system": system, "tools": tools}, ensure_ascii=False) + "\n")
        for f in files:
            msgs, samples = file_samples(f)
            if not samples:
                continue
            n_s += len(samples)
            name = os.path.relpath(f, chats)
            o.write(json.dumps({"file": name, "msgs": msgs, "samples": samples}, ensure_ascii=False) + "\n")
            print(f"{len(samples):5d} samples  {name}")
    print(f"{n_s} samples from {len(files)} files -> {out_path}")


if __name__ == "__main__":
    main()
