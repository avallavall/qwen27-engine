#!/usr/bin/env python3
"""Turn the JSON lines written by bench_serve.py into a Markdown comparison: one table per scenario,
one column group per server label. Usage: python summarize.py results.jsonl [more.jsonl ...]"""
import json
import sys


def load(paths):
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            recs += [json.loads(line) for line in fh if line.strip()]
    return recs


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def num(v, fmt):
    return "-" if v is None else fmt % v


def main():
    recs = load(sys.argv[1:])
    labels = list(dict.fromkeys(r["label"] for r in recs))
    last = {}
    for r in recs:                       # a later run of the same cell replaces an earlier one
        last[(r["label"], r["scenario"], r["concurrency"])] = r
    out = []
    titles = {"text": "Text (short prompt, 512 tokens out)", "image": "Image 800x600 + question (256 tokens out)",
              "long": "Long context (one request)"}
    for sc in ("text", "image", "long"):
        cells = {k: v for k, v in last.items() if k[1] == sc}
        if not cells:
            continue
        out.append("### " + titles[sc])
        out.append("")
        if sc == "long":
            out.append("| Server | Prompt tokens | Time to first token | Prompt reading tok/s | Gen tok/s | Code found |")
            out.append("|---|---|---|---|---|---|")
            for lb in labels:
                r = cells.get((lb, sc, 1))
                if not r:
                    continue
                pt, tt = r.get("prompt_tokens_mean"), g(r, "ttft_s", "p50")
                out.append("| %s | %s | %s | %s | %s | %s |" % (
                    lb, num(pt, "%.0f"), num(tt, "%.1f s"), num(pt / tt if pt and tt else None, "%.0f"),
                    num(g(r, "user_tps", "p50"), "%.1f"),
                    "%s/%s" % (r.get("needle_found"), r.get("ok")) if r.get("ok") else "FAILED"))
            out.append("")
            continue
        concs = sorted({k[2] for k in cells})
        head = "| Users |" + "".join(" %s tok/s total | %s TTFT p50 | %s tok/s per user |" % (lb, lb, lb)
                                     for lb in labels)
        out.append(head)
        out.append("|---|" + "---|---|---|" * len(labels))
        for c in concs:
            row = "| %d |" % c
            for lb in labels:
                r = cells.get((lb, sc, c))
                if not r:
                    row += " - | - | - |"
                    continue
                fail = " (%d failed)" % r["failed"] if r.get("failed") else ""
                row += " %s%s | %s | %s |" % (num(r.get("agg_tps"), "%.1f"), fail,
                                              num(g(r, "ttft_s", "p50"), "%.2f s"),
                                              num(g(r, "user_tps", "p50"), "%.1f"))
            out.append(row)
        pts = ["%s %.0f" % (lb, cells[(lb, sc, concs[0])]["prompt_tokens_mean"]) for lb in labels
               if (lb, sc, concs[0]) in cells and cells[(lb, sc, concs[0])].get("prompt_tokens_mean")]
        if pts:
            out.append("")
            out.append("Prompt tokens per request: " + ", ".join(pts) + ".")
        out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
