"""Estimate the gain of prompt lookup drafts from tools/lookup_sim output (CPU only, no GPU numbers measured).

Usage: python bench\\lookup_policy.py <prefix>   (reads <prefix>.pos and <prefix>.idx)

Per output position the sim gives: match length L of the lookup, leading proposed tokens that equal the recorded
output (m, up to 7), tokens proposed (n). With a one-hot draft the chance to accept the first k drafts is the
target's probability of those k tokens, which is the chance that a recorded sample starts with them. So m is an
unbiased draw of the accepted count.

Step model (ms, env vars): MTP step C_M (verify 4 + catch-up + 3 drafts), lookup step C_L (no drafts), lookup step
with 8 verify rows C_L8 (a guess: 4 more link rows and wider GEMVs). MTP tokens per step are drawn from the measured
code distribution (bench\\out\\drafts_code.txt, 3.04 tok/step), either independent of the text (A) or, where the
lookup copy is right for 3+ tokens, mostly all-accepted (B: P(4) = 0.85), which is likely for copied text.
"""
import os
import sys

import numpy as np

C_M = float(os.environ.get("C_M", 21.4))
C_L = float(os.environ.get("C_L", 19.7))
C_L8 = float(os.environ.get("C_L8", 24.0))
MTP_A = np.array([0.145, 0.188, 0.149, 0.519])
MTP_COPY = np.array([0.03, 0.04, 0.08, 0.85])
BUCKETS = [(0, 0), (3, 3), (4, 5), (6, 7), (8, 11), (12, 15), (16, 31), (32, 63), (64, 64)]
REGIONS = ["reasoning", "content", "tool call"]


def load(prefix):
    pos = np.fromfile(prefix + ".pos", dtype=np.uint8).reshape(-1, 4)
    idx = np.fromfile(prefix + ".idx", dtype=np.int32).reshape(-1, 4)
    return pos, idx


def table(pos):
    L, m, n, reg = (pos[:, k].astype(np.int32) for k in range(4))
    tot = len(L)
    print(f"{tot} output positions")
    print("region share: " + ", ".join(f"{REGIONS[r]} {np.mean(reg == r) * 100:.1f}%" for r in range(3)))
    print("\nmatch L    share   E[min(m,3)]  P(m>=3)  E[m] (7)  P(m=7)")
    for lo, hi in BUCKETS:
        s = (L >= lo) & (L <= hi)
        if not s.any():
            continue
        mm = m[s]
        print(f"{lo:3d}-{hi:<3d} {np.mean(s) * 100:6.1f}%   {np.mean(np.minimum(mm, 3)):6.3f}     {np.mean(mm >= 3):6.3f}"
              f"   {np.mean(mm):6.3f}   {np.mean(mm == 7):6.3f}")
    for r in range(3):
        s = reg == r
        h = s & (L >= 8)
        print(f"{REGIONS[r]:9s}: L>=8 at {np.mean(L[s] >= 8) * 100:5.1f}% of its positions, there E[min(m,3)] "
              f"{np.mean(np.minimum(m[h], 3)) if h.any() else 0:.3f}, E[m] {np.mean(m[h]) if h.any() else 0:.3f}")


def walk(pos, idx, thr, kmax, copy_model, seed=1):
    """Tokens and ms for the whole data set. thr = None: MTP only. kmax 3 (verify 4) or 7 (verify 8)."""
    rng = np.random.default_rng(seed)
    L, m = pos[:, 0], pos[:, 1]
    tok = ms = 0.0
    n_look = 0
    o = 0
    for no in idx[:, 3]:
        Ls, ms_ = L[o:o + no], m[o:o + no]
        i = 0
        draws = rng.random(no + 1)
        while i < no:
            if thr is not None and Ls[i] >= thr:
                e = min(int(ms_[i]), kmax) + 1
                ms += C_L if kmax == 3 else C_L8
                n_look += 1
            else:
                dist = MTP_COPY if copy_model and ms_[i] >= 3 else MTP_A
                e = int(np.searchsorted(np.cumsum(dist), draws[i], side="right")) + 1
                ms += C_M
            e = min(e, no - i)
            tok += e
            i += e
        o += no
    return tok, ms, n_look


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    pos, idx = load(sys.argv[1])
    table(pos)
    print(f"\nstep ms: MTP {C_M}, lookup (4 rows) {C_L}, lookup (8 rows) {C_L8}")
    for copy_model in (False, True):
        name = "B (MTP near-perfect on copies)" if copy_model else "A (MTP independent of the text)"
        t0, ms0, _ = walk(pos, idx, None, 3, copy_model)
        base = t0 / ms0
        print(f"\nMTP model {name}: MTP only {t0 / (ms0 / C_M):.3f} tok/step, {base * 1000:.1f} tok/s")
        for kmax in (3, 7):
            for thr in (4, 6, 8, 12, 16, 24, 32):
                t, ms, nl = walk(pos, idx, thr, kmax, copy_model)
                print(f"  lookup if L >= {thr:2d}, verify {kmax + 1}: {t / ms * 1000:6.1f} tok/s ({(t / ms) / base * 100 - 100:+5.1f}%),"
                      f" lookup steps {nl}")


if __name__ == "__main__":
    main()
