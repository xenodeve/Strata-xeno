"""DKV P1 (#297): cross-path KL(batched || windows) per bucket of prompt rows, for the 32,768-cell cap test.

Usage: python tools/qwen35_xpath_kl.py SYN_DIR [--bucket 256] [--cap 32768]
Reads SYN_DIR/engine-batched.npz and SYN_DIR/engine-windows.npz (teacher-forced logit rows; the first len(tokens) rows are the
prompt's). Bands fixed before reading (posted on #297, 2026-12-02): any bucket from row CAP with median >= 10x the median of
the buckets before it -> the cap reaches a dense path; every such bucket <= 3x -> no effect seen; else ambiguous.
"""
import argparse
import json

import numpy as np


def logsm(x):
    x = x.astype(np.float64)
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("syn_dir")
    ap.add_argument("--bucket", type=int, default=256)
    ap.add_argument("--cap", type=int, default=32768)
    a = ap.parse_args()
    b = np.load(a.syn_dir + "/engine-batched.npz")
    w = np.load(a.syn_dir + "/engine-windows.npz")
    if not np.array_equal(b["tokens"], w["tokens"]):
        raise SystemExit("the two runs have different prompts")
    n = len(b["tokens"])
    kl = np.empty(n)
    for s in range(0, n, 1024):   # row chunks: 34,000 x vocab float64 at once is not needed
        e = min(s + 1024, n)
        p, q = logsm(b["rows"][s:e]), logsm(w["rows"][s:e])
        kl[s:e] = (np.exp(p) * (p - q)).sum(1)
    med = [float(np.median(kl[s:s + a.bucket])) for s in range(0, n, a.bucket)]
    starts = list(range(0, n, a.bucket))
    before = [m for s, m in zip(starts, med) if s + a.bucket <= a.cap]
    after = [(s, m) for s, m in zip(starts, med) if s >= a.cap]
    base = float(np.median(before)) if before else float("nan")
    ratios = [(s, m, m / base) for s, m in after]
    worst = max((r for _, _, r in ratios), default=float("nan"))
    verdict = ("no rows past the cap" if not ratios else "cap reaches a dense path" if worst >= 10
               else "no effect seen" if worst <= 3 else "ambiguous")
    out = {"rows": n, "bucket": a.bucket, "cap": a.cap, "median_before": base, "kl_median_all": float(np.median(kl)),
           "kl_p99_all": float(np.quantile(kl, 0.99)), "kl_max": float(kl.max()), "kl_max_row": int(kl.argmax()),
           "after": [{"start": s, "median": m, "ratio": r} for s, m, r in ratios], "worst_ratio": worst, "verdict": verdict}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
