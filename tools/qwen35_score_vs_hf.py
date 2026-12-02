"""DKV P1 (#297): score a strata.exe --dump-logits file against the HF oracle (hf-2048-logits.npy, fp16), per position.

    python score_vs_hf.py <dump.bin> <hf-logits.npy> [--json OUT] [--ref full-q8-2048.json]

KL(HF || engine) per prompt position (row p = logits after reading token p), reported as median / p90 / p99 / max /
mean, per 256-position bucket, and top-1 agreement. With --ref, the CPU reference arms' kl_rows (same tokens) are
printed beside it, so the engine is read against its own math with the same quantisation, not only against HF.
"""
import argparse
import json
import numpy as np


def lsm(x):
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))


def stats(k):
    return {"median": float(np.median(k)), "p90": float(np.percentile(k, 90)), "p99": float(np.percentile(k, 99)),
            "max": float(k.max()), "mean": float(k.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("hf")
    ap.add_argument("--json")
    ap.add_argument("--ref")
    ap.add_argument("--bucket", type=int, default=256)
    a = ap.parse_args()
    raw = open(a.dump, "rb").read()
    n_vocab, rows = np.frombuffer(raw[:8], np.int32)
    eng = np.frombuffer(raw[8:], np.float32).reshape(int(rows), int(n_vocab))
    hf = np.load(a.hf, mmap_mode="r")
    # A shape mismatch is a hard failure: a vocab or row offset gives garbage KL that looks like drift.
    if int(n_vocab) != hf.shape[1]:
        raise SystemExit("vocab mismatch: engine %d, HF %d" % (n_vocab, hf.shape[1]))
    if eng.shape[0] < hf.shape[0]:
        raise SystemExit("engine dump has %d rows, fewer than HF's %d" % (eng.shape[0], hf.shape[0]))
    n = hf.shape[0]          # extra engine rows are the generated tail, not compared
    vocab = hf.shape[1]
    kls, top = [], []
    for s in range(0, n, 64):   # chunks: full-vocab float64 rows are 2 MB each
        h = lsm(np.asarray(hf[s:s + 64, :vocab]))
        e = lsm(eng[s:s + 64, :vocab])
        kls.extend((np.exp(h) * (h - e)).sum(axis=1).tolist())
        top.extend((h.argmax(1) == e.argmax(1)).tolist())
    k = np.array(kls)
    out = {"rows": n, "vocab_compared": vocab, "engine_vocab": int(n_vocab), "hf_vocab": int(hf.shape[1]),
           "top1": int(sum(top)), "all": stats(k),
           "by_pos": {b: stats(k[b:b + a.bucket]) for b in range(0, n, a.bucket)}, "kl_rows": k.tolist()}
    print("rows %d (vocab %d of engine %d / hf %d)  top-1 %d/%d" % (n, vocab, n_vocab, hf.shape[1], out["top1"], n))
    print("engine vs HF   median %.3g  p90 %.3g  p99 %.3g  max %.3g  mean %.3g" % tuple(out["all"][x] for x in
                                                                                         ("median", "p90", "p99", "max", "mean")))
    if a.ref:
        r = json.load(open(a.ref))["logits"]
        for arm, v in r.items():
            kr = np.array(v["kl_rows"][:n])
            s = stats(kr)
            print("ref %-10s median %.3g  p90 %.3g  p99 %.3g  max %.3g  mean %.3g" % (arm, s["median"], s["p90"], s["p99"],
                                                                                     s["max"], s["mean"]))
    for b, s in out["by_pos"].items():
        print("  pos %5d+  median %.3g  p99 %.3g  max %.3g  mean %.3g" % (b, s["median"], s["p99"], s["max"], s["mean"]))
    worst = np.argsort(k)[::-1][:10]
    print("worst rows: " + " ".join("%d:%.3g" % (i, k[i]) for i in worst))
    if a.ref:
        for arm, v in json.load(open(a.ref))["logits"].items():
            kr = np.array(v["kl_rows"][:n])
            print("  ref %-9s worst: " % arm + " ".join("%d:%.3g" % (i, kr[i]) for i in np.argsort(kr)[::-1][:10]))
    print("fp16 oracle: max |logit| %.1f, so its rounding is <= %.2g per logit" % (
        float(np.abs(np.asarray(hf[:n])).max()), float(np.abs(np.asarray(hf[:n])).max()) * 2 ** -11))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
