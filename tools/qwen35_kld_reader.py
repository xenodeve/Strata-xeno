"""DKV P1 (#297): read llama.cpp's `perplexity --kl-divergence-base` file (.kld) as log-probabilities.

Format (third_party/llama.cpp/tools/perplexity/perplexity.cpp, log_softmax l.79, writes l.468-525, process_logits):
  "_logits_" | int32 n_ctx | int32 n_vocab | int32 n_chunk | int32 tokens[n_chunk * n_ctx]
  then per chunk, rows for positions first .. n_ctx-2 where first = n_ctx/2, each row nv = 2*((n_vocab+1)/2) + 4 uint16:
  float32 scale, float32 min_log_prob, then n_vocab uint16 codes; log p = min_log_prob + scale * code.
  Logits below max - 16 are clipped to code 0, so tail mass under ~e^-16 of the top is not represented.
Row r of chunk c predicts tokens[c*n_ctx + first + r + 1].

Calibration: python tools/qwen35_kld_reader.py BASE.kld --hf-logits HF-logits.npy --hf-tokens HF-tokens.npy
"""
import argparse
import json

import numpy as np


class Kld:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(8) != b"_logits_":
                raise ValueError("not a llama.cpp logits file: " + path)
            self.n_ctx, self.n_vocab, self.n_chunk = (int(x) for x in np.frombuffer(f.read(12), dtype=np.int32))
            self.tokens = np.frombuffer(f.read(4 * self.n_chunk * self.n_ctx), dtype=np.int32).astype(np.int64)
            self.offset = f.tell()
        self.first = self.n_ctx // 2
        self.rows_per_chunk = self.n_ctx - 1 - self.first
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        need = self.offset + 2 * self.nv * self.rows_per_chunk * self.n_chunk
        self.mm = np.memmap(path, dtype=np.uint16, mode="r", offset=self.offset,
                            shape=(self.n_chunk, self.rows_per_chunk, self.nv))
        if need > __import__("os").path.getsize(path):
            raise ValueError("file shorter than its header says")

    def logprobs(self, chunk, r0=0, r1=None):
        """float64 [rows, n_vocab] log-probabilities of chunk `chunk`, rows r0..r1 (row r predicts position first+r+1)."""
        raw = np.asarray(self.mm[chunk, r0:r1])
        head = raw[:, :4].copy().view(np.float32)   # [rows, 2]: scale, min_log_prob
        codes = raw[:, 4:4 + self.n_vocab].astype(np.float64)
        return head[:, 1:2].astype(np.float64) + head[:, 0:1].astype(np.float64) * codes

    def positions(self, chunk):
        """Absolute token positions (within the chunk's n_ctx window) whose logits the rows hold: first .. n_ctx-2."""
        return np.arange(self.first, self.n_ctx - 1)


def kl_base(lp_base, lq):
    """KL(base || q) per row exactly as llama.cpp's --kl-divergence (perplexity.cpp log_softmax l.191): the stored base
    log-probs are used as stored (not renormalised) and only terms with log p_base > -16 are summed."""
    m = lp_base > -16.0
    return np.where(m, np.exp(lp_base) * (lp_base - lq), 0.0).sum(1)


def logsm(x):
    x = x.astype(np.float64)
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kld")
    ap.add_argument("--hf-logits", required=True)
    ap.add_argument("--hf-tokens", required=True)
    a = ap.parse_args()
    k = Kld(a.kld)
    hf = np.load(a.hf_logits, mmap_mode="r")
    ht = np.load(a.hf_tokens)
    info = {"n_ctx": k.n_ctx, "n_vocab": k.n_vocab, "n_chunk": k.n_chunk, "hf_rows": int(hf.shape[0]),
            "hf_vocab": int(hf.shape[1])}
    if k.n_vocab != hf.shape[1]:
        raise SystemExit("vocab mismatch: %s" % info)
    n = min(len(ht), k.n_ctx)
    same = int((k.tokens[:n] == ht[:n]).sum())
    info["tokens_equal_first_window"] = "%d/%d" % (same, n)
    if same != n:
        print(json.dumps(info, indent=1))
        raise SystemExit("token streams differ: calibration needs the same tokens")
    pos = k.positions(0)
    pos = pos[pos < hf.shape[0]]
    kls, agree = [], 0
    for s in range(0, len(pos), 128):
        p_idx = pos[s:s + 128]
        lq = logsm(np.asarray(hf[p_idx], dtype=np.float32))
        kls += kl_base(k.logprobs(0, s, s + len(p_idx)), lq).tolist()
        agree += int((lq.argmax(1) == k.logprobs(0, s, s + len(p_idx)).argmax(1)).sum())
    kl = np.array(kls)
    info.update({"rows_scored": len(kl), "positions": [int(pos[0]), int(pos[-1])], "top1_agree": agree,
                 "kl_median": float(np.median(kl)), "kl_p99": float(np.quantile(kl, 0.99)), "kl_max": float(kl.max()),
                 "kl_mean": float(kl.mean()), "kl_definition": "KL(file || hf) as llama.cpp: file not renormalised, terms with log p_file > -16"})
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
