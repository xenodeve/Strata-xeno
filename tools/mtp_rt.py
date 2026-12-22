"""tools/mtp_rt.py - plan v0.3 P6: the MTP draft layer's runtime files, from the packed MTP GGUF.

    python tools/mtp_rt.py --gguf <Strata>/mtp-bf16/mtp-q2_0.gguf --out <Strata>/mtp-bf16/rt

Writes
  experts.bin   512 routed experts in the engine's blob layout (`include/strata/kernels/cpu/expert.hpp`): gate/up
                rows interleaved (2r = gate r, 2r+1 = up r), then down rows; the Q2_0 codes in one plane and the fp16
                scales in another.  A lossless relayout of the GGUF's Q2_0 blocks (same bytes, `cpu_expert_fixture.py`).
  dense.bin     every other tensor: the large projections quantized to Q8_0 (ggml's reference rounding) so the
                engine's multi-column MMVQ can run them; the hyper-connection and router weights kept BF16; the
                RMSNorm weights as F32 with the Gemma "+1" applied (vLLM GemmaRMSNorm scales by 1 + w).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)
Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray) -> bytes:
    """gu: (1280, 720) Q2_0 rows (gate rows 0..639, up rows 640..1279); dn: (2560, 180)."""
    gub = gu.reshape(2 * FF, H // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:FF]
    inter[1::2] = gub[FF:]
    dnb = dn.reshape(H, FF // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == BLOB, len(out)
    return out


def q4_0_rows(x: np.ndarray) -> bytes:
    """ggml quantize_row_q4_0_ref: d = max / -8 (signed max), 32 values -> 18 bytes."""
    b = x.reshape(-1, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=1)
    mx = b[np.arange(b.shape[0]), idx][:, None]
    d = mx / -8.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
    q = np.minimum(15, np.trunc(b * inv + 8.5)).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequant_q8_0(raw: np.ndarray) -> np.ndarray:
    b = raw.reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    return (b[:, 2:].view(np.int8).astype(np.float32) * d)


def f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u = (u + ((u >> 16) & 1) + 0x7FFF) >> 16
    return u.astype("<u2").tobytes()


def pack_qwen4_gguf_mtp(r: gguf.GGUFReader, out: Path, expert_fmt: str) -> int:
    """Pack Unsloth/llama.cpp blk.<L>.* MTP GGUF (e.g. Qwen4-35B-A3B blk.40.*) into rt dir."""
    tens = {t.name: t for t in r.tensors}
    # Find MTP block index (e.g. blk.40)
    pfx = None
    for name in tens:
        if name.endswith(".nextn.eh_proj.weight") and name.startswith("blk."):
            pfx = name[: name.index(".nextn.") + 1]
            break
    assert pfx is not None, "No blk.<L>.nextn.eh_proj.weight found in GGUF"
    g_t = tens[pfx + "ffn_gate_exps.weight"]
    u_t = tens[pfx + "ffn_up_exps.weight"]
    d_t = tens[pfx + "ffn_down_exps.weight"]
    n_embd, n_ff, n_exp = int(g_t.shape[0]), int(g_t.shape[1]), int(g_t.shape[2])
    assert int(g_t.tensor_type) == 8 and int(u_t.tensor_type) == 8 and int(d_t.tensor_type) == 8, "expected Q8_0 MTP experts"
    g_raw = np.asarray(g_t.data).reshape(n_exp, n_ff, (n_embd // 32) * 34)
    u_raw = np.asarray(u_t.data).reshape(n_exp, n_ff, (n_embd // 32) * 34)
    d_raw = np.asarray(d_t.data).reshape(n_exp, n_embd, (n_ff // 32) * 34)

    fmt_id = {"q4_0": 2, "q8_0": 8}[expert_fmt]
    blob_bytes = 0
    with open(out / "experts.bin", "wb") as f:
        for e in range(n_exp):
            if expert_fmt == "q8_0":
                blob = g_raw[e].tobytes() + u_raw[e].tobytes() + d_raw[e].tobytes()
            else:
                blob = (
                    q4_0_rows(dequant_q8_0(g_raw[e]))
                    + q4_0_rows(dequant_q8_0(u_raw[e]))
                    + q4_0_rows(dequant_q8_0(d_raw[e]))
                )
            if e == 0:
                blob_bytes = len(blob)
            f.write(blob)
    (out / "experts_fmt.txt").write_text(f"{fmt_id} {fmt_id} {blob_bytes}\n", encoding="utf-8")

    def to_f32(t) -> np.ndarray:
        raw = np.asarray(t.data)
        tt = int(t.tensor_type)
        if tt == 0:
            return raw.astype(np.float32)
        if tt == 30:  # BF16
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        if tt == 8:  # Q8_0
            return dequant_q8_0(raw)
        raise ValueError(f"unsupported tensor type {tt} for {t.name}")

    # Canonical MTP dense names expected by src/core/mtp.cpp
    lines = []
    off = 0

    def emit(fo, short: str, kind: str, rows: int, cols: int, raw: bytes):
        nonlocal off
        pad = (-off) % 256
        fo.write(b"\0" * pad)
        off += pad
        fo.write(raw)
        lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
        off += len(raw)

    hc = int(r.get_field("qwen4exp.hyper_connection.count").contents())
    hc_lr = int(r.get_field("qwen4exp.hyper_connection.low_rank").contents())

    with open(out / "dense.bin", "wb") as fo:
        # 1. F32 norms (GGUF already has Gemma +1 applied)
        f32_map = {
            "nextn.enorm.weight": "pre_fc_norm_embedding.weight",
            "nextn.hnorm.weight": "pre_fc_norm_hidden.weight",
            "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
            "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
            "nextn.hc_head_norm.weight": "hyper_connection_mixer.hc_norm.weight",
            "attn_q_norm.weight": "self_attn.q_norm.weight",
            "attn_k_norm.weight": "self_attn.k_norm.weight",
        }
        for src_suf, dst in f32_map.items():
            a = to_f32(tens[pfx + src_suf]).reshape(-1)
            emit(fo, dst, "f32", 1, a.size, a.astype("<f4").tobytes())

        # 2. eh_proj [2*n_embd, n_embd] Q8_0 -> fc_embedding [n_embd, n_embd] + fc_hidden [n_embd, n_embd] (lossless Q8_0)
        eh = tens[pfx + "nextn.eh_proj.weight"]
        assert int(eh.tensor_type) == 8 and int(eh.shape[0]) == 2 * n_embd and int(eh.shape[1]) == n_embd
        eh_blocks = np.asarray(eh.data).reshape(n_embd, 2 * (n_embd // 32), 34)
        half = n_embd // 32
        emit(fo, "fc_embedding.weight", "q8_0", n_embd, n_embd, eh_blocks[:, :half, :].tobytes())
        emit(fo, "fc_hidden.weight", "q8_0", n_embd, n_embd, eh_blocks[:, half:, :].tobytes())

        # 3. Direct Q8_0 projections (lossless raw bytes)
        q8_map = {
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_output.weight": "self_attn.o_proj.weight",
            "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
            "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
            "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
        }
        for src_suf, dst in q8_map.items():
            t = tens[pfx + src_suf]
            cols, rows = int(t.shape[0]), int(t.shape[1])
            raw = np.asarray(t.data).tobytes() if int(t.tensor_type) == 8 else q8_0(to_f32(t).reshape(rows, cols))
            emit(fo, dst, "q8_0", rows, cols, raw)

        # 4. BF16 hyper-connections & routers
        for kind_pfx, dst_pfx in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            di = tens[pfx + f"{kind_pfx}_down_inject.weight"]
            cols, rows = int(di.shape[0]), int(di.shape[1])
            assert rows == hc_lr + hc
            f32_di = to_f32(di).reshape(rows, cols)
            emit(fo, f"{dst_pfx}.input_mix_weight_down.weight", "bf16", hc_lr, cols, f32_to_bf16_bytes(f32_di[:hc_lr]))
            emit(fo, f"{dst_pfx}.block_inject_weight.weight", "bf16", hc, cols, f32_to_bf16_bytes(f32_di[hc_lr:]))
            up = tens[pfx + f"{kind_pfx}_up.weight"]
            ucols, urows = int(up.shape[0]), int(up.shape[1])
            emit(fo, f"{dst_pfx}.input_mix_weight_up.weight", "bf16", urows, ucols, f32_to_bf16_bytes(to_f32(up).reshape(urows, ucols)))

        for src_suf, dst in (
            ("nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight"),
            ("nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight"),
            ("ffn_gate_inp.weight", "mlp.gate.weight"),
            ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
        ):
            t = tens[pfx + src_suf]
            cols = int(t.shape[0])
            rows = int(t.shape[1]) if len(t.shape) > 1 else 1
            emit(fo, dst, "bf16", rows, cols, f32_to_bf16_bytes(to_f32(t).reshape(rows, cols)))

    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Qwen4 MTP ({expert_fmt}): experts.bin {n_exp * blob_bytes} B ({n_exp} x {blob_bytes} B), dense.bin {off} B, {len(lines)} tensors -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", choices=("q4_0", "q8_0"), default="q4_0", help="expert format for blk.<L>.* GGUF")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    if "mtp.layers.0.mlp.experts.gate_up_proj" not in tens:
        return pack_qwen4_gguf_mtp(r, out, a.experts)
    gu = np.asarray(tens["mtp.layers.0.mlp.experts.gate_up_proj"].data)
    dn = np.asarray(tens["mtp.layers.0.mlp.experts.down_proj"].data)
    assert gu.shape == (NE, 2 * FF, 720) and dn.shape == (NE, H, 180), (gu.shape, dn.shape)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(blob_of(gu[e], dn[e]))
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, t in tens.items():
            if "experts." in name:
                continue
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            data = np.asarray(t.data)
            if int(t.tensor_type) == 0:        # F32 norm weights: raw GemmaRMSNorm w -> 1 + w
                arr = (data.astype(np.float32) + 1.0)
                raw, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            else:                              # BF16
                u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
                u16 = u16.reshape(data.shape[0], -1)
                rows, cols = u16.shape
                if short in Q8:
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {NE * BLOB} B, dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
