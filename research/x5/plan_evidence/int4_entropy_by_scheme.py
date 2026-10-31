"""CPU-only: Shannon entropy of INT4 codes under different quantization schemes.

Question: the "Approaching Shannon Bound" paper (arXiv 2606.15789) reports
"int4 retains only 0.6-1.0 bits of true entropy". Is that a property of the
weights, or of the (unspecified) INT4 scaling scheme? Carthage stores
group-64 (Hadamard-rotated, GPTQ) W4 codes; the repo already measured
3.687 bits/weight for its Qwen3-0.6B artifact.

Schemes (symmetric RTN, 16 levels -8..7, scale = absmax/7 with clamp):
  per_tensor   one scale per matrix
  per_row      one scale per output channel
  group64      one scale per 64 consecutive input weights
  had_group64  64-point normalized Walsh-Hadamard on each input group, then group64
Also reports relative reconstruction MSE ||W - Q(W)||^2 / ||W||^2 so a
low-entropy scheme that destroys the weights is visible.
Reads BF16 safetensors raw (no torch, no CUDA).
"""
import json
import struct
import sys

import numpy as np

PATH = sys.argv[1]
LAYERS = [int(x) for x in sys.argv[2].split(",")]
PROJ = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def load(f, hdr, base, name):
    m = hdr[name]
    a, b = m["data_offsets"]
    f.seek(base + a)
    raw = np.frombuffer(f.read(b - a), dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(m["shape"])


def hadamard(n):
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def quant(w, scale):
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.rint(w / scale), -8, 7)
    return q.astype(np.int8), q * scale


def entropy(q):
    c = np.bincount((q.astype(np.int16) + 8).ravel(), minlength=16).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def main():
    f = open(PATH, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    base = 8 + n
    H = hadamard(64)
    tot = {}
    for L in LAYERS:
        for p in PROJ:
            w = load(f, hdr, base, f"model.layers.{L}.{p}.weight")  # [out, in]
            O, K = w.shape
            res = {}
            # per tensor
            q, r = quant(w, np.abs(w).max() / 7.0)
            res["per_tensor"] = (entropy(q), float(((w - r) ** 2).sum() / (w ** 2).sum()))
            # per row
            q, r = quant(w, np.abs(w).max(axis=1, keepdims=True) / 7.0)
            res["per_row"] = (entropy(q), float(((w - r) ** 2).sum() / (w ** 2).sum()))
            # group 64
            g = w.reshape(O, K // 64, 64)
            q, r = quant(g, np.abs(g).max(axis=2, keepdims=True) / 7.0)
            res["group64"] = (entropy(q), float(((g - r) ** 2).sum() / (g ** 2).sum()))
            # hadamard + group 64 (orthonormal, so MSE in rotated space == original space)
            gh = g @ H
            q, r = quant(gh, np.abs(gh).max(axis=2, keepdims=True) / 7.0)
            res["had_group64"] = (entropy(q), float(((gh - r) ** 2).sum() / (gh ** 2).sum()))
            for k, (e, m) in res.items():
                a = tot.setdefault(k, [0.0, 0.0, 0])
                a[0] += e * w.size
                a[1] += m * w.size
                a[2] += w.size
            print(f"L{L:02d} {p:18s} " + " ".join(f"{k}={e:.3f}b/{m:.4f}" for k, (e, m) in res.items()),
                  flush=True)
    print("\nweighted over", sum(v[2] for v in tot.values()) // len(tot), "weights")
    for k, (es, ms, nw) in tot.items():
        print(f"{k:12s} entropy {es / nw:.3f} bits/weight   rel-MSE {ms / nw:.5f}")


if __name__ == "__main__":
    main()
