#!/usr/bin/env python3
"""Per-token weight-byte budget of a Carthage .cbin artifact, and the bandwidth (Amdahl) ceiling on end-to-end
decode speedup if the W4 projections are re-encoded at a lower effective bits-per-weight.

This is arithmetic on the real serialized tensor sizes, not a measurement. It assumes decode is purely weight-
bandwidth bound with identical bandwidth efficiency for every format, so it is an UPPER bound: KV-cache reads,
attention, norms, launch gaps and any extra unpack instructions only push the real number lower.

    python3 w3c/budget.py models/cbin/qwen3-0.6b-gptq-had-v8.cbin --tok-s 274.02
"""
import argparse
import collections
import json
import struct


def read_header(path):
    with open(path, "rb") as f:
        if f.read(8) != b"CBIN0001":  # not an assert: python -O would skip the read
            raise SystemExit("not a CBIN0001 file")
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cbin")
    ap.add_argument("--tok-s", type=float, default=None, help="measured decode tok/s of this artifact")
    ap.add_argument("--targets", default="3.25,3.5,3.75", help="candidate bpw for the W4 projections")
    a = ap.parse_args()
    h = read_header(a.cbin)
    lin, ten = h["linears"], h["tensors"]

    by_class = collections.defaultdict(lambda: [0, 0])  # class -> [bytes, weights]
    for name, meta in lin.items():
        kind = name.split(".")[-1]
        cls = "lm_head" if kind == "lm_head" else f"W{meta['bits']} {kind}"
        b = sum(ten[t]["nbytes"] for t in ten if t.startswith(name + "."))
        by_class[cls][0] += b
        by_class[cls][1] += meta["n"] * meta["k"]
    lin_bytes = sum(v[0] for v in by_class.values())
    # every non-linear tensor is read at most once per token too (norms are tiny; the embedding is a 1-row gather)
    other = sum(t["nbytes"] for k, t in ten.items() if not any(k.startswith(n + ".") for n in lin))

    print(f"artifact: {a.cbin}")
    print(f"{'class':<14}{'MB/token':>10}{'bpw':>7}{'share':>8}")
    for cls, (b, w) in sorted(by_class.items(), key=lambda kv: -kv[1][0]):
        print(f"{cls:<14}{b / 1e6:>10.2f}{8 * b / w:>7.3f}{b / lin_bytes:>8.1%}")
    print(f"{'all linears':<14}{lin_bytes / 1e6:>10.2f}")
    print(f"non-linear tensors stored: {other / 1e6:.1f} MB (embedding gather reads ~2 KB/token; not counted)")
    if a.tok_s:
        print(f"implied linear-weight bandwidth at {a.tok_s} tok/s: {lin_bytes * a.tok_s / 1e9:.1f} GB/s "
              f"(GTX 1650 GDDR5 peak ~128 GB/s)")

    w4 = {c: v for c, v in by_class.items() if c.startswith("W4")}
    w4_b, w4_w = sum(v[0] for v in w4.values()), sum(v[1] for v in w4.values())
    print(f"\nW4 projections: {w4_b / 1e6:.2f} MB at {8 * w4_b / w4_w:.3f} bpw ({w4_b / lin_bytes:.1%} of bytes)")
    print("Re-encode ALL W4 projections, everything else unchanged (head, v, embeddings):")
    print(f"{'target bpw':>10}{'MB/token':>10}{'ceiling speedup':>17}{'ceiling tok/s':>15}")
    for t in [float(x) for x in a.targets.split(",")]:
        new = lin_bytes - w4_b + w4_w * t / 8
        s = lin_bytes / new
        print(f"{t:>10.2f}{new / 1e6:>10.2f}{s:>16.3f}x{(a.tok_s * s if a.tok_s else float('nan')):>15.1f}")
    need = 1.15
    t_need = 8 * (lin_bytes / need - (lin_bytes - w4_b)) / w4_w
    print(f"bpw needed on the W4 projections for a 1.15x bandwidth ceiling: {t_need:.3f}")


if __name__ == "__main__":
    main()
