"""N5 D5, first slice: the dense decode cost model - exact compulsory bytes per kernel family from the artifact's own
tensor table, times from nsys profiles (tools/token_split.py), each family's achieved bandwidth and its share of the
ceiling, and a fitted model that predicts held-out contexts.

  python3 tools/cost_model.py bytes MODEL.cbin CTX                      bytes per token by family (exact, from the header)
  python3 tools/cost_model.py fit MODEL.cbin PREFIX [PREFIX ...]        calibrate on profiles, leave-one-out check

Families (what each kernel reads per decoded token, KV1 fp16 cache unless the profile's engine said otherwise):
  qkv     q / k / v weights, scales, offsets, biases (+ the RoPE row and the K / V row written)
  gateup  gate / up weights, scales, offsets
  o       o weights, scales, offsets          down    down weights, scales, offsets
  head    the LM head                         embed   one embedding row (its scales)
  attn    the K / V cache rows read: layers x 2 x ctx x KVH x head_dim x 2 bytes (fp16)
  norm    the norm weights (every layer's two + the final one)
The model: time(family) = bytes / BW(family) + launches x c, where BW is each family's achieved bandwidth on this GPU
(measured, never assumed) and c a fixed cost per launch (fitted). Attention is fitted as a + b * ctx per model from
the profiles' contexts. CEILING_GBS is the measured read bandwidth (build/membw, 2026-10-28)."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import token_split  # noqa: E402

CEILING_GBS = 188.1  # measured read bandwidth of this GPU (docs/ROADMAP.md section 10, build/membw)
KERNEL_FAMILY = {  # base kernel name -> family; attention kernels come from dispatch.json (token_split)
    "qgemv2_tri_rope_kernel": "qkv", "qgemv2_tri_kernel": "qkv", "qgemv2_tri_nc1_kernel": "qkv",
    "qgemv2_pair_silu_quant_kernel": "gateup", "qgemv2_pair_kernel": "gateup", "qgemv2_resnorm_quant_kernel": "o+down",
    "qgemv2_resnorm_quant_gen_kernel": "o+down", "qgemv2_head_argmax_kernel": "head", "qgemv2_kernel": "linear",
    "qgemv2_pf_kernel": "linear", "qgemv2_ks_kernel": "linear", "qgemv2_pf_ks_kernel": "linear",
    "qgemv_kernel": "linear", "qgemv_hb_kernel": "linear",
}


def header(cbin):
    with open(cbin, "rb") as f:
        if f.read(8) != b"CBIN0001":
            raise SystemExit(f"{cbin}: not a .cbin")
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def family_bytes(cbin, ctx):
    """Compulsory bytes per decoded token by family, from the tensor table (exact; the KV term from the config)."""
    h = header(cbin)
    c, T = h["config"], h["tensors"]
    if c.get("moe"):  # the routed experts are not in these families (N5 G356 f): refused, never zero MLP bytes
        raise SystemExit("a MoE model: its bytes are tools/carthage_cost/moe.py's (python3 -m tools.carthage_cost.moe)")
    fam = {"qkv": 0, "gateup": 0, "o": 0, "down": 0, "head": 0, "embed": 0, "norm": 0, "attn": 0}
    for name, t in T.items():
        b, parts = t["nbytes"], name.split(".")
        if name.startswith("layers.") and len(parts) >= 4:
            role = parts[2]
            if role in ("q", "k", "v"):
                fam["qkv"] += b
            elif role in ("gate", "up"):
                fam["gateup"] += b
            elif role in ("o", "down"):
                fam[role] += b
            elif "norm" in role:
                fam["norm"] += b
        elif name.startswith("lm_head"):
            fam["head"] += b
        elif name.startswith("embed"):
            fam["embed"] += b // c["vocab"]  # one row of the table (and of its scales) per token
        elif "norm" in name:
            fam["norm"] += b
        elif name.startswith("rope") and t.get("shape"):  # one row of each RoPE table per token (review #1)
            fam["qkv"] += b // max(1, int(t["shape"][0]))
    kvh, d = c["kv_heads"], c["head_dim"]
    fam["attn"] = c["layers"] * 2 * ctx * kvh * d * 2  # K and V rows read, fp16
    fam["qkv"] += c["layers"] * 2 * kvh * d * 2  # the new K / V row written
    return fam


def measured(prefix, attn_names):
    """Per-token ms by family from a token_split profile, and the per-token wall / gap."""
    s = token_split.split(prefix)
    fam = {}
    for k, v in s["kernels"].items():
        f = "attn" if k in attn_names else KERNEL_FAMILY.get(k, "small")
        fam[f] = fam.get(f, 0.0) + v["ms_per_token"]
    return s["context"], fam, s["wall_ms"], s["gap_ms"]


def achieved(cbin, prefix):
    """Each family's achieved bandwidth (GB/s) and share of the ceiling at the profile's context."""
    ctx, ms, wall, gap = measured(prefix, token_split.attention_kernels())
    b = family_bytes(cbin, ctx)
    if "linear" in ms and "o+down" not in ms:  # unfused path (Qwen2.5): o and down run as qgemv2_kernel
        b["linear"] = b.pop("o") + b.pop("down")
        if "head" not in ms:  # ... and the head too, unless it has its own argmax kernel (review #2)
            b["linear"] += b.pop("head")
    else:  # fused path (the 0.6B's accepted configuration): o / down in qgemv2_resnorm_quant, the head on its own
        b["o+down"] = b.pop("o") + b.pop("down")
    rows = {}
    for f, t in ms.items():
        if f in b and t > 0:
            gbs = b[f] / (t * 1e-3) / 1e9
            rows[f] = {"ms": t, "bytes": b[f], "gbs": gbs, "of_ceiling": gbs / CEILING_GBS}
        else:
            rows[f] = {"ms": t}
    total = sum(b.values())
    return {"context": ctx, "wall_ms": wall, "gap_ms": gap, "bytes_per_token": total,
            "token_of_ceiling": total / (wall * 1e-3) / 1e9 / CEILING_GBS, "families": rows}


def fit(cbin, prefixes):
    """Calibrate on the profiles; predict each one with a model fitted on the others (leave-one-out on the context)."""
    pts = [achieved(cbin, p) for p in prefixes]
    out = []
    for held in pts:
        # leave one CONTEXT out (review #3): no profile at the held context trains its own prediction
        rest = [p for p in pts if p["context"] != held["context"]]
        if not rest:  # no other context to fit on (review 2 #8): no leave-one-out row, rather than a self-fit
            continue
        # non-attention time per token: the mean of the others (it does not depend on the context, D8's claim)
        nonattn = sum(p["wall_ms"] - p["families"].get("attn", {}).get("ms", 0.0) for p in rest) / len(rest)
        # attention: a + b * ctx through the others (one point: proportional)
        xs = [p["context"] for p in rest]
        ys = [p["families"].get("attn", {}).get("ms", 0.0) for p in rest]
        if len(set(xs)) >= 2:
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)
            a = my - slope * mx
        elif xs[0] > 0:
            slope, a = ys[0] / xs[0], 0.0
        else:  # one point at context 0: its attention time is the intercept (review #4)
            slope, a = 0.0, ys[0]
        pred = nonattn + a + slope * held["context"]
        out.append({"context": held["context"], "measured_ms": held["wall_ms"], "predicted_ms": pred,
                    "miss": pred / held["wall_ms"] - 1, "token_of_ceiling": held["token_of_ceiling"]})
    return pts, out


def main(argv):
    if len(argv) >= 4 and argv[1] == "bytes":
        b = family_bytes(argv[2], int(argv[3]))
        for k, v in b.items():
            print(f"{k:8s} {v / 1e6:10.2f} MB")
        print(f"{'total':8s} {sum(b.values()) / 1e6:10.2f} MB per token")
        return 0
    if len(argv) >= 4 and argv[1] == "fit":
        pts, loo = fit(argv[2], argv[3:])
        for p in pts:
            print(f"ctx {p['context']}: wall {p['wall_ms']:.3f} ms, {p['bytes_per_token'] / 1e6:.1f} MB -> "
                  f"{p['token_of_ceiling']:.1%} of the {CEILING_GBS} GB/s ceiling (gaps {p['gap_ms']:.3f} ms)")
            for f, r in sorted(p["families"].items(), key=lambda kv: -kv[1]["ms"]):
                extra = f"  {r['gbs']:6.1f} GB/s = {r['of_ceiling']:.0%}" if "gbs" in r else ""
                print(f"   {f:8s} {r['ms']:7.3f} ms{extra}")
        if len(loo) > 1:
            print("leave-one-out (each context predicted from the others):")
            for r in loo:
                print(f"   ctx {r['context']}: predicted {r['predicted_ms']:.3f} ms, measured {r['measured_ms']:.3f} "
                      f"-> {r['miss']:+.1%}")
        return 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
