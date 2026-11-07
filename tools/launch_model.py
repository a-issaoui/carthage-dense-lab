#!/usr/bin/env python3
"""N5 D19: the per-launch decode cost model, validated leave-one-model-out on tools/launch_table.py's tables.

  python3 tools/launch_model.py [--hold shape] PREFIX:MODEL.cbin [...]   (>= 3: each predicted from the others)
  --hold shape: a capture is predicted with every model of its architecture left out (quantisation variants too)

Every constant is fitted on the OTHER models' launches and the GPU's SM count (cudaDeviceProp, via the capture's
device), so a model's prediction never sees its own measurements. Three launch kinds:
  GEMV   t = t0 + b / min(BW, active_SMs x Bsm) + drain x (b / grid) / Bsm
         b the launch's exact weight bytes, active_SMs = min(grid, SMs); four hardware constants: a fixed cost per
         launch (t0), the DRAM rate (BW), the rate one SM can draw (Bsm: why 4- or 28-block grids are slow), and the
         share of one block's time left in the last wave (drain)
  small  per kernel instantiation (the full template: a Hadamard-rotating ROT = true norm is other code than ROT =
         false): t = a + c x n, n its size from the config (hidden for norms / quantisers / embed, (heads + 2 x
         kv_heads) x head_dim for RoPE + the cache write, heads x context x head_dim for attention, intermediate for
         SiLU, vocab for argmax); an instantiation no other model ran is reported as unpredicted, never guessed
  gap    one constant per launch (graph replay between kernels)
The token's prediction is the sum, against the measured steady span. Validation table: per class and per token."""
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from cost_model import header  # noqa: E402

GEMV_ROLES = ("gateup", "down", "o", "qkv", "qk", "v", "head")
SMS = 14  # [measured] cudaDeviceProp.multiProcessorCount of the GTX 1650 the captures ran on (H26's registry next)


def size(role, c, ctx):
    """The config quantity a small kernel's time scales with (see the module docstring)."""
    if role.startswith(("decode_attention", "decode_tiled")):
        return c["heads"] * ctx * c["head_dim"]  # q.k and p.v work per layer (the 1.5B and 3B read equal K / V bytes)
    if role.startswith("rope_kv"):
        return (c["heads"] + 2 * c["kv_heads"]) * c["head_dim"]
    if role.startswith("silu_mul"):
        return c["intermediate"]
    if role.startswith("argmax"):
        return c["vocab"]
    return c["hidden"]


def load(spec):
    prefix, cbin = spec.split(":", 1)
    t = json.loads(Path(prefix + ".launches.json").read_text())
    c = header(cbin)["config"]
    ctx = json.loads(Path(prefix + ".split.json").read_text())["context"]
    rows = [dict(cl, model=Path(prefix).name, n=cl["per_token"], us=cl["us_median"],
                 b=cl["weight_bytes_total"] / cl["per_token"], x=size(cl["role"], c, ctx)) for cl in t["classes"]]
    shape = (c["model_type"], c["layers"], c["hidden"], c["intermediate"], c["heads"], c["kv_heads"], c["head_dim"])
    return {"name": Path(prefix).name, "cbin": Path(cbin).name, "shape": shape, "rows": rows, "span": t["span_us"],
            "launches": t["launches_per_token"],
            "gap": t["gap_us"]}


def gemv_t(r, p):
    t0, bw, bsm, dr = p
    return t0 + r["b"] / (min(bw, min(r["grid"], SMS) * bsm) * 1e3) + dr * (r["b"] / r["grid"]) / (bsm * 1e3)


def fit(train):
    g = [r for m in train for r in m["rows"] if r["role"] in GEMV_ROLES]
    loss = lambda p: sum(((gemv_t(r, p) - r["us"]) / r["us"]) ** 2 for r in g) if min(p) > 0 else 1e9  # noqa: E731
    p = minimize(loss, [2.6, 185.0, 15.0, 0.5], method="Nelder-Mead",
                 options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-12}).x
    small = {}
    for k in {r["kernel"] for m in train for r in m["rows"] if r["role"] not in GEMV_ROLES}:
        pts = [(r["x"], r["us"]) for m in train for r in m["rows"] if r["kernel"] == k]
        xs = {x for x, _ in pts}
        if len(xs) >= 2:
            c1, c0 = np.polyfit([x for x, _ in pts], [y for _, y in pts], 1)
        else:
            c1, c0 = 0.0, st.mean(y for _, y in pts)
        small[k] = (float(c0), float(c1))
    gap = sum(m["gap"] for m in train) / sum(m["launches"] for m in train)
    return {"gemv": [float(x) for x in p], "small": small, "gap_per_launch": gap}


def predict(m, f):
    out = []
    for r in m["rows"]:
        if r["role"] in GEMV_ROLES:
            t = gemv_t(r, f["gemv"])
        else:
            k = r["kernel"]
            if k not in f["small"]:
                out.append((r, None))
                continue
            c0, c1 = f["small"][k]
            t = c0 + c1 * r["x"]
        out.append((r, t))
    return out


HOLD = "cbin"


def main(argv: list[str]) -> int:
    global HOLD
    if argv[:2] == ["--hold", "shape"]:
        HOLD, argv = "shape", argv[2:]
    if len(argv) < 3:
        sys.exit(__doc__)
    ms = [load(a) for a in argv]
    worst, errs, report = 0.0, [], {}
    for held in ms:
        # every capture of the held-out model leaves the fit; with --hold shape, every model of the same architecture
        f = fit([m for m in ms if m[HOLD] != held[HOLD]])
        pr = predict(held, f)
        t0, bw, bsm, dr = f["gemv"]
        print(f"== {held['name']} (constants from the others: t0 {t0:.2f} us, BW {bw:.1f} GB/s, Bsm {bsm:.1f} GB/s, "
              f"drain {dr:.2f}; gap {f['gap_per_launch']:.3f} us per launch)")
        tot = 0.0
        unk = [r["kernel"] for r, t in pr if t is None]
        unk_us = sum(r["us"] * r["n"] for r, t in pr if t is None)
        for r, t in pr:
            if t is None:
                continue
            e = t / r["us"] - 1
            tot += t * r["n"]
            if r["role"] in GEMV_ROLES or abs(e) > 0.1:
                errs.append(abs(e))
            print(f"   {r['role'][:12]:12s} grid {r['grid']:5d} x{r['n']:3d}  {r['us']:8.2f} us  pred {t:8.2f}  {e:+6.1%}"
                  f"  (noise {r['spread_median']:.1%})")
        tot += f["gap_per_launch"] * held["launches"]
        e = tot / (held["span"] - unk_us) - 1  # the token less the unpredicted kernels' measured time
        worst = max(worst, abs(e))
        print(f"   TOKEN  measured {held['span']:.1f} us"
              + (f" less {unk_us:.1f} us unpredicted ({len(unk)} instantiations no other model ran)" if unk else "")
              + f"  predicted {tot:.1f} us  {e:+.2%}")
        report[held["name"]] = {"constants": f, "token_measured_us": held["span"], "token_predicted_us": tot,
                                "token_error": e, "unpredicted": unk, "unpredicted_us": unk_us}
    print(f"per-launch |error| median {st.median(errs):.1%}, max {max(errs):.1%}; worst token {worst:.2%}")
    Path(ROOT / "research/n5/results/d19_launch_model.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0 if not math.isnan(worst) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
