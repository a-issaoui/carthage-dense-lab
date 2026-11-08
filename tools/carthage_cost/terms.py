"""One cost term per algorithm; each launch's inputs come from its plan row (data.py) and the model's config and tensor
table. Hardware facts come from the capture's own device (captures.json's gpu, from the nsys sqlite's TARGET_INFO_GPU):
a capture fitted on another machine keeps the SM count it ran with; never a constant here.

  gemv   d19kb: t = t0 + b / min(BW, min(grid, SMs) x Bsm_b / imb) + drain x imb x (b / grid) / Bsm_b,
         Bsm_b = Bsm x BITS / 4 (issue work per byte ~ weights per byte), imb = ceil(ngroups / KS) x KS / ngroups (the
         busiest k-slice warp: kernels/carthage_qlinear.cu qgemv2_body, warp ty walks groups ty, ty + KS, ...)
         d19blk (the default, 2026-11-08): per wave, the blocks in flight stream at R(n), 1 / R = 1 / BWp + 1 / (n x r0_b)
                (Little's law: each block holds a fixed in-flight window, r0_b = r0 x BITS / 4 by d19kb's issue-work
                argument; BWp the shared asymptote); full waves run n = slots = SMs x blocks per SM, the tail n = grid mod
                slots; t = t0 + the waves' bytes / R. FIXES D19's bandwidth sweep: equal bytes run alike across grids, and
                the single-wave occupancy and the tail wave carry the rest (A20)
         d19    D19 v1's form (tools/launch_model.py until carthage_cost replaced it), the baseline the default is
                validated against
  small  per kernel instantiation t = a + c x n, n the work size its algorithm scales with (size() below); an
         instantiation the fit never saw falls back to its kernel's other instantiations (the level is reported),
         and a kernel the fit never saw is unpredicted, never guessed
  attention   the same a + c x n, n = the busiest block's work x the waves: attended positions x 2 x heads x head_dim
              (the K and V elements each query head reads from L2; D20, queue 43b: L2 -> L1 sectors = G x the KV bytes,
              +0.1%) / grid x waves
  gap    one constant per launch (graph replay between kernels)"""
import functools
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from cost_model import header  # noqa: E402


@functools.lru_cache(None)
def tensors(model: str) -> dict:
    return header(ROOT / "models/cbin" / f"{model}.cbin")["tensors"]


def gemv_shape(cap: dict, l: dict) -> dict:
    """BITS from the kernel's template arguments (carthage_qlinear.cu: qgemv2_kernel / qgemv2_pair_kernel / qgemv2_pf_kernel
    <BITS, ...>; qgemv2_tri*_kernel <B3> packs three widths, so the q tensor's qweight rows over its K = hidden say it),
    the group count from the first tensor's scales rows, KS from the block (32 lanes x KS k-slices)."""
    name = "lm_head" if l["layer"] < 0 else f"layers.{l['layer']}.{l['op'].split('+')[0]}"
    t = tensors(cap["model"])
    qw, sc = t[f"{name}.qweight"]["shape"], t[f"{name}.scales"]["shape"]
    if l["base"].startswith("qgemv2_tri"):
        bits = 32 * qw[0] // cap["config"]["hidden"]
    else:
        m = re.search(r"<\s*(\d+)", l["kernel"])
        if not m:
            raise ValueError(f"{l['kernel']}: no BITS template argument")
        bits = int(m.group(1))
    return {"bits": bits, "ngroups": sc[0], "ks": l["block"] // 32}


def waves(l: dict, sms: int) -> int:
    """Waves of the launch's grid over the SMs at its blocks per SM (the plan's occupancy query)."""
    return math.ceil(l["grid"] / (sms * min(l["bps"], math.ceil(l["grid"] / sms))))


def gemv_features(cap: dict, l: dict) -> dict:
    s = gemv_shape(cap, l)
    return s | {"b": l["bytes"], "grid": l["grid"], "sms": cap["sms"], "slots": cap["sms"] * l["bps"],
                "m": cap["rows_m"]}


def gemv_d19(f: dict, p) -> float:
    """f's values are numbers or numpy arrays (fit.fit_gemv prices every launch at once)."""
    t0, bw, bsm, dr = p
    return t0 + f["b"] / (np.minimum(bw, np.minimum(f["grid"], f["sms"]) * bsm) * 1e3) + dr * (f["b"] / f["grid"]) / (bsm * 1e3)


def gemv_d19kb(f: dict, p) -> float:
    """d19k with the SM-bound rate in bytes proportional to the bit width: the issue work per byte scales with the
    weights per byte (a 32-bit word holds 32 / BITS weights to unpack and feed dp4a: 8 W4 weights for two dp4a, 4 W8
    for one), so W8 draws twice the bytes per issue slot (queue 43's ncu: the W8 head at 96.45% of DRAM peak). No new
    constant: the exponent is the instruction count's 1."""
    t0, bw, bsm, dr = p
    bsm_b = bsm * f["bits"] / 4
    imb = np.ceil(f["ngroups"] / f["ks"]) * f["ks"] / f["ngroups"]
    sm = np.minimum(f["grid"], f["sms"]) * bsm_b / imb
    return t0 + f["b"] / (np.minimum(bw, sm) * 1e3) + dr * imb * (f["b"] / f["grid"]) / (bsm_b * 1e3)


def gemv_d19blk(f: dict, p) -> float:
    """The block-level form (the module's doc): full waves at n = slots, a tail at n = grid mod slots."""
    t0, bwp, r0 = p
    if np.any(np.asarray(f["slots"]) <= 0):  # blocks_per_sm 0: the kernel cannot launch (Codex D19blk r1 #2)
        raise ValueError("gemv_d19blk: a launch with no block slots (blocks_per_sm 0)")
    r0_b = r0 * f["bits"] / 4 / f.get("m", 1)  # D20's M > 1 stage: M rows' dot work per weight byte (M = 1: unchanged)
    full = np.floor(f["grid"] / f["slots"])
    tail = f["grid"] - full * f["slots"]
    per_block = f["b"] / f["grid"]

    def rate(n):  # GB/s with n blocks in flight; n = 0 (no tail) contributes no bytes
        return 1.0 / (1.0 / bwp + 1.0 / (np.maximum(n, 1e-9) * r0_b))

    return t0 + (full * f["slots"] * per_block / rate(f["slots"]) + tail * per_block / rate(tail)) / 1e3


GEMV = {"d19": (gemv_d19, (2.6, 185.0, 15.0, 0.5)), "d19kb": (gemv_d19kb, (2.6, 185.0, 15.0, 0.5)),
        "d19blk": (gemv_d19blk, (3.0, 185.0, 90.0))}


def size(l: dict, cap: dict) -> float:
    """The work size a small kernel's time scales with, by algorithm (its base name), times the pass's rows (D20's M > 1
    stage: every row repeats the work; M = 1 unchanged)."""
    return _size(l, cap) * cap["rows_m"]


def _size(l: dict, cap: dict) -> float:
    c, b = cap["config"], l["base"]
    if l["algo"] == "attention":
        # the L2 -> L1 elements each query head reads (D20, queue 43b: x G), per block x the waves over the SMs: the
        # instantiation (G query heads per block) differs by model and context class, the per-block work does not
        work = cap["positions"] * 2 * c["heads"] * c["head_dim"]
        return work / l["grid"] * waves(l, cap["sms"])
    if b.startswith("rope_kv"):
        return (c["heads"] + 2 * c["kv_heads"]) * c["head_dim"]
    if b.startswith("silu_mul"):
        return c["intermediate"]
    if b.startswith("argmax"):
        return c["vocab"]
    return c["hidden"]  # norms, quantisers, the embedding gather
