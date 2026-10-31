#!/usr/bin/env python3
"""CPU-only: order-0 code entropy of the SAME bf16 weights under different 4-bit quantizer definitions, to reconcile
the paper's 'int4 retains 0.6-1.0 bits' with the measured GPTQ+Hadamard g64 codes. RTN everywhere (no GPTQ)."""
import json
import sys

import numpy as np
import torch
from safetensors import safe_open

torch.set_num_threads(8)
HF = sys.argv[1]
LAYERS = [int(x) for x in sys.argv[2].split(",")]
OUT = sys.argv[3]
PROJ = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def H(codes, L):
    c = torch.bincount(codes.reshape(-1).long(), minlength=L).double()
    p = c[c > 0] / c.sum()
    return float(-(p * torch.log2(p)).sum())


def had64(w):  # w [N, K]: rotate the input dim in 64-blocks (orthonormal), as the engine's weights are W R
    h = torch.ones(1, 1)
    while h.shape[0] < 64:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    N, K = w.shape
    return (w.reshape(N, K // 64, 64) @ (h / 8.0)).reshape(N, K)


def sym_int4(w, amax):
    s = (amax / 7.0).clamp(min=1e-12)
    return (torch.clamp(torch.round(w / s), -8, 7) + 8)


def asym_group(w, g):
    N, K = w.shape
    wg = w.reshape(N, K // g, g)
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    s = ((hi - lo) / 15.0).clamp(min=1e-12)
    return torch.clamp(torch.round((wg - lo) / s), 0, 15)


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def mxfp4(w, b=32):  # E2M1 with shared power-of-two block scale (OCP MX style: scale = 2^(floor(log2 amax) - 2))
    N, K = w.shape
    wb = w.reshape(N, K // b, b)
    amax = wb.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    s = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    x = (wb / s).abs().clamp(max=6.0)
    idx = (x.unsqueeze(-1) - E2M1).abs().argmin(-1)
    return idx + 8 * (wb < 0).long()


def main():
    res, tot = {}, {}
    with safe_open(HF, "pt") as f:
        names = [f"model.layers.{l}.{p}.weight" for l in LAYERS for p in PROJ]
        for nm in names:
            w = f.get_tensor(nm).float()
            N, K = w.shape
            n = w.numel()
            row = {}
            bits16 = f.get_tensor(nm).view(torch.int16).to(torch.int32) & 0xFFFF
            row["bf16_full16_H0"] = H(bits16, 65536)
            row["bf16_exponent_H0 (of 8 bits)"] = H((bits16 >> 7) & 0xFF, 256)
            row["int8_sym_per_channel_H0"] = H(torch.clamp(torch.round(w / (w.abs().amax(1, keepdim=True) / 127)), -127, 127) + 127, 255)
            row["int4_sym_per_tensor_H0"] = H(sym_int4(w, w.abs().amax()), 16)
            row["int4_sym_per_channel_H0"] = H(sym_int4(w, w.abs().amax(1, keepdim=True)), 16)
            row["int4_asym_per_channel_H0"] = H(asym_group(w, K), 16)
            row["int4_asym_g128_H0"] = H(asym_group(w, 128), 16)
            row["int4_asym_g64_H0"] = H(asym_group(w, 64), 16)
            wr = had64(w)
            row["int4_asym_g64_hadamard_H0"] = H(asym_group(wr, 64), 16)
            row["int4_sym_per_channel_hadamard_H0"] = H(sym_int4(wr, wr.abs().amax(1, keepdim=True)), 16)
            row["fp4_e2m1_mx32_H0"] = H(mxfp4(w), 16)
            # tail statistics: absmax / std per output channel (median), per 64-group (median)
            sd = w.std(1)
            row["median_channel_amax_over_std"] = float((w.abs().amax(1) / sd).median())
            g = w.reshape(N, K // 64, 64)
            row["median_g64_range_over_std"] = float(((g.amax(-1) - g.amin(-1)) / g.std(-1)).median())
            gr = wr.reshape(N, K // 64, 64)
            row["median_g64_hadamard_range_over_std"] = float(((gr.amax(-1) - gr.amin(-1)) / gr.std(-1)).median())
            row["weights"] = n
            res[nm] = row
            for k, v in row.items():
                if k != "weights":
                    tot[k] = tot.get(k, 0.0) + v * n
            tot["weights"] = tot.get("weights", 0) + n
            print(nm, {k: round(v, 3) for k, v in row.items() if k != "weights"}, flush=True)
    W = tot.pop("weights")
    summary = {k: v / W for k, v in tot.items()}
    # Monte Carlo reference: i.i.d. Gaussian, 16-level min-max quantizer per group of g
    gen = torch.Generator().manual_seed(0)
    for g in (64, 128, 1536):
        x = torch.randn(20000, g, generator=gen)
        lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        q = torch.clamp(torch.round((x - lo) / ((hi - lo) / 15)), 0, 15)
        summary[f"gaussian_iid_asym_g{g}_H0"] = H(q, 16)
    print(json.dumps(summary, indent=1))
    json.dump({"layers": LAYERS, "summary_param_weighted": summary, "per_tensor": res}, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
