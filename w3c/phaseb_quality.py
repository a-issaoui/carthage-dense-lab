#!/usr/bin/env python3
"""Phase-B quality screen for asymmetric W3, local GPTQ compensation, and mixed W3/W4 blocks."""
from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asym_format as A  # noqa: E402
import paths  # noqa: E402
import quant as Q  # noqa: E402

DOMAINS = ("prose", "code", "math", "multi", "wt2test")
SHRINK = (0.68, 0.76, 0.84, 0.90, 0.95, 1.00, 1.05)
SHIFT = (-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12)


def calibrated_diag(W: torch.Tensor, ex2: torch.Tensor, flags=0) -> A.AsymW3:
    """Choose scale/offset per [output,64] group using diagonal activation-weighted calibration error."""
    W = W.float()
    n, k = W.shape
    g = W.reshape(n, k // 64, 64)
    ew = ex2.float().reshape(1, k // 64, 64)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    span = (hi - lo).clamp(min=1e-8)
    mid = (hi + lo) * 0.5
    best_e = torch.full((n, k // 64), float("inf"), device=W.device)
    best_q = torch.zeros_like(g, dtype=torch.uint8)
    best_s = torch.empty((n, k // 64), device=W.device)
    best_o = torch.empty_like(best_s)
    for shrink in SHRINK:
        for shift in SHIFT:
            centre = mid + shift * span
            off = (centre - 0.5 * shrink * span).half().float()
            scale = (shrink * span / 7.0).clamp(min=1e-8).half().float().clamp(min=6e-8)
            q = torch.round((g - off) / scale).clamp(0, 7).to(torch.uint8)
            deq = q.float() * scale + off
            err = ((deq - g).square() * ew).sum(-1)
            better = err < best_e
            best_e = torch.where(better, err, best_e)
            best_s = torch.where(better, scale.squeeze(-1), best_s)
            best_o = torch.where(better, off.squeeze(-1), best_o)
            best_q = torch.where(better.unsqueeze(-1), q, best_q)
    return A.AsymW3(best_q.reshape(n, k).cpu(), best_s.t().half().cpu().contiguous(),
                    best_o.t().half().cpu().contiguous(), flags)


def local_gptq(W: torch.Tensor, H: torch.Tensor, base: A.AsymW3, damp=0.01) -> A.AsymW3:
    """GPTQ error feedback within each serialized group; no held-out data is used."""
    W = W.float()
    n, k = W.shape
    codes = torch.empty((n, k), dtype=torch.uint8, device=W.device)
    scales = base.scales.to(W.device).float()
    offsets = base.offsets.to(W.device).float()
    for g in range(k // 64):
        sl = slice(g * 64, (g + 1) * 64)
        # clone prevents diagonal damping from mutating H when H already has
        # matching dtype/device (the current caller keeps H on CPU, but this
        # invariant should not depend on that incidental placement).
        Hg = H[sl, sl].float().to(W.device).clone()
        Hg.diagonal().add_(damp * Hg.diagonal().mean().clamp(min=1e-8))
        Hinv = torch.linalg.cholesky(torch.linalg.inv(Hg), upper=True)
        work = W[:, sl].clone()
        s, o = scales[g], offsets[g]
        for i in range(64):
            wi = work[:, i]
            qi = torch.round((wi - o) / s).clamp(0, 7)
            codes[:, g * 64 + i] = qi.to(torch.uint8)
            deq = qi * s + o
            err = (wi - deq) / Hinv[i, i]
            work[:, i:] -= err[:, None] * Hinv[i, i:][None, :]
    return A.AsymW3(codes.cpu(), base.scales.clone(), base.offsets.clone(), base.flags)


def mixed_blocks(W: torch.Tensor, W3: torch.Tensor, W4: torch.Tensor, ex2: torch.Tensor, max_bpw=3.75):
    """Select whole [one output,64 inputs] blocks for W4; charge a one-bit mask per block."""
    n, k = W.shape
    blocks = n * (k // 64)
    base_bytes = blocks * 28  # asym W3: 24 code + 2 scale + 2 offset
    mask_bytes = (blocks + 7) // 8
    header_bytes = 64
    budget_bytes = int(max_bpw * n * k // 8)
    n_w4 = max(0, min(blocks, (budget_bytes - base_bytes - mask_bytes - header_bytes) // 8))
    wg, a, b = (z.reshape(n, k // 64, 64) for z in (W.float(), W3.float(), W4.float()))
    ew = ex2.float().reshape(1, k // 64, 64)
    gain = (((a - wg).square() - (b - wg).square()) * ew).sum(-1)
    idx = torch.topk(gain.flatten(), n_w4).indices
    mask = torch.zeros(blocks, dtype=torch.bool, device=W.device)
    mask[idx] = True
    out = torch.where(mask.reshape(n, k // 64, 1), b, a).reshape(n, k)
    actual_bytes = base_bytes + n_w4 * 8 + mask_bytes + header_bytes
    return out, {"w4_block_fraction": n_w4 / blocks, "w4_blocks": n_w4, "total_blocks": blocks,
                 "serialized_bytes_calculated": actual_bytes, "bpw": 8 * actual_bytes / (n * k),
                 "mask_bpw": 8 * mask_bytes / (n * k)}


def main():
    dev = "cuda"
    src = os.path.join(paths.ACTS, "L14_down")
    outdir = paths.out_dir(os.path.join(paths.ARTIFACTS, "phaseB", "quality_L14_down"))
    resultdir = paths.out_dir(os.path.join(paths.RESULTS, "phaseB"))
    W = torch.load(os.path.join(src, "W_bf16.pt")).float().to(dev)
    st = torch.load(os.path.join(src, "calib_stats.pt"))
    H, ex2 = st["H"], st["ex2"].float().to(dev)
    Wr = Q.rotate(W)
    Hr = Q.rotate(Q.rotate(H.float().to(dev)).t()).t().cpu().double()
    ex2r = torch.diagonal(Hr).float().to(dev)

    t0 = time.time()
    a_rtn = A.quantize_rtn(W)
    a_had = A.quantize_rtn(Wr, flags=1)
    a_cal = calibrated_diag(W, ex2)
    a_cal_had = calibrated_diag(Wr, ex2r, flags=1)
    print(f"calibrated formats in {time.time()-t0:.1f}s")
    a_gptq = local_gptq(W, H, a_cal)
    print(f"local GPTQ in {time.time()-t0:.1f}s")
    artifact_meta = {}
    for name, art in (("asym_rtn", a_rtn), ("asym_had_rtn", a_had), ("asym_cal_diag", a_cal),
                      ("asym_cal_had", a_cal_had), ("asym_local_gptq", a_gptq)):
        artifact_meta[name] = A.write(os.path.join(outdir, name + ".w3a"), art)

    W3s, b3s = Q.w3_sym(W)
    W4r, b4r = Q.w4_asym(W)
    shipped, b4s, had = Q.load_cbin_linear(paths.SHIPPED_CBIN, "layers.14.down")
    assert had
    mix, mixmeta = mixed_blocks(W, a_gptq.dequantize(dev), W4r, ex2)
    configs = [
        ("w3 symmetric RTN", "plain", W3s, b3s, {"storage": "calculated"}),
        ("w3 asymmetric RTN", "plain", a_rtn.dequantize(dev), a_rtn.serialized_bpw(), {"storage": "serialized"}),
        ("w3 asymmetric + Hadamard RTN", "rot", a_had.dequantize(dev), a_had.serialized_bpw(), {"storage": "serialized"}),
        ("w3 asymmetric calibrated diag", "plain", a_cal.dequantize(dev), a_cal.serialized_bpw(), {"storage": "serialized"}),
        ("w3 asymmetric calibrated + Hadamard", "rot", a_cal_had.dequantize(dev), a_cal_had.serialized_bpw(), {"storage": "serialized"}),
        ("w3 asymmetric local GPTQ", "plain", a_gptq.dequantize(dev), a_gptq.serialized_bpw(), {"storage": "serialized"}),
        ("mixed local-GPTQ W3 / RTN W4 blocks", "plain", mix, mixmeta["bpw"], {"storage": "calculated", **mixmeta}),
        ("w4 asymmetric RTN", "plain", W4r, b4r, {"storage": "calculated"}),
        ("w4 shipped GPTQ + Hadamard", "rot", shipped.to(dev), b4s, {"storage": "serialized source"}),
    ]
    agg = {n: {"rels": [], "coss": [], "d2": 0.0, "y2": 0.0, "max_abs": 0.0, "domains": {}} for n, *_ in configs}
    for dom in DOMAINS:
        X = torch.load(os.path.join(src, f"eval_{dom}.pt")).to(dev)
        yref = X @ W.t()
        # Use the shipped CUDA activation quantizer.  In particular, rotated
        # mode converts the original input to fp16 *before* the fp32 butterfly,
        # exactly as production does; Q.act_int8(Q.rotate(X)) inserted an
        # incorrect extra fp16 rounding after the transform.
        xq = {"plain": Q.act_int8_engine(X, rotate=False),
              "rot": Q.act_int8_engine(X, rotate=True)}
        for name, basis, We, _bpw, _extra in configs:
            y = xq[basis] @ We.t()
            met = Q.output_metrics(yref, y)
            d = (y-yref).double(); rel = d.norm(dim=1)/yref.double().norm(dim=1).clamp(min=1e-6)
            cos = torch.nn.functional.cosine_similarity(y.double(), yref.double(), dim=1)
            r=agg[name];r["rels"].append(rel.cpu());r["coss"].append(cos.cpu());r["d2"]+=d.square().sum().item();r["y2"]+=yref.double().square().sum().item();r["max_abs"]=max(r["max_abs"],d.abs().max().item());r["domains"][dom]=met
        del X,yref,xq
        torch.cuda.empty_cache()
        print("evaluated", dom)
    results=[]
    ref_energy=None
    for name,basis,_We,bpw,extra in configs:
        r=agg[name];rels=torch.cat(r["rels"]).float();coss=torch.cat(r["coss"]);energy=r["d2"]/r["y2"]
        row={"name":name,"basis":basis,"bpw":bpw,"max_abs":r["max_abs"],"cos_mean":coss.mean().item(),"rel_p50":torch.quantile(rels,.5).item(),"rel_p99":torch.quantile(rels,.99).item(),"energy":energy,"domains":r["domains"],**extra}
        results.append(row)
        if name=="w4 shipped GPTQ + Hadamard":ref_energy=energy
    for row in results: row["energy_vs_w4_shipped"]=row["energy"]/ref_energy
    meta={"date":time.strftime("%Y-%m-%d %H:%M:%S"),"seed":0,"calibration_tokens":int(st["n_tokens"]),"heldout_rows":5*8192,
          "group":64,"activation_quantizer":"shipped carthage_qlinear CUDA extension",
          "hadamard_order":"input fp16 round, then fp32 CUDA butterfly, then INT8 quantization",
          "calibrated_search":{"shrink":SHRINK,"shift":SHIFT},"local_gptq_damp":.01,"artifacts":artifact_meta}
    out={"meta":meta,"results":results}
    jp=os.path.join(resultdir,"phaseB_quality_L14_down.json")
    with open(jp,"w") as f:json.dump(out,f,indent=2)
    mp=os.path.join(resultdir,"phaseB_quality_L14_down.md")
    with open(mp,"w") as f:
        f.write("# Phase B quality screen — L14 down_proj\n\n")
        f.write("All fitting used calibration statistics only; 40,960 document-disjoint rows were held out. bpw includes the 64-byte W3 artifact header where serialized.\n\n")
        f.write("| configuration | bpw | max abs | cosine | rel-L2 p50 | rel-L2 p99 | energy | x shipped W4 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in results:f.write(f"| {r['name']} | {r['bpw']:.4f} | {r['max_abs']:.4f} | {r['cos_mean']:.5f} | {r['rel_p50']:.4f} | {r['rel_p99']:.4f} | {r['energy']:.3e} | {r['energy_vs_w4_shipped']:.2f} |\n")
    print(open(mp).read())


if __name__ == "__main__":
    main()
