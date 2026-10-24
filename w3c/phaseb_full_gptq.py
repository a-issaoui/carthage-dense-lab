#!/usr/bin/env python3
"""High-information follow-up using the standalone full-Hessian GPTQ implementation."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asym_format as A  # noqa: E402
import paths  # noqa: E402
import quant as Q  # noqa: E402
from phaseb_quality import mixed_blocks  # noqa: E402

DOMAINS = ("prose", "code", "math", "multi", "wt2test")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    scripts = os.path.join(paths.PROJECT_ROOT, "scripts")
    sys.path.insert(0, scripts)
    import gptq_v2  # type: ignore

    src = os.path.join(paths.ACTS, "L14_down")
    outdir = paths.out_dir(os.path.join(paths.ARTIFACTS, "phaseB", "full_gptq_L14_down"))
    resultdir = paths.out_dir(os.path.join(paths.RESULTS, "phaseB"))
    W = torch.load(os.path.join(src, "W_bf16.pt")).float().cuda()
    stats = torch.load(os.path.join(src, "calib_stats.pt"))
    H = stats["H"].float().cuda()
    Wr = Q.rotate(W)
    Hr = Q.rotate(Q.rotate(H).t()).t().contiguous()
    jobs = (
        ("full GPTQ W3", W, H, False, False, False),
        ("full GPTQ W3 + act-order + MSE range", W, H, True, True, False),
        ("full GPTQ W3 + Hadamard + act-order + MSE range", Wr, Hr, True, True, True),
    )
    candidates = []
    for name, weight, hessian, act_order, mse, had in jobs:
        torch.cuda.synchronize(); t0 = time.time()
        q, scales, offsets = gptq_v2.gptq(weight, hessian.clone(), group=64, bits=3,
                                           act_order=act_order, mse=mse, block=128,
                                           damp=0.01, name=name)
        torch.cuda.synchronize(); elapsed = time.time() - t0
        art = A.AsymW3(q.cpu(), scales.cpu().contiguous(), offsets.cpu().contiguous(), int(had))
        path = os.path.join(outdir, name.lower().replace(" ", "_").replace("+", "plus") + ".w3a")
        meta = A.write(path, art)
        reread = A.read(path)
        assert torch.equal(art.codes, reread.codes)
        candidates.append({"name": name, "basis": "rot" if had else "plain", "art": art,
                           "seconds": elapsed, "artifact": meta})
        print(name, f"{elapsed:.2f}s", meta["sha256"], flush=True)

    shipped, shipped_bpw, had = Q.load_cbin_linear(paths.SHIPPED_CBIN, "layers.14.down")
    assert had
    configs = [(x["name"], x["basis"], x["art"].dequantize("cuda"), x["art"].serialized_bpw())
               for x in candidates]
    best_had = candidates[-1]["art"].dequantize("cuda")
    mixed, mixmeta = mixed_blocks(Wr, best_had, shipped.cuda(), torch.diagonal(Hr), max_bpw=3.75)
    configs.append(("mixed full-GPTQ W3 / shipped-W4 Hadamard blocks", "rot", mixed, mixmeta["bpw"]))
    configs.append(("shipped GPTQ+Hadamard W4", "rot", shipped.cuda(), shipped_bpw))
    acc = {name: {"d2": 0.0, "y2": 0.0, "rel": [], "cos": [], "max_abs": 0.0}
           for name, *_ in configs}
    for domain in DOMAINS:
        X = torch.load(os.path.join(src, f"eval_{domain}.pt")).cuda()
        ref = X @ W.t()
        xq = {"plain": Q.act_int8_engine(X, False), "rot": Q.act_int8_engine(X, True)}
        for name, basis, weight, _bpw in configs:
            y = xq[basis] @ weight.t()
            d = (y - ref).double()
            r = acc[name]
            r["d2"] += d.square().sum().item(); r["y2"] += ref.double().square().sum().item()
            r["rel"].append((d.norm(dim=1) / ref.double().norm(dim=1).clamp_min(1e-6)).cpu())
            r["cos"].append(torch.nn.functional.cosine_similarity(y.double(), ref.double(), dim=1).cpu())
            r["max_abs"] = max(r["max_abs"], d.abs().max().item())
        print("evaluated", domain, flush=True)
    rows = []
    for name, basis, _weight, bpw in configs:
        r = acc[name]; rel = torch.cat(r["rel"]).float(); cos = torch.cat(r["cos"])
        rows.append({"name": name, "basis": basis, "bpw": bpw, "max_abs": r["max_abs"],
                     "cos_mean": cos.mean().item(), "rel_p50": torch.quantile(rel, .5).item(),
                     "rel_p99": torch.quantile(rel, .99).item(), "energy": r["d2"] / r["y2"]})
    ref_energy = rows[-1]["energy"]
    for row in rows:
        row["energy_vs_w4_shipped"] = row["energy"] / ref_energy
    source_files = [os.path.join(scripts, "gptq_v2.py"), os.path.join(scripts, "gptq_olmoe.py")]
    out = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": 0,
                    "calibration_tokens": int(stats["n_tokens"]), "heldout_rows": 40960,
                    "activation_quantizer": "shipped carthage_qlinear CUDA extension",
                    "gptq_source": [{"path": p, "sha256": sha256(p)} for p in source_files],
                    "jobs": [{k: v for k, v in x.items() if k != "art"} for x in candidates],
                    "mixed_format": mixmeta},
           "results": rows}
    jp = os.path.join(resultdir, "phaseB_full_gptq_L14_down.json")
    with open(jp, "w") as f:
        json.dump(out, f, indent=2)
    mp = os.path.join(resultdir, "phaseB_full_gptq_L14_down.md")
    with open(mp, "w") as f:
        f.write("# Full-Hessian W3 GPTQ follow-up — L14 down_proj\n\n")
        f.write("| configuration | bpw | cosine | rel-L2 p50 | rel-L2 p99 | energy | x shipped W4 |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(f"| {r['name']} | {r['bpw']:.4f} | {r['cos_mean']:.5f} | {r['rel_p50']:.4f} | "
                    f"{r['rel_p99']:.4f} | {r['energy']:.3e} | {r['energy_vs_w4_shipped']:.2f} |\n")
    print(open(mp).read())


if __name__ == "__main__":
    main()
