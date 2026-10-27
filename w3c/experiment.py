#!/usr/bin/env python3
"""Phase A: quality vs effective bits for W3+C on one projection, against W4 (RTN and the shipped GPTQ+Hadamard
artifact) and W8, all with the engine's INT8 per-64-chunk activations.

Reference: y = x W^T with BF16 weights and fp32 activations (the captured BF16-model inputs).
Every configuration is evaluated on the SAME held-out activation rows (document-disjoint from calibration).

A correction that uses the same INT8 activations as the base satisfies
    x^ Wq^T + x^[:, idx] R^T = x^ (Wq + scatter_idx(R))^T,
so each configuration is one effective matrix W_eff (exact, no approximation).

    python3 w3c/experiment.py --layer 14 --proj down
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
import quant as Q  # noqa: E402

FRACTIONS = (0.0, 0.005, 0.01, 0.02, 0.04)
EVAL_DOMAINS = ("prose", "code", "math", "multi", "wt2test")
GATES = {"cos_mean": 0.995, "rel_p99": 0.05, "bpw": 3.75}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--proj", default="down")
    a = ap.parse_args()
    tag = f"L{a.layer}_{a.proj}"
    src = os.path.join(paths.ACTS, tag)
    man = json.load(open(os.path.join(src, "manifest.json")))
    dev = "cuda"

    W = torch.load(os.path.join(src, "W_bf16.pt")).float().to(dev)  # [N, K]
    N, K = W.shape
    st = torch.load(os.path.join(src, "calib_stats.pt"))
    H = st["H"].to(dev)  # E[x x^T], fp64
    ex2 = st["ex2"].float().to(dev)
    Wr = Q.rotate(W)  # W R: the Hadamard basis used by the shipped artifact
    Hr = Q.rotate(Q.rotate(H.float()).t()).t().double()  # R H R
    ex2r = torch.diagonal(Hr).float()

    configs = []  # (name, family, basis, W_eff, bpw, extra)

    def add(name, family, basis, W_eff, bpw, **extra):
        configs.append((name, family, basis, W_eff, bpw, extra))

    # references
    for qn in ("w8_sym", "w4_asym"):
        Wq, b = Q.QUANTIZERS[qn](W)
        add(f"{qn} RTN", "reference", "plain", Wq, b)
    Ws, b_ship, had = Q.load_cbin_linear(paths.SHIPPED_CBIN, f"layers.{a.layer}.{a.proj}")
    assert had, "shipped artifact is expected to be Hadamard-rotated"
    Ws = Ws.to(dev)
    ship_werr = ((Ws - Wr).norm() / Wr.norm()).item()
    add("w4 shipped (GPTQ+Had)", "reference", "rot", Ws, b_ship)

    # W3 sym + selected channels: residual formats x budgets (spec heuristic score)
    W3, b3 = Q.w3_sym(W)
    for fmt in ("int8", "int4", "bf16"):
        for fr in FRACTIONS:
            if fr == 0 and fmt != "int8":
                continue
            c = Q.build_correction(W, W3, ex2, fr, fmt, "act")
            We = W3.clone()
            if c is not None:
                We[:, c.idx] += c.R
            add(f"w3_sym +{fr:.1%} {fmt}" if fr else "w3_sym", "w3_sym", "plain", We,
                Q.effective_bpw(b3, c, N, K), fraction=fr, fmt=fmt, score="act")
    # selection-rule controls at the same budgets (int8 residuals)
    for score in ("weight", "random"):
        for fr in FRACTIONS[1:]:
            c = Q.build_correction(W, W3, ex2, fr, "int8", score)
            if c is None:  # round(fr * K) == 0: no column to correct at this width
                raise SystemExit(f"fraction {fr} selects no column of K {W.shape[1]}")
            We = W3.clone()
            We[:, c.idx] += c.R
            add(f"w3_sym +{fr:.1%} int8 [{score} score]", f"control_{score}", "plain", We,
                Q.effective_bpw(b3, c, N, K), fraction=fr, fmt="int8", score=score)
    # ablation: asymmetric W3 (separate quantizer, same correction method)
    W3a, b3a = Q.w3_asym(W)
    for fr in FRACTIONS:
        c = Q.build_correction(W, W3a, ex2, fr, "int8", "act")
        We = W3a.clone()
        if c is not None:
            We[:, c.idx] += c.R
        add(f"w3_asym +{fr:.1%} int8" if fr else "w3_asym", "w3_asym", "plain", We,
            Q.effective_bpw(b3a, c, N, K), fraction=fr, fmt="int8", score="act")
    # ablation: W3 sym in the Hadamard basis (the engine already fuses this rotation into its activation quantizer)
    W3r, _ = Q.w3_sym(Wr)
    for fr in FRACTIONS:
        c = Q.build_correction(Wr, W3r, ex2r, fr, "int8", "act")
        We = W3r.clone()
        if c is not None:
            We[:, c.idx] += c.R
        add(f"w3_sym+Had +{fr:.1%} int8" if fr else "w3_sym+Had", "w3_sym_had", "rot", We,
            Q.effective_bpw(b3, c, N, K), fraction=fr, fmt="int8", score="act")

    # calibration-objective error (weights only, covariance included): tr(E H E^T) / tr(W H W^T)
    def h_rel(We, basis):
        Wref, HH = (W, H) if basis == "plain" else (Wr, Hr)
        E = (We - Wref).double()
        return ((E @ HH * E).sum() / ((Wref.double() @ HH) * Wref.double()).sum()).item()

    # held-out evaluation: per-row metrics per domain, then pooled
    per_cfg = {c[0]: {"rows_rel": [], "rows_cos": [], "d2": 0.0, "y2": 0.0, "domains": {}} for c in configs}
    for d in EVAL_DOMAINS:
        X = torch.load(os.path.join(src, f"eval_{d}.pt")).to(dev)
        y_ref = X @ W.t()
        xq = {"plain": Q.act_int8(X), "rot": Q.act_int8(Q.rotate(X))}
        for name, _fam, basis, We, _b, _e in configs:
            y = xq[basis] @ We.t()
            m = Q.output_metrics(y_ref, y)
            dd = (y - y_ref).double()
            rel = dd.norm(dim=1) / y_ref.double().norm(dim=1).clamp(min=1e-6)
            cos = torch.nn.functional.cosine_similarity(y.double(), y_ref.double(), dim=1)
            r = per_cfg[name]
            r["domains"][d] = m
            r["rows_rel"].append(rel.cpu())
            r["rows_cos"].append(cos.cpu())
            r["d2"] += dd.square().sum().item()
            r["y2"] += y_ref.double().square().sum().item()
        del X, y_ref, xq
        torch.cuda.empty_cache()

    results = []
    for name, fam, basis, We, b, extra in configs:
        r = per_cfg[name]
        rel, cos = torch.cat(r["rows_rel"]).float(), torch.cat(r["rows_cos"])
        pooled = {"cos_mean": cos.mean().item(), "cos_p01": torch.quantile(cos.float(), 0.01).item(),
                  "rel_p50": torch.quantile(rel, 0.5).item(), "rel_p99": torch.quantile(rel, 0.99).item(),
                  "energy": r["d2"] / r["y2"]}
        results.append({"name": name, "family": fam, "basis": basis, "bpw": b, "h_rel_calib": h_rel(We, basis),
                        "pooled": pooled, "domains": r["domains"], **extra})

    # comparison against both W4 references, and the gates
    ref = {x["name"]: x for x in results}
    w4r, w4s = ref["w4_asym RTN"]["pooled"], ref["w4 shipped (GPTQ+Had)"]["pooled"]
    for x in results:
        p = x["pooled"]
        x["energy_vs_w4rtn"] = p["energy"] / w4r["energy"]
        x["energy_vs_w4ship"] = p["energy"] / w4s["energy"]
        x["gates"] = {"cos": p["cos_mean"] >= GATES["cos_mean"], "p99": p["rel_p99"] <= GATES["rel_p99"],
                      "bits": x["bpw"] <= GATES["bpw"] + 1e-9}

    out = paths.out_dir(paths.RESULTS)
    meta = {"tag": tag, "manifest": man, "eval_rows": int(sum(len(t) for t in per_cfg[configs[0][0]]["rows_rel"])),
            "shipped_weight_rel_err_vs_bf16": ship_werr, "gates": GATES,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": torch.cuda.get_device_name(0)}
    with open(os.path.join(out, f"phaseA_{tag}.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1)
    write_markdown(os.path.join(out, f"phaseA_{tag}.md"), meta, results)
    print(open(os.path.join(out, f"phaseA_{tag}.md")).read())


def write_markdown(path, meta, results):
    L = [f"# Phase A — {meta['tag']} (generated {meta['date']}, {meta['gpu']})", "",
         f"Held-out rows: {meta['eval_rows']} (document-disjoint from {meta['manifest']['calib_tokens']} "
         f"calibration tokens). Reference: BF16 weights, fp32 activations. All configs use the engine's INT8 "
         f"per-64 activations. Shipped-artifact weight error vs rotated BF16: "
         f"{meta['shipped_weight_rel_err_vs_bf16']:.4f} (reader sanity check).", "",
         f"Gates: cos ≥ {GATES['cos_mean']}, p99 rel-L2 ≤ {GATES['rel_p99']}, bpw ≤ {GATES['bpw']}.", "",
         "| config | bpw | cos mean | rel p50 | rel p99 | energy | ×W4-RTN | ×W4-shipped | calib H-rel | gates |",
         "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"]
    for x in results:
        p, g = x["pooled"], x["gates"]
        gs = "".join("✓" if g[k] else "✗" for k in ("cos", "p99", "bits"))
        L.append(f"| {x['name']} | {x['bpw']:.3f} | {p['cos_mean']:.5f} | {p['rel_p50']:.4f} | {p['rel_p99']:.4f} | "
                 f"{p['energy']:.2e} | {x['energy_vs_w4rtn']:.2f} | {x['energy_vs_w4ship']:.2f} | "
                 f"{x['h_rel_calib']:.2e} | {gs} |")
    L += ["", "Per-domain rel p99 (selected configs):", "",
          "| config | " + " | ".join(EVAL_DOMAINS) + " |", "| :--- |" + " ---: |" * len(EVAL_DOMAINS)]
    for x in results:
        if x["family"] in ("reference", "w3_sym", "w3_sym_had") and x.get("fmt", "int8") == "int8":
            L.append(f"| {x['name']} | " + " | ".join(f"{x['domains'][d]['rel_p99']:.4f}" for d in EVAL_DOMAINS) + " |")
    L += ["", "gates column = cos / p99 / bits. energy = Σ‖ŷ−y‖² / Σ‖y‖² pooled over all held-out rows. "
          "calib H-rel = tr(E H Eᵀ)/tr(W H Wᵀ) on calibration statistics (weights only)."]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
