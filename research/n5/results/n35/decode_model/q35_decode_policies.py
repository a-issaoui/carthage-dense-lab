#!/usr/bin/env python3
"""N35: what the eviction policies of G493 are worth in tokens per second [calc]. The rates, the KAT geometry and the
per-token formulas are q35_decode_model.py's, imported, not restated; the hit rates are measured ones.

    python3 -B q35_decode_policies.py POLICIES.json SUMMARY10.json OUT.json

POLICIES.json: ../route/q35_route_policies.py's output (decode-only rows, the scored half of the tasks, fold A).
SUMMARY10.json: ../route/q35_route_stats.py's output on the 10-task sample (its decode-only section: all 10 tasks).
Central configuration: 1,069 blocks, W4 head, 8 experts, context 4,096 (q35_decode_model.py's central row).
Forms (q35_decode_model.py): cpu_adaptive = t_cpu_split with the policy's own uploads (the engine as it is);
copy = t_copy (every miss copied over PCIe before its layer); cpu_state = t_cpu_split with every miss computed on
the CPU and also uploaded, the upload's host read charged to the CPU experts (what keeps a demand policy's cache
state without waiting for PCIe). A batched verify pass of K rows: the decode model's pass formula with the pass's
measured distinct missing blocks and missed picks instead of its assumed ones.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("q35_decode_model", HERE / "q35_decode_model.py")
qdm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qdm)

MIB = 2**20
N, HEAD = "1069", "w4_head"
PAST_ONLY_DEMAND = ("lru", "freq", "trans", "tokmem", "below")
COPIED_SHARE = 0.462  # [measured, FIXES G460] as q35_decode_model.py's speculative_copy_runs


def main() -> int:
    pol = json.loads(Path(sys.argv[1]).read_text())
    summ = json.loads(Path(sys.argv[2]).read_text())
    K_, L, H, raw = qdm.KAT["k"], qdm.KAT["L"], qdm.KAT["H"], qdm.KAT["raw"]
    assert raw == pol["engine_constants"]["expert_bytes"], "the decode model's expert bytes are not the engine's"
    _, r_res = qdm.calibrate()
    res_b = qdm.KAT["resident_mib"][HEAD] * MIB + 2 * qdm.KAT["state_mib"] * MIB + qdm.KAT["ctx"] * qdm.KAT["kv_bytes_per_pos"]
    res_ms = res_b / (r_res * 1e9) * 1e3
    routed, c_ne1 = L * K_ * raw, qdm.C_NE1_MS(K_, H)
    rows = pol["fold_A"]["sizes"][N]

    def put(d: dict, **extra) -> dict:  # noqa: ANN003
        t = qdm.tok_s(d["ms"])
        return {**extra, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()}, "tok_s": round(t, 1),
                "served_tok_s": [round(t * s, 1) for s in qdm.SERVED], "vs_llama_served": [round(t * s / qdm.LLAMA_KAT, 2) for s in qdm.SERVED]}

    def adaptive(r: dict) -> dict:
        return put(qdm.t_cpu_split(res_ms, routed, r["hit_rate"], r["ne1_layers"], c_ne1, qdm.R_CPU, r["copies_per_token"] * raw),
                   hit=round(r["hit_rate"], 4), uploads_per_token=round(r["copies_per_token"], 2), margin=r["margin"], half_life=r["half_life"])

    def demand(r: dict) -> dict:
        h = r["hit_rate"]
        return {"hit": round(h, 4), "copy": put(qdm.t_copy(res_ms, routed, h, L)),
                "cpu_state": put(qdm.t_cpu_split(res_ms, routed, h, L, c_ne1, qdm.R_CPU, (1 - h) * routed, contention=True))}

    out: dict = {
        "what": "KAT decode tok/s [calc] under the eviction policies of G493, 1,069 blocks, W4 head, 8 experts, context 4,096",
        "label": "calc from q35_decode_model.py's rates and formulas; hit rates measured on " + pol["label"].split(";")[0].replace("measured on ", ""),
        "resident_ms": round(res_ms, 2), "routed_mb": round(routed / 1e6, 1), "scored_tasks": pol["fold_A"]["scored_tasks"],
    }
    d10 = summ["6_decode_only"]["sizes"][N]
    out["adaptive_engine_all_10_tasks"] = adaptive({"hit_rate": d10["adaptive"]["session"]["hit_rate"], "ne1_layers": d10["adaptive"]["session"]["ne1_layers"],
                                                    "copies_per_token": d10["adaptive"]["session"]["copies_per_token"],
                                                    "margin": summ["engine_constants"]["margin"], "half_life": summ["engine_constants"]["half_life"]})
    base = out["adaptive_engine_scored_tasks"] = adaptive(rows["adaptive"])
    out["adaptive_fitted_margin_half_life"] = adaptive(rows["adaptive_fit"])
    best = max(PAST_ONLY_DEMAND, key=lambda k: rows[k]["hit_rate"])
    out["best_past_only_demand_policy"] = {"policy": best, **{k: rows[best][k] for k in ("tau", "alpha") if k in rows[best]},
                                           "share_of_belady_gap": round(rows[best]["share_of_belady_gap"], 3), **demand(rows[best])}
    out["demand_reference"] = {k: demand(rows[k]) for k in ("lru", "belady", *PAST_ONLY_DEMAND, "belady_h4", "belady_h16", "belady_h64") if k != best}
    # verify batches
    c_row_ms = qdm.C_ROW_US_30B * 1e-3 * qdm.KAT["I"] / 768
    rho_ms = qdm.KAT["macs_row"] / qdm.GPU_MACS * 1e3
    t1 = base["ms"]
    ver: dict = {}
    for k in (4, 8, 16):
        o: dict = {"next_use_known_to_the_batch_end_bound": {"share_of_belady_gap": round(rows[f"verify_oracle_{k}"]["share_of_belady_gap"], 3),
                                                             **demand(rows[f"verify_oracle_{k}"])}}
        for tag in ("verify_layer", "verify_layer_sweep"):
            r = rows[f"{tag}_{k}"]
            fb = r["full_batches"]
            if not fb["count"]:
                continue
            picks = fb["picks"]
            # CPU misses, each missed block read once on the CPU and uploaded (host read charged), further rows c_row each
            cpu = fb["copies"] * raw / (qdm.R_CPU * 1e9) * 1e3 * 2 + (fb["picks_not_resident"] - fb["copies"]) * c_row_ms
            serial = res_ms + (k - 1) * rho_ms + cpu + L * c_ne1
            stream = fb["copies"] * raw / (qdm.R_PCIE * 1e9) * 1e3
            t_cpu = max(serial, stream)
            # every missing block copied before its layer, all the pass's distinct blocks read on the GPU
            t_cp = res_ms + (k - 1) * rho_ms + stream + fb["distinct_blocks"] * raw / (qdm.R_VRAM * 1e9) * 1e3 + L * 6 * qdm.moe.rate("launch_us") * 1e-3
            e = {"hit": round(r["hit_rate"], 4), "share_of_belady_gap": round(r["share_of_belady_gap"], 3), "full_batches": fb["count"],
                 "copies_per_pass": round(fb["copies"], 1), "picks_not_resident_per_pass": round(fb["picks_not_resident"], 1),
                 "distinct_blocks_per_pass": round(fb["distinct_blocks"], 1), "picks_per_pass": picks}
            for form, t in (("cpu_state", t_cpu), ("copy", t_cp)):
                f = {"pass_ms": round(t, 1)}
                for acc in (1.0, 0.5):
                    g = acc * k * t1 / t
                    f[f"accept_{acc:g}"] = {"tok_s_on_batched_stretches": round(acc * k * 1e3 / t, 1), "gain_on_batched_stretches": round(g, 2),
                                            "decode_tok_s_at_46pct_copied": round(1e3 / t1 / ((1 - COPIED_SHARE) + COPIED_SHARE / g), 1)}
                e[form] = f
            o[tag] = e
        ver[str(k)] = o
    out["verify_batches"] = {"by_rows": ver, "c_row_ms": round(c_row_ms, 5), "rho_ms": round(rho_ms, 3), "baseline_ms": t1,
                             "label": "calc. Batches are the true tokens (acceptance scales the tokens a pass yields, not its cost); drafts "
                                      "free; a multi-row class that keeps cache hits is not built (FIXES G356 c); llama.cpp's measured batch "
                                      "curve fell short of the union model (FIXES G460)"}
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("demand_reference", "verify_batches")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
