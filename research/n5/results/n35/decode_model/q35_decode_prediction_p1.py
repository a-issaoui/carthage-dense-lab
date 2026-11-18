#!/usr/bin/env python3
"""N35 KAT stage 4, package P1 (FIXES G523, G524): the decode-time and VRAM prediction of the qwen3_5_moe family from
tools/carthage_cost/moe.py and the real headers, before any engine code. CPU only: headers are read, never the blobs.

    python3 -B research/n5/results/n35/decode_model/q35_decode_prediction_p1.py [KAT.cbin [30B.cbin]]
        -> q35_decode_prediction_p1.json beside this file

One model for the time outside the CPU experts (every term explicit):

    t_out = fixed_ms + launches x launch_us + syncs x sync_us + resident / res_gbs + routers / vram_gbs + copies / pcie_gbs
    t     = t_out + max(missed expert bytes / dram_gbs, resident expert bytes / vram_gbs)

and three parameter sets, each fitted on the same measured token of the 30B (all-CPU, 61.7 ms, results/n32/qg):
  counts   tools/carthage_cost/moe.py:59 before P1: fixed 3.6 ms, 6 us, 20 us, no byte term (the plan's L)
  bytes    q35_decode_model.py:114: everything in one fitted byte rate, NE1's launches added (the plan's C)
  p1       the byte term at the decode floor (FIXES D12), the launch and sync estimates scaled by one factor so the
           30B token is reproduced, fixed = what is left (the stated prediction)
Every figure in the output is labelled measured / calc / estimate.

After P12 (FIXES G604, G613): decode.<context>.recalibrated holds the same constructions with the K / V bytes the
decode attention reads charged at moe.RATES attn_decode_gbs (measured by the drill-down,
research/n5/results/n35/drill/results/q35_drill.json) and P12's measured tok/s beside them; the figures above it are
kept as P12 was held to them.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO))
from tools.carthage_cost import moe  # noqa: E402

MODELS = Path("/models/carthage-archive")
KAT_CBIN = MODELS / "cbin-kat-dev" / "kat-dev.cbin"
B30_CBIN = MODELS / "models" / "cbin" / "qwen3-coder-30b-a3b-w4g128.cbin"
P12 = REPO / "research/n5/results/n35/p12/results/q35_p12.json"  # the measured decode rows (median tok/s)
MAX_LEN, ROWS, CAP_MIB, MARGIN_MIB = 24576, moe.MOE_ROWS, 3600.0, 64.0  # the plan's section 4.2; rows: the family's cap
CONTEXTS = (4096, 24576)
# [measured replay, routes10.npz: 10 tasks, 12,525 output tokens, margin 3, half-life 128, at 1,114 blocks]; the
# 3-task figure is 0.4459 (FIXES G524). Not replayed at this fit's count: +2 blocks is about +0.0004 [estimate]
HIT, HIT_BLOCKS = 0.4326, 1114
B30_TOKEN_MS = 61.7      # [measured] the 30B's all-CPU decoded token, results/n32/qg/queue.log
SERVED = (0.89, 0.94)    # [measured, 30B] served / bare decode (results/n32/qw, FIXES G360)
LLAMA_KAT = 18.92        # tok/s [measured, queue n34a, FIXES G443]
PLAN_LAUNCHES = 734      # [estimate, superseded: G541] the plan's first count of every launch of a KAT token (4.1, H)
B30_MOE_LAUNCHES = 288   # [calc] the 30B's MoE launches on its fit token (48 x 5 + 8 x 6): what R_res already holds
ROWS_LOADED = moe.MAX_ROWS  # the scratch rows the drivers build (native/carthage_native.cpp: Engine(.., 512, ..)), G548
# [measured, research/n5/results/n35/p11/README.md, GTX 1650, max_len 24,576, one slot] device memory above idle
P11_MEASURED = {"cache0_mib": 1888, "cache_fit_mib": 3578, "resident_blocks": 1348, "fixed_layout_blocks": 1060,
                "eager_modules_mib": 10}
B30_RESIDENT_AS_READ = 788.8e6  # q35_decode_model.py:49 reads the bench's weights_mb as MB; it is MiB (finding 1)


def out_ms(d: dict, p: dict, launches: int | None = None, kv_gbs: float = 0.0) -> dict:
    """The model's terms for a decode record d under a parameter set p, milliseconds. kv_gbs: the K / V the decode
    attention reads (d's kv bytes) at that rate, out of the resident term (0: inside it, as written before P12)."""
    n = d["launches"] if launches is None else launches
    kv = d.get("kv", 0) if kv_gbs else 0
    t = {"fixed": p["fixed_ms"], "launches": n * p["launch_us"] * 1e-3, "syncs": d["syncs"] * p["sync_us"] * 1e-3,
         "resident": (d.get("resident", 0) - kv) / (p["res_gbs"] * 1e9) * 1e3 if p["res_gbs"] else 0.0,
         "routers": (d["vram"] - d["overlap"]) / (p["router_gbs"] * 1e9) * 1e3 if p["router_gbs"] else 0.0,
         "copies": (d["d2h"] + d["h2d"]) / (p["pcie_gbs"] * 1e9) * 1e3 if p["pcie_gbs"] else 0.0}
    if kv_gbs:
        t["attention_kv"] = kv / (kv_gbs * 1e9) * 1e3
    t["outside_cpu_experts"] = sum(t.values())
    return {k: round(v, 3) for k, v in t.items()}


def build(kat_path: Path = KAT_CBIN, b30_path: Path = B30_CBIN) -> dict:
    h, h30 = moe.header(str(kat_path)), moe.header(str(b30_path))
    s, s30 = moe.shape(h), moe.shape(h30, symmetric=False)  # the 30B's fit token ran with its offsets stored
    r_cpu, r_vram, r_pcie = moe.rate("dram_gbs"), moe.rate("vram_gbs"), moe.rate("pcie_gbs")
    l_us, s_us, fixed = moe.rate("launch_us"), moe.rate("sync_us"), moe.rate("fixed_ms")

    # ---- VRAM -------------------------------------------------------------------------------------------------
    def table(rows: int = ROWS, **kw) -> dict:  # noqa: ANN003
        n = moe.ne1_fit(h, MAX_LEN, CAP_MIB, MARGIN_MIB, rows=rows, **kw)
        a = moe.allocations(h, MAX_LEN, rows=rows, ne1_blocks=n, **kw)
        return {"ne1_blocks": n, "raw_mib": {g: round(sum(v) / moe.MIB, 2) for g, v in a.items()},
                "chunk_rule_mib": {g: round(v, 1) for g, v in moe.vram_mib(a).items()}}
    vram = table()
    whole = table(rope_whole=True)
    blocks = vram["ne1_blocks"]
    # G548: what the drivers load (512 scratch rows), beside P11's measurement of it
    loaded = table(ROWS_LOADED)
    loaded0 = round(moe.vram_mib(moe.allocations(h, MAX_LEN, rows=ROWS_LOADED, ne1_blocks=0))["total"], 1)
    m = P11_MEASURED
    pred0, pred_fit = loaded0 + m["eager_modules_mib"], loaded["chunk_rule_mib"]["total"] + m["eager_modules_mib"]
    elastic = moe.elastic_blocks(h, MAX_LEN, loaded["ne1_blocks"], 1024)
    as_loaded = {
        "label": f"calc: the same list at {ROWS_LOADED} scratch rows (moe.MAX_ROWS, what the drivers build), + "
                 f"{m['eager_modules_mib']} MiB of eagerly loaded modules (measured, G539); measured: P11, device memory above idle",
        "cache0_mib": {"calc_allocations": loaded0, "calc_with_eager_modules": round(pred0, 1), "measured": m["cache0_mib"],
                       "miss_pct": round((m["cache0_mib"] / pred0 - 1) * 100, 1)},
        "cache_fit_mib": {"calc_allocations": loaded["chunk_rule_mib"]["total"], "calc_with_eager_modules": round(pred_fit, 1),
                          "measured": m["cache_fit_mib"], "miss_pct": round((m["cache_fit_mib"] / pred_fit - 1) * 100, 1)},
        "blocks": {"calc_fixed_layout": loaded["ne1_blocks"], "measured_fixed_layout": m["fixed_layout_blocks"],
                   "calc_with_the_elastic_kv_slab_at_1024_rows": elastic, "measured_resident": m["resident_blocks"],
                   "note": "the measured fit ran under CARTHAGE_TEST_EXPERT_FIT_MIB=1690 (room given to the engine's own "
                           "expert_fit), not this table's cap"},
        "table": loaded,
    }
    # G541: the launch and sync counts of one decoded token and of a 20-row prefill pass, both forms
    none, every, pre20 = moe.decode_token(s, 0.0, 0), moe.decode_token(s, HIT, s["layers"]), moe.prefill_pass(s, 20)
    counts_now = {
        "label": "calc: moe.decode_token / moe.prefill_pass (24 per layer + 6 without a resident block; measured on the "
                 "tiny model, research/n5/results/n35/p11: 78 / 96 / 110)",
        "decode_token_no_resident_block": {"launches": none["launches"], "syncs": none["syncs"],
                                           "cpu_expert_ms": round(none["dram"] / (r_cpu * 1e9) * 1e3, 2)},
        "decode_token_every_layer_resident": {"launches": every["launches"], "syncs": every["syncs"]},
        "per_layer_holding_a_resident_block": {"launches": (every["launches"] - none["launches"]) // s["layers"],
                                               "syncs": (every["syncs"] - none["syncs"]) // s["layers"]},
        "prefill_pass_20_rows": {"launches": pre20["launches"], "syncs": pre20["syncs"]},
        "per_mixer": {"attention": moe.attention_launches(), "deltanet": moe.deltanet_launches(),
                      "shared_expert_all_layers": moe.shared_launches(s), "mixer_and_tail_total": none["mixer_launches"]},
        "superseded": {"plan_every_launch": PLAN_LAUNCHES, "plan_unfused_norm_launches": 81, "record_before_g541": 814,
                       "label": "estimate (the plan's first per-layer figures; the record's 23 per layer + 4 form with 7 for "
                                "DeltaNet), kept for the plan's history"},
    }

    # ---- the 30B token the parameter sets are fitted on ---------------------------------------------------------
    d30 = moe.decode_token(s30)
    t30 = B30_TOKEN_MS - d30["dram"] / (r_cpu * 1e9) * 1e3
    w30 = sum(t["nbytes"] for n, t in h30["tensors"].items() if not n.endswith((".experts", ".router"))
              and not n.startswith(("embed.", "rope_")))
    arena30 = moe.allocations(h30, 8192)["arena"][0]
    d30r = dict(d30, resident=w30)
    counts = {"fixed_ms": fixed, "launch_us": l_us, "sync_us": s_us, "res_gbs": 0, "router_gbs": 0, "pcie_gbs": 0}
    res_fit = B30_RESIDENT_AS_READ / (t30 * 1e-3) / 1e9
    base = {"fixed_ms": 0.0, "launch_us": 0.0, "sync_us": 0.0, "res_gbs": r_vram, "router_gbs": r_vram, "pcie_gbs": r_pcie}
    left = t30 - out_ms(d30r, base)["outside_cpu_experts"]  # what the 30B token leaves for launches, syncs, fixed
    est = (d30["launches"] * l_us + d30["syncs"] * s_us) * 1e-3
    f = min(1.0, left / est)
    p1 = dict(base, launch_us=l_us * f, sync_us=s_us * f, fixed_ms=max(0.0, left - est))

    # ---- KAT ----------------------------------------------------------------------------------------------------
    n1 = s["layers"]
    c_ne1 = (6 * l_us + s_us) * 1e-3 + s["k"] * s["H"] * 4 / (r_pcie * 1e9) * 1e3  # q35_decode_model.py C_NE1_MS
    rows = {}
    kv_gbs, p12 = moe.rate("attn_decode_gbs"), json.loads(P12.read_text())["timed"]
    for ctx in CONTEXTS:
        d = moe.decode_token(s, HIT, n1, pos=ctx)
        cpu = max(d["dram"] / (r_cpu * 1e9), d["overlap"] / (r_vram * 1e9)) * 1e3
        moe_l = d["launches"] - d["mixer_launches"]  # the basis the 30B's sets were fitted on: MoE launches only
        whole_b = d["resident"] + d["vram"] - d["overlap"] + 2 * MAX_LEN * h["config"]["rotary_dim"] * 4  # the plan's bytes
        c_ms = whole_b / (res_fit * 1e9) * 1e3 + n1 * c_ne1
        con = {
            "p1": out_ms(d, p1, moe_l),
            "p1_every_launch": out_ms(d, p1),
            "counts_L": out_ms(d, counts, moe_l),
            "bytes_C": {"resident": round(whole_b / (res_fit * 1e9) * 1e3, 3), "ne1": round(n1 * c_ne1, 3),
                        "outside_cpu_experts": round(c_ms, 3)},
            "bytes_plus_launches_H": {"outside_cpu_experts": round(c_ms + (d["launches"] - B30_MOE_LAUNCHES) * l_us * 1e-3, 3)},
        }
        old_h = {"outside_cpu_experts": round(c_ms + (PLAN_LAUNCHES - B30_MOE_LAUNCHES) * l_us * 1e-3, 3)}
        for v in (*con.values(), old_h):
            v["token_ms"] = round(v["outside_cpu_experts"] + cpu, 2)
            v["bare_tok_s"] = round(1e3 / v["token_ms"], 1)
        lo, hi = (min(v["bare_tok_s"] for v in con.values()), max(v["bare_tok_s"] for v in con.values()))
        c = con["p1"]["bare_tok_s"]
        # G604 / G613: the same constructions with the decode attention's K / V at its measured rate
        kv_c = d["kv"] / (kv_gbs * 1e9) * 1e3 - d["kv"] / (res_fit * 1e9) * 1e3  # bytes_C: its byte rate to the kernel's
        rec = {"p1": out_ms(d, p1, moe_l, kv_gbs), "p1_every_launch": out_ms(d, p1, None, kv_gbs),
               "counts_L": out_ms(d, counts, moe_l, kv_gbs),
               "bytes_C": {"outside_cpu_experts": round(c_ms + kv_c, 3)},
               "bytes_plus_launches_H": {"outside_cpu_experts": round(
                   con["bytes_plus_launches_H"]["outside_cpu_experts"] + kv_c, 3)}}
        for v in rec.values():
            v["token_ms"] = round(v["outside_cpu_experts"] + cpu, 2)
            v["bare_tok_s"] = round(1e3 / v["token_ms"], 1)
        meas = round(p12[str(ctx)]["tok_s"]["measured"], 2)
        central = rec["p1"]["bare_tok_s"]
        recal = {
            "label": f"calc: the constructions with the K / V bytes ({d['kv'] / 1e6:.1f} MB) at attn_decode_gbs "
                     f"{kv_gbs} (measured, research/n5/results/n35/drill/results/q35_drill.json) in place of the "
                     "resident byte rate (counts_L: added, it had no byte term); measured: P12 "
                     "(research/n5/results/n35/p12/results/q35_p12.json), the median of the rows",
            "constructions": rec, "kv_ms": round(d["kv"] / (kv_gbs * 1e9) * 1e3, 3),
            "bare_tok_s": central, "token_ms": rec["p1"]["token_ms"],
            "range_bare_tok_s": [min(v["bare_tok_s"] for v in rec.values()), max(v["bare_tok_s"] for v in rec.values())],
            "measured_tok_s": meas, "miss_pct": round((central / meas - 1) * 100, 1), "miss": abs(central / meas - 1) > 0.15,
            "before": {"bare_tok_s": con["p1"]["bare_tok_s"],
                       "miss_pct": round((con["p1"]["bare_tok_s"] / meas - 1) * 100, 1),
                       "bytes_C_tok_s": con["bytes_C"]["bare_tok_s"]},
        }
        rows[str(ctx)] = {
            "record": d, "cpu_expert_ms": round(cpu, 2), "constructions": con, "recalibrated": recal,
            "superseded": {"bytes_plus_launches_H_at_the_plan_734": old_h, "label": "outside the range (G541)"},
            "prediction": {"bare_tok_s": c, "token_ms": con["p1"]["token_ms"], "range_bare_tok_s": [lo, hi],
                           "range_token_ms": [round(1e3 / hi, 2), round(1e3 / lo, 2)],
                           "served_tok_s": [round(c * SERVED[0], 1), round(c * SERVED[1], 1)],
                           "over_llama": [round(c * SERVED[0] / LLAMA_KAT, 2), round(c * SERVED[1] / LLAMA_KAT, 2)],
                           "range_over_central_pct": [round((lo / c - 1) * 100, 1), round((hi / c - 1) * 100, 1)]},
        }
    c4 = rows[str(CONTEXTS[0])]["constructions"]
    kv_extra = (CONTEXTS[1] - CONTEXTS[0]) * s["attn_layers"] * 2 * s["kv_heads"] * s["head_dim"] * 2

    out = {
        "what": "KAT-Coder-V2.5-Dev (qwen3_5_moe) decode and VRAM prediction, stage 4 package P1; no engine code exists yet",
        "inputs": {
            "kat_header": ["<models>/cbin-kat-dev/kat-dev.cbin", "measured (header only; blob_sha256 " + h["blob_sha256"][:16] + ")"],
            "b30_header": ["<models>/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin", "measured (header only)"],
            "max_len": [MAX_LEN, "the plan's context"], "rows": [ROWS, "calc: the family's prefill cap, MOE_ROWS (a correctness bound, plan section 1)"],
            "cap_mib": [CAP_MIB, "the cap every n30 to n35 result records"], "margin_mib": [MARGIN_MIB, "ne1_fit's default"],
            "hit": [HIT, f"measured replay (routes10.npz, 10 tasks, 12,525 output tokens) at {HIT_BLOCKS} blocks; this fit's "
                         f"{blocks} blocks would add about 0.0004 (estimate, the slope between 1,028 and 1,114)"],
            "rates": {k: list(v) for k, v in moe.RATES.items()},
            "mixer_launches": [moe.MIXER_LAUNCHES, "estimate (plan P7, P8a + P8b); 2 unfused norms per layer, + embedding, "
                                                   "final norm, head, argmax"],
            "served_over_bare": [list(SERVED), "measured on the 30B"], "llama_kat_tok_s": [LLAMA_KAT, "measured (FIXES G443)"],
        },
        "vram_24576": {
            "label": "calc: moe.allocations() from the header, the 2 MiB chunk rule (vram_model_bpts.cost), the context "
                     "53.9 MiB measured (fallback constant); the dn_scratch buffer list is an estimate until P8",
            "rope_cut_to_max_len": vram, "rope_whole_as_the_loader_today": whole,
            "as_the_drivers_load": as_loaded,
            "plan_block_count": [1114, "calc (plan 4.2): the 30B's allocation list, which holds 2.02 MiB of DT1 scratch the "
                                       "loader allocates only at head_dim 128 or with the INT8 cache; without it the fit is "
                                       f"{blocks} (rope cut) / {whole['ne1_blocks']} (whole table)"],
        },
        "model": {
            "form": "t_out = fixed_ms + launches x launch_us + syncs x sync_us + resident / res_gbs + routers / vram_gbs + "
                    "(d2h + h2d) / pcie_gbs; t = t_out + max(missed / dram_gbs, hit / vram_gbs)",
            "fit_token_30b": {
                "token_ms": [B30_TOKEN_MS, "measured (results/n32/qg, all-CPU)"],
                "cpu_expert_ms": [round(d30["dram"] / (r_cpu * 1e9) * 1e3, 3), "calc: 962.6 MB at the measured 17.37 GB/s"],
                "outside_ms": [round(t30, 3), "calc from measured"],
                "weights_read_bytes": [w30, "calc (header): the arena less routers, RoPE tables"],
                "arena_bytes": [arena30, "calc (header) = the bench's weights_mb 788.8, which is MiB"],
                "launches_syncs": [[d30["launches"], d30["syncs"]], "calc: MoE launches only (moe.py's basis)"],
            },
            "parameter_sets": {
                "p1": {**{k: round(v, 3) for k, v in p1.items()},
                       "label": "calc from measured: bytes at the D12 floor rate; the launch and sync estimates scaled by "
                                f"{f:.3f} to reproduce the 30B token ({left:.3f} ms left for them against {est:.2f} ms "
                                "estimated); nothing is left for a fixed term"},
                "counts_L": {**counts, "label": "moe.py:59 before P1 (estimates; fixed_ms calc). It reads the 30B's "
                                               f"{w30 / 1e6:.1f} MB inside 3.6 ms = {w30 / 3.6e-3 / 1e9:.0f} GB/s, above the "
                                               "measured 188.1 GB/s ceiling: a lower bound on time, not a candidate"},
                "bytes_C": {"res_gbs": round(res_fit, 1), "c_ne1_ms": round(c_ne1, 4),
                            "label": "q35_decode_model.py:114 as published; with the arena in bytes the rate is "
                                     f"{arena30 / (t30 * 1e-3) / 1e9:.1f} GB/s (finding 1)"},
            },
            "the_two_models_disagree": {
                "counts_L_ms": c4["counts_L"]["outside_cpu_experts"], "bytes_C_ms": c4["bytes_C"]["outside_cpu_experts"],
                "difference_ms": round(c4["bytes_C"]["outside_cpu_experts"] - c4["counts_L"]["outside_cpu_experts"], 2),
                "label": "calc, context 4,096",
                "decided_by": "P12's nsys trace of decoded tokens at contexts 4,096 and 24,576: (1) kernel durations summed by "
                              "layer type over the bytes each reads give res_gbs; (2) token wall time less kernel time and the "
                              "CPU experts, over the counted launches and event waits, gives launch_us, sync_us and fixed_ms; "
                              f"(3) the cheap check: the two contexts differ by {kv_extra / 1e6:.1f} MB of KV reads and no "
                              f"launch, so the token grows by {kv_extra / (res_fit * 1e9) * 1e3:.2f} ms under bytes_C, "
                              f"{kv_extra / (r_vram * 1e9) * 1e3:.2f} ms under p1 and counts_L. The losing form is removed.",
            },
        },
        "launches_and_syncs": counts_now,
        "decode": rows,
        "close_the_loop": "the range exceeds 15% of the central figure at both contexts: the model is not calibrated for this "
                          "family until P12; the 15% rule applies from the calibrated row on. After P12 and its drill-down "
                          "(G604): decode.<context>.recalibrated, the K / V read at the measured attn_decode_gbs, against "
                          "P12's measured tok/s",
        "findings": [
            "q35_decode_model.py:49 reads s1_bench.json's weights_mb (bytes / 1048576, native/carthage_native.cpp:447) as MB: "
            f"the fitted R_res is {arena30 / (t30 * 1e-3) / 1e9:.1f} GB/s, not {res_fit:.1f} [calc]",
            "moe.py's fixed_ms 3.6 with 6 us launches and 20 us syncs implies the 30B's resident weights are read above the "
            "measured 188.1 GB/s ceiling [calc]: the launch and sync estimates are too high by about 2x on that token",
            "the plan's 1,114 blocks include DT1 scratch the loader does not allocate at head_dim 256 "
            "(native/engine_load.cu:860); moe.allocations() also models it for any fp16 model with head_dim != 128",
            "moe.allocations() places the NE1 cache before the KV cache; the loader now allocates it after every other "
            "allocation (native/engine_load.cu:929, G360)",
            f"the 32-block ring ({moe.RING_N * s['raw'] / moe.MIB:.1f} MiB) is allocated although a family capped at "
            f"{ROWS} rows never takes the batched path (BATCH_MIN {moe.BATCH_MIN}): about {moe.RING_N} more cache blocks",
            f"launch count: {none['launches']} without a resident block, {every['launches']} with one in every layer "
            f"(moe.decode_token, the form measured on the tiny model) against the plan's first {PLAN_LAUNCHES}: the plan's "
            "per-mixer estimates were low; construction H now takes the model's count (G541)",
            f"the plan's memory table is at {ROWS} scratch rows; the drivers build {ROWS_LOADED}: {loaded0} MiB without "
            f"the cache [calc], {m['cache0_mib']} [measured], and {loaded['ne1_blocks']} blocks by the fixed layout (G548)",
        ],
    }
    return out


def main() -> int:
    out = build(*(Path(a) for a in sys.argv[1:3]))
    (HERE / "q35_decode_prediction_p1.json").write_text(json.dumps(out, indent=1) + "\n")
    v, dec = out["vram_24576"], out["decode"]
    print(json.dumps({"blocks": v["rope_cut_to_max_len"]["ne1_blocks"], "vram": v["rope_cut_to_max_len"]["chunk_rule_mib"],
                      "launches": out["launches_and_syncs"],
                      "as_loaded": {k: v["as_the_drivers_load"][k] for k in ("cache0_mib", "cache_fit_mib", "blocks")},
                      "p1": out["model"]["parameter_sets"]["p1"], "decode": {c: r["prediction"] for c, r in dec.items()},
                      "recalibrated": {c: {k: r["recalibrated"][k] for k in ("bare_tok_s", "measured_tok_s", "miss_pct",
                                                                            "range_bare_tok_s")} for c, r in dec.items()},
                      "outside_ms": {c: {k: x["outside_cpu_experts"] for k, x in r["constructions"].items()}
                                     for c, r in dec.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
