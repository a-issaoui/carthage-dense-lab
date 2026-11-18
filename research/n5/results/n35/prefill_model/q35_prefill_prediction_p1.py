#!/usr/bin/env python3
"""N35 KAT stage 5, package P1 (FIXES G574, G570 c): the native prefill prediction of the qwen3_5_moe family from
tools/carthage_cost/moe.py and the real header, before any stage 5 engine code. CPU only: the header is read, never
the blobs.

    python3 -B research/n5/results/n35/prefill_model/q35_prefill_prediction_p1.py [KAT.cbin]
        -> q35_prefill_prediction_p1.json beside this file

For each piece size R of the plan (D1, D2): one R-row pass by layer type (launches, syncs, bytes, work), the group
size g = ceil(stream / work) (D3), the resident blocks that fit beside R rows of scratch and g pieces, and the TTFT of
a cold 4,096- and 24,576-row prompt in the canonical cut (moe.prefill: full R-row passes from row 0, one tail).
Beside the model: the plan's own simplified form (launches 40 x (4 + 14 t) + 520, the projections' MACs, the
stream; no byte, sync or transfer term) from the same inputs, so every difference is a named term. Every figure is
labelled measured / calc / estimate; the inputs that are estimates are in ESTIMATES with what measures them.

After P12 and its drill-down (FIXES G605): the rates measured on KAT (MEASURED: the attention's MAC rate, the serial
DeltaNet step, the exposed launch) and the one fitted rate (FITTED: a batched pass's GEMM / conversion rate) time every
figure here, and `calibration` holds the fit at 4,031 rows and the held-out 24,447 against P12's measured TTFT.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO))
from tools.carthage_cost import moe  # noqa: E402

KAT_CBIN = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
MAX_LEN, CAP_MIB, MARGIN_MIB = 24576, 3600.0, 64.0  # the decode record's context and cap (decode_model, plan 4.2)
ARMS = (16, 128, 256, 512, 1024, 2048)  # the plan's D1 (16-row passes) and D2 (batched) candidates
PROMPTS = (4096, 24576)
# [measured, oracle routes: research/n5/results/n35/route/routes10.npz (git-ignored, 30 MB; 10 tasks, 30,813 rows
# x 40 layers x top 8)] mean distinct experts a layer's window of `rows` rows routes to, non-overlapping windows
# inside each sequence, mean over windows and layers (the plan's section 0.1 table; touched_table() recomputes it)
TOUCHED = {2: 14.0, 3: 19.2, 5: 28.2, 9: 43.1, 16: 62.8, 48: 115.5, 64: 131.7, 128: 170.2, 256: 204.2, 512: 228.7,
           1024: 244.2, 1536: 250.8, 2048: 254.2}
ROUTES = REPO / "research/n5/results/n35/route/routes10.npz"
# what each input that is not measured on KAT is, and the measurement that replaces it
DRILL = REPO / "research/n5/results/n35/drill/results/q35_drill.json"
P12 = REPO / "research/n5/results/n35/p12/results/q35_p12.json"
# the rates the drill-down measured on KAT (FIXES G604, G605): they left ESTIMATES, each with the record that measures it
MEASURED = {
    "q35_launch_us": "research/n5/results/n35/drill/results/q35_drill.json analysis.prefill.4096.vs_model."
                     "host_idle_us_per_launch (a batched pass; was launch_us 6, serial)",
    "attn_prefill_macs": "research/n5/results/n35/drill/results/q35_drill.json analysis.prefill.4096.vs_model."
                         "attention_effective_macs_per_s (was gpu_macs)",
    "dn_step_us": "research/n5/results/n35/drill/results/q35_drill.json analysis.prefill.4096.vs_model."
                  "dn_step_us_per_row_layer (was dn_step_serial, not modelled)",
}
# calc, not measured: solved from a measured TTFT with the rates above (calibration), batched passes only
FITTED = {
    "q35_macs": "calc: fitted to the 4,031-row TTFT, research/n5/results/n35/p12/results/q35_p12.json "
                "timed.4096.ttft_s (was gpu_macs, the 30B's, on the batched path)",
}
ESTIMATES = {
    "launch_us": [moe.rate("launch_us"), "estimate: one eager host launch, now on the row path (< 48 rows) and "
                  "decode only", "the stage 5 queue's nsys rows of a 20-row pass (launch gaps)"],
    "sync_us": [moe.rate("sync_us"), "estimate: one blocking event / stream sync",
                "P12 timed trace (the route's stream sync per layer and piece)"],
    "gpu_macs_row_path": [moe.rate("gpu_macs"), "measured on the 30B (results/n32/qd), applied to KAT's row path "
                          "(< 48 rows, GEMVs): estimate there", "the stage 5 queue: a 20-row pass's kernel times"],
    "pcie_gbs": [moe.rate("pcie_gbs"), "measured on the 30B's 512-row stream (results/n32/qa): estimate for KAT; the "
                 "drill-down's H2D copy time agrees (see calibration.pcie_check) but the stream is hidden there",
                 "a stream-bound KAT pass (R >= 1,024 or a resident cache of 0)"],
    "vram_gbs": [moe.rate("vram_gbs"), "calc: 85% of the measured read ceiling; the per-row router reads and the "
                 "stage slots are charged at it", "P12 timed trace: route and conversion kernel times (ncu)"],
    "touched": ["TOUCHED", "measured on the oracle's routes (reference model), not on the engine's",
                "stage 5 queue: the engine's routing counters per pass (touched experts per layer)"],
    "batch_shared_launches": [8, "calc: the shared expert of a batched pass, launch_qlinear's count per projection; "
                              "never counted on hardware", "stage 5 queue: nsys launch count of one 512-row pass"],
    "context_mib": ["hwprofile.facts", "measured per host by hwprofile.facts; the 53.9 MiB fallback where it is not "
                    "measured is an estimate (Codex s5p1 #2)", "the engine's CUDA context measured at load on the host"],
}


def touched_table(path: Path = ROUTES) -> dict[int, float]:
    """TOUCHED recomputed from the routes record (when it is on this host)."""
    import numpy as np
    z = np.load(path)
    idx, seq = z["idx"], z["seq"]
    out = {}
    for K in TOUCHED:
        tot, n = 0, 0
        for q in np.unique(seq):
            rows = np.flatnonzero(seq == q)
            for s0 in range(rows[0], rows[-1] + 2 - K, K):
                w = idx[:, s0:s0 + K, :].reshape(idx.shape[0], -1)
                tot += sum(len(np.unique(x)) for x in w)
                n += idx.shape[0]
        out[K] = round(tot / n, 1)
    return out


def terms(recs: list[dict]) -> dict:
    """The seconds of each term of moe.seconds over group records of the typed family (the stream and the work it
    hides behind apart)."""
    v, p = moe.rate("vram_gbs") * 1e9, moe.rate("pcie_gbs") * 1e9

    def batched(r: dict) -> bool:
        return r.get("path") in ("batch", "group")
    t = {"launches": sum(r["launches"] * moe.rate("q35_launch_us" if batched(r) else "launch_us") for r in recs) * 1e-6,
         "macs": sum((r.get("macs", 0) - r.get("attn_macs", 0) - r.get("dn_step_macs", 0))
                     / moe.rate("q35_macs" if batched(r) else "gpu_macs") for r in recs),
         "attention": sum(r.get("attn_macs", 0) for r in recs) / moe.rate("attn_prefill_macs"),
         "dn_step": sum(r.get("dn_rows", 0) for r in recs) * moe.rate("dn_step_us") * 1e-6,
         "vram_router_and_stage": sum(r["vram"] - r.get("overlap", 0) for r in recs) / v,
         # the K / V and the DeltaNet state are inside the attention and dn_step terms (kernel_bytes)
         "resident_weights": sum(r.get("resident", 0) - r.get("kernel_bytes", 0) for r in recs) / v,
         "syncs": sum(r["syncs"] for r in recs) * moe.rate("sync_us") * 1e-6,
         "transfers": sum(r["pcie"] - r.get("stream", 0) + r["d2h"] + r.get("h2d", 0) for r in recs) / p,
         "dram": sum(r.get("dram", 0) for r in recs) / (moe.rate("dram_gbs") * 1e9),
         "stream": sum(r.get("stream", 0) for r in recs) / p}
    return {k: round(x, 3) for k, x in t.items()}


def plan_form(s: dict, R: int, resident: int, t) -> dict:  # noqa: ANN001
    """The plan's D2 form: per piece 40 x (4 + 14 t(R)) + 520 launches at launch_us, the projections' and experts'
    MACs per row and the attention's scores at gpu_macs; per group the longer of its pieces' work and one stream."""
    L, macs_row = s["layers"], sum(s["lin_macs"][g] for g in ("attention", "deltanet", "shared"))
    macs_row += L * (s["k"] * 3 * s["I"] * s["H"] + s["E"] * s["H"])
    qo, na = s["heads"] * s["head_dim"], s["attn_layers"]
    launches = round(L * (4 + 14 * t(R)) + 520)
    stream = (L * s["E"] - resident) * s["raw"] / (moe.rate("pcie_gbs") * 1e9)

    def work(rows: int, pos: int) -> float:
        scores = na * 2 * qo * (rows * pos + rows * (rows + 1) // 2)
        return launches * moe.rate("launch_us") * 1e-6 + (rows * macs_row + scores) / moe.rate("gpu_macs")
    g = max(1, math.ceil(stream / work(R, 0)))
    ttft = {str(n): round(sum(max(sum(work(r, p) for r, p in grp), stream)
                                for grp in moe.groups(moe.pieces(n, R), g)), 2) for n in PROMPTS}
    return {"launches_per_piece": launches, "work_s": round(work(R, 0), 3), "stream_s": round(stream, 3), "g": g,
            "ttft_s": ttft, "macs_per_row": macs_row}


def arm(h: dict, s: dict, R: int, t) -> dict:  # noqa: ANN001
    """One piece size: its pass, g and the blocks that fit with them (a fixed point: g needs the blocks, the blocks
    the pieces' buffers), the prompts' TTFT."""
    g, blocks = 1, 0
    for _ in range(4):
        blocks = moe.ne1_fit(h, MAX_LEN, CAP_MIB, MARGIN_MIB, rows=max(R, moe.MOE_ROWS), share=max(g, 1))
        g2 = moe.group_size(s, R, blocks, t)
        if g2 == g:
            break
        g = g2
    p = moe.prefill_pass(s, R, touched=t(min(R, moe.MOE_ROWS) if R < moe.BATCH_MIN else R), resident=blocks)
    one = {key: p[key] for key in ("path", "launches", "syncs", "dram", "vram", "resident", "pcie", "stream", "macs")
           if key in p}
    one["by_type"] = {g_: {key: v[key] for key in ("launches", "macs", "resident")} for g_, v in p["types"].items()}
    one["seconds"] = round(moe.seconds(p), 3)
    prompts = {}
    for n in PROMPTS:
        r = moe.prefill(s, n, R, share=g, resident=blocks if R >= moe.BATCH_MIN else 0, touched=t)
        prompts[str(n)] = {"ttft_s": round(moe.ttft(s, n, R, share=g, resident=blocks if R >= moe.BATCH_MIN else 0,
                                                    touched=t), 2),
                           "rows_s": round(n / r["seconds"], 1), "groups": len(r["groups"]),
                           "launches": r["launches"], "syncs": r["syncs"],
                           "bytes": {key: r.get(key, 0) for key in ("dram", "pcie", "stream", "vram", "resident")},
                           "macs": r.get("macs", 0), "terms_s": terms(r["groups"])}
    return {"g": g, "resident_blocks": blocks, "pass": one, "prompts": prompts}


def calibration(s: dict) -> dict:
    """G605's recalibration against the drill-down and P12 at the rows they ran (R = 512, share SHARE, the resident
    blocks P12 measured at load). Fit: attn_prefill_macs, dn_step_us and q35_launch_us are the drill-down's
    4,031-row figures; q35_macs is solved (bisection, the TTFT falls as it grows) so the 4,031-row TTFT equals P12's
    with every other term at its rate. 24,447 rows is the held-out point."""
    drill, p12 = json.loads(DRILL.read_text()), json.loads(P12.read_text())["timed"]
    # R: session's prefill chunk in both queues (research/n5/results/n35/drill/q35_drill_queue.py CHUNK)
    blocks, R, t = drill["predictions"]["resident_blocks"], moe.MAX_ROWS, moe.touched_rows(s, TOUCHED)
    rows = {ctx: p12[ctx]["ttft_s"]["prompt_rows"] for ctx in ("4096", "24576")}
    meas = {ctx: p12[ctx]["ttft_s"]["measured"] for ctx in rows}

    def ttft(n: int) -> float:
        return moe.ttft(s, n, R, share=moe.SHARE, resident=blocks, touched=t)
    keep = moe.RATES["q35_macs"]
    lo, hi = 1e10, 1e14
    out = {}
    try:
        for _ in range(200):
            mid = (lo * hi) ** 0.5
            moe.RATES["q35_macs"] = (mid, keep[1])
            lo, hi = (lo, mid) if ttft(rows["4096"]) < meas["4096"] else (mid, hi)
        # the figures below are built on the solved rate, whatever the stored table holds (Codex r2 #1)
        fit = float(f"{(lo * hi) ** 0.5:.6g}")
        moe.RATES["q35_macs"] = (fit, keep[1])
        for ctx, n in rows.items():
            p = moe.prefill(s, n, R, share=moe.SHARE, resident=blocks, touched=t)
            model, m = ttft(n), meas[ctx]
            out[str(n)] = {"before": drill["predictions"]["prefill"][ctx]["ttft_s"], "model": round(model, 2),
                           "measured": round(m, 2), "miss_pct": round((model / m - 1) * 100, 1),
                           "held_out": ctx != "4096", "launches": p["launches"],
                           "measured_launches": drill["analysis"]["prefill"][ctx]["launches"],
                           "terms_s": terms(p["groups"])}
    finally:
        moe.RATES["q35_macs"] = keep
    a = drill["analysis"]["prefill"]["4096"]
    stream = moe.prefill(s, rows["4096"], R, share=moe.SHARE, resident=blocks, touched=t)["stream"]
    return {
        "label": "calc (moe.ttft at the rates below) vs measured (P12's untraced TTFT); before: the drill-down's "
                 "prediction at the rates before this recalibration",
        "how": "attn_prefill_macs, dn_step_us, q35_launch_us: the drill-down's 4,031-row figures (its record); "
               "q35_macs: bisection so the 4,031-row TTFT equals P12's; 24,447 rows held out",
        "R": R, "share": moe.SHARE, "resident_blocks": blocks, "q35_macs_fit": fit,
        "rates": {k: list(moe.RATES[k]) for k in MEASURED},
        "fitted": {"q35_macs": [fit, FITTED["q35_macs"]]},
        "stored_q35_macs": [moe.rate("q35_macs"), "moe.RATES, rounded from the fit; the rest of this record uses it"],
        "ttft_s": out,
        "pcie_check": {"stream_bytes_4031": stream, "h2d_copy_s_measured": a["h2d_copy_s"],
                       "gbs": round(stream / a["h2d_copy_s"] / 1e9, 2), "pcie_gbs": moe.rate("pcie_gbs"),
                       "label": "calc bytes over the measured H2D copy time (the ring's stream, hidden behind the "
                                "kernels here)"},
    }


def build(kat_path: Path = KAT_CBIN) -> dict:
    h = moe.header(str(kat_path))
    s = moe.shape(h)
    t = moe.touched_rows(s, TOUCHED)
    arms = {str(R): arm(h, s, R, t) for R in ARMS}
    plan = {str(R): plan_form(s, R, arms[str(R)]["resident_blocks"], t) for R in ARMS if R >= moe.BATCH_MIN}
    # the plan's figures were written at 1,018 resident blocks for every R (D2's table): its own form at those
    plan_1018 = {str(R): plan_form(s, R, 1018, t) for R in ARMS if R >= moe.BATCH_MIN}
    m, q = arms["512"]["prompts"], plan_1018["512"]["ttft_s"]
    miss = {n: round((m[n]["ttft_s"] / q[n] - 1) * 100, 1) for n in q}
    p20 = moe.prefill_pass(s, 20)
    return {
        "what": "KAT-Coder-V2.5-Dev (qwen3_5_moe) native prefill prediction, stage 5 package P1; no stage 5 engine "
                "code exists yet",
        "labels": {"launches, syncs, bytes, macs, g, resident_blocks, groups": "calc (moe.prefill_pass / prefill, the "
                   "header, the inputs below)", "seconds, ttft_s, rows_s, terms_s, work_s, stream_s": "estimate (RATES; "
                   "see ESTIMATES)", "touched": "measured on the oracle's routes"},
        "inputs": {"kat_header": ["<models>/cbin-kat-dev/kat-dev.cbin", "measured (header only)"],
                   "max_len": [MAX_LEN, "the plan's context"], "cap_mib": [CAP_MIB, "the decode record's cap"],
                   "margin_mib": [MARGIN_MIB, "ne1_fit's default"],
                   # the CUDA context in the fit (hwprofile.facts: this host's measurement, else its constant)
                   "context_mib": list(moe.context()),
                   "touched": [{str(k): v for k, v in TOUCHED.items()},
                               "measured: research/n5/results/n35/route/routes10.npz, per-sequence windows"],
                   "rates": {k: list(v) for k, v in moe.RATES.items() if k != "fixed_ms"}},
        "estimates": ESTIMATES,
        "measured_rates": {k: [moe.rate(k), MEASURED[k]] for k in MEASURED},
        "fitted_rates": {k: [moe.rate(k), FITTED[k]] for k in FITTED},
        "calibration": calibration(s),
        "anchors": {"prefill_pass_20_rows": {"launches": p20["launches"], "syncs": p20["syncs"],
                                             "label": "calc; measured equal on the engine (decode_model record, P12)"},
                    "decode_token_launches": moe.decode_token(s)["launches"]},
        "arms": arms,
        "plan_form": plan_1018,
        "plan_form_at_fitted_blocks": plan,
        "model_vs_plan_512": {"miss_pct": miss, "label": "estimate: the model's TTFT against the plan's form at "
                              "R = 512, g = 2, 1,018 blocks; above 15% is a finding (see terms_s)"},
    }


def main() -> int:
    out = build(Path(sys.argv[1]) if len(sys.argv) > 1 else KAT_CBIN)
    path = HERE / "q35_prefill_prediction_p1.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({R: {n: v["ttft_s"] for n, v in a["prompts"].items()} for R, a in out["arms"].items()}))
    print(json.dumps(out["model_vs_plan_512"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
