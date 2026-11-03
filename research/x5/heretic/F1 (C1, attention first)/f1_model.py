"""F1 static model, calibration and replay. CPU only. All per-instruction counts come from cfa_probe.sass /
calib_*.sass via sass_loops.py (static, compiled here); measured times come from the nsys CSVs named below.
Machine model (fixed in PREREG.md): 1.5 GHz, 14 SMs x 4 SMSPs, FMA-pipe ops (FFMA/FMUL/FADD/IMAD/HADD2) 2 cycles per
warp instruction per SMSP, issue 1 warp-instr/clk/SMSP, MUFU 8 cycles/warp-instr/SMSP, shared 1 wavefront/clk/SM.
"""
import json
import math
import sys
from collections import Counter

import sass_loops as S

CLK, SM, SMSP = 1.5e9, 14, 56
PEAK15 = 896 * 2 * CLK  # 2.688 TFLOPS at 1.5 GHz
PEAK3 = 3.0e12          # the "3 TFLOPS" used by the thresholds and c1_ceiling.py
OUT = {}


def census(path, fn, lo, hi):
    ins = S.parse(path, fn)
    return Counter(S.cls(op, a) for x, op, a in ins if lo <= x <= hi)


def pipes(c):
    fma = 2 * (c["fp32"] + c["imad"] + c["conv"])
    issue = sum(c.values())
    return fma, issue, 8 * c["mufu"]


def add(a, b, k=1):
    r = Counter(a)
    for key, v in b.items():
        r[key] += k * v
    return r


# ---------------- probe: per (warp, 64-key tile) instruction counts ----------------
def probe_tile(rb):
    f, fn = "cfa_probe.sass", f"cfa_part_kernelILi{rb}ELi4E"
    ins = S.parse(f, fn)
    lps = sorted(set(S.loops(ins)))
    # identify loops: outer tile loop = largest; inner = K stage (sts=16), QK (fp32 128), V stage (gmem 4, sts 4), PV (fp32 256)
    cens = {lp: Counter(S.cls(op, a) for x, op, a in ins if lp[0] <= x <= lp[1]) for lp in lps}
    outer = max(lps, key=lambda lp: sum(cens[lp].values()))
    inner = [lp for lp in lps if outer[0] < lp[0] and lp[1] < outer[1]]
    kst = [lp for lp in inner if cens[lp]["sts"] == 16][0]
    qk = [lp for lp in inner if cens[lp]["fp32"] == 128][0]
    vst = [lp for lp in inner if cens[lp]["sts"] == 4 and cens[lp]["gmem"] == 4][0]
    pv = [lp for lp in inner if cens[lp]["fp32"] == 256][0]
    rem = Counter(cens[outer])
    for lp in (kst, qk, vst, pv):
        for key, v in cens[lp].items():
            rem[key] -= v
    nt = rb // 4 * 16
    passes = {"kst": (64 * 128 // 8) // nt // cens[kst]["gmem"], "qk": 128 // 8,
              "vst": (64 * 128 // 4) // nt // cens[vst]["gmem"], "pv": 64 // 8}
    tot = Counter(rem)
    for name, lp in (("kst", kst), ("qk", qk), ("vst", vst), ("pv", pv)):
        tot = add(tot, cens[lp], passes[name])
    # shared wavefronts per warp-tile (address analysis of the source, stated in the report):
    # QK: Q float4 broadcast within half-warps (1 wf) + K 16 distinct float4 (2 wf) per j; PV: P (1) + 2 x V (2) per c;
    # K stage STS.32 conflict-free (1 wf each); V stage STS.128 consecutive (4 wf); P store STS.128 16-way (16 wf x 2 rg)
    wf = 128 * 3 + 64 * 5 + passes["kst"] * cens[kst]["sts"] + passes["vst"] * cens[vst]["sts"] * 4 + 4 * 32
    wf_worst = 128 * 2 * 4 + 64 * 3 * 4 + passes["kst"] * cens[kst]["sts"] + passes["vst"] * cens[vst]["sts"] * 4 + 4 * 32
    return dict(rem=dict(rem), passes=passes, total=dict(tot), wf=wf, wf_worst=wf_worst, nt=nt,
                loops={k: hex(v[0]) for k, v in (("outer", outer), ("kst", kst), ("qk", qk), ("vst", vst), ("pv", pv))})


def probe_layer(R, L, tps, G=6, KVH=2, verbose=False):
    nv = R * G
    rb = 8 if nv <= 8 else 32
    t = probe_tile(rb)
    fma, issue, mufu = pipes(Counter(t["total"]))
    warps = t["nt"] // 32
    nrb = math.ceil(nv / rb)
    ntile = math.ceil((L + R) / 64)
    nsplit = math.ceil(ntile / tps)
    blocks = KVH * nsplit * nrb
    wt = KVH * nrb * ntile * warps  # warp-tiles (every tile of every block; last split may be short)
    cyc_fma, cyc_issue, cyc_mufu = wt * fma / SMSP, wt * issue / SMSP, wt * mufu / SMSP
    cyc_lds = wt * t["wf"] / SM
    cyc_lds_w = wt * t["wf_worst"] / SM
    static = max(cyc_fma, cyc_issue, cyc_lds, cyc_mufu) / CLK
    # hostile extras: wave quantisation at 1 block per SM (56 KB smem at RB=32; RB=8 is 1 warp per block, 38 KB -> 1/SM)
    per_block = tps * max(fma, issue) / CLK  # one warp per SMSP, block's warps on distinct SMSPs
    waves = math.ceil(blocks / SM)
    static_wave = waves * per_block
    kv_bytes = KVH * nrb * ntile * 64 * 128 * 2 * 2  # K+V fp16 read per row block (no reuse across row blocks assumed)
    part_bytes = 2 * KVH * nv * nsplit * 130 * 4      # partial write + merge read
    mem = (kv_bytes + part_bytes) / 188.1e9
    flop = 12 * 512 * (R * L + R * (R - 1) / 2)  # per layer, all 12 heads
    r = dict(R=R, L=L, tps=tps, rb=rb, blocks=blocks, waves=waves, warp_tiles=wt,
             us_fma=cyc_fma / CLK * 1e6, us_issue=cyc_issue / CLK * 1e6, us_lds=cyc_lds / CLK * 1e6,
             us_lds_worst=cyc_lds_w / CLK * 1e6, us_mufu=cyc_mufu / CLK * 1e6, static_us=static * 1e6,
             static_wave_us=static_wave * 1e6, mem_us=mem * 1e6, hostile_us=(static_wave + mem) * 1e6,
             mflop=flop / 1e6, static_pct_peak3=flop / static / PEAK3 * 100)
    return r


# ---------------- calibration ----------------
def calib():
    A = "calib_carthage_attention.sass"
    res = {}
    # decode_attention_kv1_kernel<4,1>: M > 1 path (U = 1); loop 0x00f20-0x016a0 = 2 positions unrolled
    c = census(A, "_Z27decode_attention_kv1_kernelILi4ELi1E", 0x00f20, 0x016a0)
    fma, issue, mufu = pipes(c)
    per_pos = max(fma, issue, mufu) / 2
    wp = 12 * 16 * 2048  # warp-position updates, R16 L2048
    st = wp * per_pos / SMSP / CLK
    meas = 506.9223e-6  # results/s5/q15_kv0_R16_c2048_cuda_gpu_kern_sum.csv avg
    res["decode_kv1_R16_L2048"] = dict(census=dict(c), cyc_per_pos=per_pos, static_us=st * 1e6, meas_us=meas * 1e6,
                                       d=meas / st)
    # PA1 prefill_attention_kv1_kernel<4>: loop 0x01e50-0x06430 = 16 (row, position) updates
    c = census(A, "_Z28prefill_attention_kv1_kernelILi4E", 0x01e50, 0x06430)
    fma, issue, mufu = pipes(c)
    per_upd = max(fma, issue, mufu) / 16
    eff_static = 512 / (per_upd * 32)  # fraction of PEAK15
    res["PA1_sensitivity"] = dict(census=dict(c), cyc_per_update=per_upd, static_pct_peak15=eff_static * 100,
                                  meas_pct_peak3=[11.2, 14.8],
                                  d=[eff_static * PEAK15 / (e / 100 * PEAK3) for e in (11.2, 14.8)])
    # PA2 prefill_flash_kernel<128, KV1>: outer tile loop 0x02fd0-0x0bbe0, QK 0x04010-0x04810 (x32), PV 0x0b0b0-0x0bb00 (x16)
    P = "calib_carthage_prefill_flash.sass"
    fn = "prefill_flash_kernelILi128ELb1ELb0ELb0E"
    outer, qk, pv = census(P, fn, 0x02fd0, 0x0bbe0), census(P, fn, 0x04010, 0x04810), census(P, fn, 0x0b0b0, 0x0bb00)
    tile = add(add(add(outer, qk, -1), pv, -1), qk, 32)
    tile = add(tile, pv, 16)
    fma, issue, mufu = pipes(tile)
    cyc = max(fma, issue, mufu)
    # Qwen3-0.6B 4096-token prefill, chunks of 512 rows (8 chunks x 28 layers x 2 runs = 448 instances), G = 2 ->
    # row tile RB = 32, grid (8 kv heads, 16 row tiles), 8 warps; block tiles = floor((last row pos) / 64) + 1
    per_chunk = []
    for ch in range(8):
        wt = 0
        for y in range(16):
            last = 512 * ch + 32 * y + 31
            wt += 8 * (last // 64 + 1) * 8  # kv heads x tiles x warps
        per_chunk.append(wt * cyc / SMSP / CLK)
    meas_avg, meas_min, meas_max = 5.0901440e-3, 0.790303e-3, 9.376571e-3  # profiles/claude/prefill4096_pa2.kernels.csv
    st_avg = sum(per_chunk) / 8
    res["PA2_q3_0.6B_4096"] = dict(census_tile=dict(tile), cyc_per_warp_tile=cyc, static_pct_peak15=8192 / cyc * 100,
                                   static_avg_ms=st_avg * 1e3, meas_avg_ms=meas_avg * 1e3,
                                   d_avg=meas_avg / st_avg, d_chunk0=meas_min / per_chunk[0],
                                   d_chunk7=meas_max / per_chunk[7])
    return res


if __name__ == "__main__":
    OUT["probe_tile_rb32"] = probe_tile(32)
    OUT["probe_tile_rb8"] = probe_tile(8)
    OUT["calib"] = cal = calib()
    d_dec = cal["decode_kv1_R16_L2048"]["d"]
    d_pa2 = [cal["PA2_q3_0.6B_4096"][k] for k in ("d_avg", "d_chunk0", "d_chunk7")]
    d_pa1 = cal["PA1_sensitivity"]["d"]
    dmax, dmin = max([d_dec] + d_pa2), min([d_dec] + d_pa2)
    dmax_pa1 = max([d_dec] + d_pa2 + d_pa1)
    OUT["derate"] = dict(d_decode=d_dec, d_pa2=d_pa2, d_pa1=d_pa1, dmax=dmax, dmin=dmin, dmax_incl_pa1=dmax_pa1)
    rows = []
    for tps in (1, 2, 4):
        for R, L in ((16, 2048), (16, 512), (1, 512), (1, 2048), (4, 2048), (8, 2048)):
            r = probe_layer(R, L, tps)
            r["cons_us"] = r["static_us"] * dmax
            r["opt_us"] = r["static_us"] * dmin
            r["cons_incl_pa1_us"] = r["static_us"] * dmax_pa1
            r["hostile_cons_us"] = r["hostile_us"] * dmax
            rows.append(r)
    OUT["layers"] = rows
    json.dump(OUT, open(sys.argv[1] if len(sys.argv) > 1 else "f1_model.json", "w"), indent=1, default=str)
    print(json.dumps(OUT["calib"], indent=1, default=str))
    print(json.dumps(OUT["derate"], indent=1))
    print(json.dumps({k: OUT["probe_tile_rb32"][k] for k in ("passes", "total", "wf", "wf_worst", "loops")}, default=str))
    print(json.dumps({k: OUT["probe_tile_rb8"][k] for k in ("passes", "total", "wf", "wf_worst")}, default=str))
    keys = ["tps", "R", "L", "blocks", "waves", "us_fma", "us_issue", "us_lds", "us_lds_worst", "us_mufu", "static_us",
            "static_pct_peak3", "static_wave_us", "mem_us", "hostile_us", "cons_us", "opt_us", "cons_incl_pa1_us",
            "hostile_cons_us"]
    print(" ".join(f"{k:>9s}" for k in keys))
    for r in rows:
        print(" ".join(f"{r[k]:9.1f}" if isinstance(r[k], float) else f"{r[k]:9d}" for k in keys))
