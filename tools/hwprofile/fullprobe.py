"""The SECOND_HARDWARE_PROTOCOL §2 kernel probes behind `python3 -m hwprofile.probe --full` (FOUND_ISSUES M2).

Each probe runs one built tool (make probes), parses its output into measured records ("probed-full", same record shape
as the --quick ones) and keeps the raw output next to the profile (raw/<machine key[:16]>/<probe>.txt) so a fit can be
re-done without the machine. Parsers are pure functions (tests/test_fullprobe.py feeds them the laptop's saved outputs).

  dram_read_vs_threads      build/readbw                  GB/s at 1..allowed threads (best of reps)
  cuda_context_granularity  build/cuda_ctx_probe          via hwprofile.facts.probe (the VRAM models read that record)
  gemv_templates            tools/gemv_probe.py under ncu GEMV section (inst / element, issue rate, bandwidth, fixed)
  cpu_expert_kernel         build/bwtest                  CPU expert bandwidth per (group, symmetric), t_row per MAC
  cpu_gpu_handoff           build/handoff_probe           per-MoE-layer GPU / CPU handoff, M = 1 / 4 / 8 / 16
"""
import json
import re
import statistics
import subprocess
from datetime import datetime

import numpy as np

from . import ROOT

BWTEST_SHAPE = (80, 2048, 1408)  # experts x H x I: Qwen1.5-MoE's expert, the cost model's calibration shape
GROUPS = (64, 128)
ROWS = (1, 2, 3, 4, 8, 16)  # the frozen cpu_v3 fit (results/bwtest_rows.txt)
REPS = 3


def _rec(value, unit, probe, label, cond):
    return {"value": value, "unit": unit, "provenance": "probed-full", "probe": probe, "label": label,
            "date": datetime.now().isoformat(timespec="seconds"), "conditions": cond}


def _run(argv, timeout):
    r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    if r.returncode:
        raise RuntimeError(f"{' '.join(map(str, argv))} failed (rc {r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout


# ---------------------------------------------------------------- parsers (pure)
def parse_readbw(text):
    """{threads: GB/s} from readbw's JSON lines."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            j = json.loads(line)
            out[int(j["threads"])] = float(j["read_gb_s_best"])
    if not out:
        raise ValueError("readbw printed no measurement")
    return out


def parse_handoff(text):
    """{(layer, M): seconds, median over repeated runs} from handoff_probe's JSON lines."""
    runs = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            j = json.loads(line)
            runs.setdefault((j["layer"], int(j["M"])), []).append(float(j["us"]) * 1e-6)
    out = {k: statistics.median(v) for k, v in runs.items()}
    if not {("gpu", 1), ("cpu", 1), ("cpu", 16)} <= set(out):
        raise ValueError("handoff_probe output lacks the GPU / CPU layer rows at M = 1 and 16")
    return out


_BW = re.compile(r"^1 CPU experts alone\s+experts\s+([\d.]+) ms/pass\s+([\d.]+) GB/s")


def parse_bwtest(text):
    """(ms per pass, GB/s) of bwtest's 'experts alone' line."""
    for line in text.splitlines():
        m = _BW.match(line.strip())
        if m:
            return float(m.group(1)), float(m.group(2))
    raise ValueError("bwtest printed no 'experts alone' line")


def handoff_constants(rows):
    """The cost model v3 moe_handoff block, by the frozen rule (results/handoff_probe.txt -> 8.5 / 10.8 / 2.44 us): GPU
    layer flat in M (median over M), CPU layer at M = 1, extra row = (T(16) - T(1)) / 15."""
    gpu = statistics.median(v for (layer, _), v in rows.items() if layer == "gpu")
    t1, t16 = rows[("cpu", 1)], rows[("cpu", 16)]
    return {"gpu_layer_s": float(gpu), "cpu_layer_s": float(t1), "cpu_layer_row_s": float((t16 - t1) / 15)}


def cpu_expert_constants(bw, rows_ms, shape=BWTEST_SHAPE):
    """cost model v3 cpu_v3 block. bw: {(group, sym): [GB/s]}; rows_ms: {group: {rows: [ms/pass]}}.
    t_row per MAC: least squares of T(r) - T(1) = (r - 1) t_row (additive hypothesis A, docs/COSTMODEL_V3.md), divided by
    the MACs of one pass (n_experts x 3 H I)."""
    ne, h, i = shape
    out = {"bw_bytes_s": {}, "t_row_per_mac_s": {}}
    for g in sorted({g for g, _ in bw}):
        out["bw_bytes_s"][str(g)] = {("sym" if s else "asym"): statistics.median(bw[(g, s)]) * 1e9 for gg, s in bw if gg == g}
    for g, by_r in rows_ms.items():
        med = {r: statistics.median(v) * 1e-3 for r, v in by_r.items()}
        x = np.array([r - 1 for r in sorted(med)], dtype=float)
        y = np.array([med[r] - med[1] for r in sorted(med)])
        t_row = float((x @ y) / (x @ x))
        out["t_row_per_mac_s"][str(g)] = t_row / (ne * 3 * h * i)
    return out


# ---------------------------------------------------------------- runners (GPU / CPU jobs: the caller holds the lock)
def run_readbw(cond, raw):
    txt = _run([str(ROOT / "build/readbw"), "2048", "10"], 1800)
    raw["dram_read_vs_threads"] = txt
    gbs = parse_readbw(txt)
    recs = {f"full.dram_read_{t}_threads": _rec(v * 1e9, "bytes_per_s", "build/readbw", f"DRAM read, {t} threads", cond)
            for t, v in gbs.items()}
    best = max(gbs, key=lambda t: gbs[t])
    recs["full.dram_read_best"] = _rec(gbs[best] * 1e9, "bytes_per_s", "build/readbw", f"DRAM read ceiling ({best} threads)",
                                       cond)
    return recs


def run_ctx(cond, raw):
    from . import facts  # noqa: F401 (submodule)
    rec = facts.probe()
    raw["cuda_context_granularity"] = json.dumps(rec)
    if not rec["rule_reproduces_rows"]:
        raise RuntimeError("this GPU's allocation granularity contradicts the VRAM models' rounding rule: predictions "
                           "would be UNKNOWN - the rule needs a new row before anything is planned here")
    return {"full.cuda_context": _rec(rec["cuda_context_mib"] * 2**20, "bytes", "build/cuda_ctx_probe",
                                      "CUDA context device memory", cond)}


def run_handoff(cond, raw):
    txt = _run([str(ROOT / "build/handoff_probe")], 600)
    raw["cpu_gpu_handoff"] = txt
    c = handoff_constants(parse_handoff(txt))
    return {f"full.handoff_{k[:-2]}": _rec(v, "s", "build/handoff_probe", f"MoE handoff {k}", cond) for k, v in c.items()}


def run_bwtest(cond, raw):
    ne, h, i = BWTEST_SHAPE
    bw, rows, log = {}, {}, []
    for g in GROUPS:
        for sym in (0, 1):
            for _ in range(REPS):
                txt = _run([str(ROOT / "build/bwtest"), str(ne), str(h), str(i), "4", str(sym), str(g), "1", "1"], 600)
                log.append(f"# g{g} sym{sym}\n{txt}")
                bw.setdefault((g, sym), []).append(parse_bwtest(txt)[1])
        for r in ROWS:
            for _ in range(REPS):
                txt = _run([str(ROOT / "build/bwtest"), str(ne), str(h), str(i), "2", "0", str(g), str(r), "1"], 600)
                log.append(f"# g{g} R{r}\n{txt}")
                rows.setdefault(g, {}).setdefault(r, []).append(parse_bwtest(txt)[0])
    raw["cpu_expert_kernel"] = "\n".join(log)
    c = cpu_expert_constants(bw, rows)
    recs = {}
    for g, d in c["bw_bytes_s"].items():
        for s, v in d.items():
            recs[f"full.cpu_expert_bw_g{g}_{s}"] = _rec(v, "bytes_per_s", "build/bwtest", f"CPU expert kernel g{g} {s}", cond)
    for g, v in c["t_row_per_mac_s"].items():
        recs[f"full.cpu_expert_t_row_per_mac_g{g}"] = _rec(v, "s", "build/bwtest", f"CPU expert extra row per MAC g{g}", cond)
    return recs


RUNNERS = {"dram_read_vs_threads": run_readbw, "cuda_context_granularity": run_ctx, "cpu_expert_kernel": run_bwtest,
           "cpu_gpu_handoff": run_handoff}
