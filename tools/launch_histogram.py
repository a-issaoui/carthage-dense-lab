#!/usr/bin/env python3
"""Whole-token launch histogram (ROADMAP V6; ported from gpu:tools/launch_histogram.py): for every kernel launch of
one decode step - time (Nsight Systems, real clocks, CUDA graphs traced per node), grid / block / registers, DRAM bytes
and L2 sector hit rate (Nsight Compute) - so a merge, fusion or attention change is chosen from where the time goes.

  python3 tools/measuring_lock.py run -- python3 tools/launch_histogram.py capture OUT B CTX [MODEL.cbin]
  python3 tools/launch_histogram.py report OUT          -> OUT.launches.json + table on stdout

capture: a gated build only (tools/release_gate.gated()), under the measuring lock; `carthage-native batchprof MODEL
B PASSES` with CARTHAGE_CTX=CTX, CARTHAGE_MAX_LEN=CTX+64 and the artifact's recommended configuration
(runtime/production_config: the five fusions + KV8V=auto, so an INT8-V cache from max_len 2,048). nsys runs 48 timed
passes; ncu runs ONE pass with --replay-mode application + --cache-control none (each metric pass reruns the whole
program, so L2 holds what the preceding kernels left) and --clock-control none (the GPU's own clocks). ncu times are
replay times and are NOT used: time comes from nsys, bytes and hit rate from ncu.
report: a decode step starts at its embed launch; steps containing prefill kernels (qgemm*, prefill*) are skipped. The
ncu step is the LAST decode step of its run; launches are joined by position inside the step and names and grids
must match position by position (else the report refuses). DRAM % = (read + write bytes) / nsys median time / PEAK_GBS.
Groups are kernel name x grid (two launches of one kernel with different grids are different projections).
"""
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
PEAK_GBS = 188.0  # measured copy bandwidth of this GPU (gpu:MASTER_PLAN); a profile constant
METRICS = "dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,launch__grid_size,gpu__time_duration.sum"
PREFILL = ("prefill",)  # prefill attention marks a prompt chunk; qgemm alone may be a multi-row decode
WARMUP, PASSES = 5, 48  # batchprof: 5 warm-up steps, then the timed passes (native/carthage_native.cpp)


def thermal():
    p = Path("/run/thermalctl.status")
    return p.read_text().strip() if p.exists() else "UNAVAILABLE"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def launch_env(ctx):
    from runtime.production_config import QWEN3_06B_RECOMMENDED_ENV
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    return {**env, **QWEN3_06B_RECOMMENDED_ENV, "CARTHAGE_CTX": str(ctx), "CARTHAGE_MAX_LEN": str(ctx + 64)}


def capture(out, b, ctx, model=MODEL):
    from release_gate import gated
    Path(out + ".launches.json").unlink(missing_ok=True)  # before anything that can fail: no stale report survives
    if not os.environ.get("CARTHAGE_GPU_LOCK_HELD"):
        sys.exit("run under the measuring lock: python3 tools/measuring_lock.py run -- ...")
    why = gated()
    if why:
        sys.exit(f"capture refused: {why}")
    exe_sha, model_sha = sha(EXE), sha(model)
    env = launch_env(int(ctx))
    eng = [str(EXE), "batchprof", str(model), str(b)]
    nsys = ["nsys", "profile", "-t", "cuda", "--cuda-graph-trace=node", "--force-overwrite", "true", "--export", "sqlite",
            "-o", out + ".nsys", *eng, str(PASSES)]
    ncu = ["ncu", "--replay-mode", "application", "--cache-control", "none", "--clock-control", "none", "--metrics",
           METRICS, "--csv", "--page", "raw", "--log-file", out + ".ncu.csv", *eng, "1"]
    rec = {"model": str(model), "B": int(b), "ctx": int(ctx), "binary_sha256": exe_sha, "model_sha256": model_sha,
           "env": {k: v for k, v in env.items() if k.startswith("CARTHAGE_")}, "nsys_cmd": nsys, "ncu_cmd": ncu,
           "valid": False}
    for f in (out + ".capture.json", out + ".nsys.sqlite", out + ".nsys.nsys-rep", out + ".ncu.csv", out + ".launches.json"):
        Path(f).unlink(missing_ok=True)  # a failed or aborted capture can never pair with an older record
    Path(out + ".capture.json").write_text(json.dumps(rec, indent=1) + "\n")  # invalid until the end, even on a kill
    rec["thermalctl_before"] = thermal()
    for name, cmd in (("nsys", nsys), ("ncu", ncu)):
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        rec[f"{name}_rc"] = r.returncode
        if r.returncode:
            rec["error"] = (r.stdout + r.stderr)[-1500:]
            Path(out + ".capture.json").write_text(json.dumps(rec, indent=1) + "\n")
            sys.exit(f"{name} failed: {rec['error']}")
    rec["thermalctl_after"] = thermal()
    if sha(EXE) != exe_sha or sha(model) != model_sha:
        Path(out + ".capture.json").write_text(json.dumps(rec, indent=1) + "\n")
        sys.exit("engine or model changed during the capture - discarded (record marked invalid)")
    rec["valid"] = True
    Path(out + ".capture.json").write_text(json.dumps(rec, indent=1) + "\n")


def decode_steps(names):
    """[(start, end)] index ranges of decode steps: from one embed launch to the next (the last one to the end);
    steps containing prefill kernels dropped."""
    st_ = [i for i, n in enumerate(names) if n.startswith("embed")]
    bounds = list(zip(st_, st_[1:] + [len(names)], strict=True))
    return [(a, b) for a, b in bounds if not any(n.startswith(PREFILL) for n in names[a:b])]


def nsys_step(path):
    db = sqlite3.connect(path)
    rows = db.execute("select k.start, k.end, s.value, k.gridX * k.gridY * k.gridZ, k.blockX * k.blockY * k.blockZ, "
                      "k.registersPerThread from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName = s.id "
                      "order by k.start").fetchall()
    names = [r[2] for r in rows]
    steps = decode_steps(names)
    if len(steps) != WARMUP + PASSES:  # exactly batchprof's steps: anything else is not the protocol
        sys.exit(f"{path}: {len(steps)} decode steps, want {WARMUP} warm-up + {PASSES} timed")
    steps = steps[WARMUP:]
    shape = [[(rows[i][2], rows[i][3], rows[i][4], rows[i][5]) for i in range(a, b)] for a, b in steps]
    if any(x != shape[-1] for x in shape):  # names, grid, block and registers
        sys.exit(f"{path}: decode steps differ in their launch sequence or geometry")
    per = [[(rows[i][1] - rows[i][0]) / 1e3 for i in range(a, b)] for a, b in steps]
    # step wall = embed start to the next step's embed start (host gaps between graphs count); the last timed step has
    # no successor and is left out of the wall median
    starts = [rows[a][0] for a, _ in steps]
    walls = [(n - c) / 1e3 for c, n in zip(starts, starts[1:], strict=False)]
    a, b = steps[-1]
    return {"names": [n for n, *_ in shape[-1]], "us": [st.median(c) for c in zip(*per, strict=True)],
            "grid": [rows[i][3] for i in range(a, b)], "block": [rows[i][4] for i in range(a, b)],
            "regs": [rows[i][5] for i in range(a, b)], "steps": len(steps), "wall_us": st.median(walls)}


def _num(v):
    return float(str(v).replace(",", ""))


def _kname(n):
    """'void (anonymous namespace)::f<T>(args)' -> 'f' (nsys shortName form)."""
    n = n.replace("(anonymous namespace)::", "").replace("<unnamed>::", "").strip()
    n = n[5:] if n.startswith("void ") else n
    return re.split(r"[<(]", n, maxsplit=1)[0].strip().split("::")[-1]


SCALE = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "%": 1, "": 1,
         "nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "second": 1, "ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1,
         "B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9}


def ncu_rows(text, metrics=METRICS):
    """[(kernel name, {metric: value in base units})] in launch order from `ncu --csv --page raw`: the wide layout
    (one row per launch, a units row first) or the long one (Metric Name / Unit / Value rows); unknown units refused."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('"ID"'))
    rd = list(csv.DictReader(lines[start:]))
    want = metrics.split(",")

    def conv(v, u, m):
        if u not in SCALE:
            sys.exit(f"ncu unit for {m} not understood: {u!r}")
        x = _num(v) * SCALE[u]
        if not math.isfinite(x):
            sys.exit(f"ncu: non-finite {m}: {v!r}")
        return x
    if rd and "Metric Name" in rd[0]:
        by = {}
        for r in rd:
            if r["Metric Name"] in want:
                by.setdefault(int(r["ID"]), (_kname(r["Kernel Name"]), {}))[1][r["Metric Name"]] = conv(
                    r["Metric Value"], r["Metric Unit"], r["Metric Name"])
        out = [by[i] for i in sorted(by)]
    else:
        units, body = rd[0], [r for r in rd[1:] if r.get("ID", "").strip().isdigit()]
        out = [(_kname(r["Kernel Name"]), {m: conv(r[m], units[m], m) for m in want}) for r in body]
    for n, m in out:
        if set(m) != set(want):
            sys.exit(f"ncu: launch {n} lacks metrics {set(want) - set(m)}")
    return out


def ncu_step(path):
    rows = ncu_rows(Path(path).read_text())
    names = [n for n, _ in rows]
    steps = decode_steps(names)
    if len(steps) != WARMUP + 1:
        sys.exit(f"{path}: {len(steps)} decode steps in the ncu capture, want {WARMUP} warm-up + 1 timed")
    a, b = steps[-1]
    m = [x for _, x in rows[a:b]]
    return {"names": names[a:b], "bytes": [x["dram__bytes_read.sum"] + x["dram__bytes_write.sum"] for x in m],
            "hit_pct": [x["lts__t_sector_hit_rate.pct"] for x in m], "grid": [int(x["launch__grid_size"]) for x in m]}


def groups(launches):
    g = defaultdict(list)
    for x in launches:
        g[(x["kernel"], x["grid"])].append(x)
    busy = sum(x["us"] for x in launches)
    out = []
    for (k, grid), xs in sorted(g.items(), key=lambda kv: -sum(x["us"] for x in kv[1])):
        tot = sum(x["us"] for x in xs)
        byt = sum(x["dram_bytes"] for x in xs)
        out.append({"kernel": k, "grid": grid, "n": len(xs), "us_each": st.median(x["us"] for x in xs), "us": tot,
                    "pct_busy": 100 * tot / busy, "mb_each": st.median(x["dram_bytes"] for x in xs) / 1e6,
                    "dram_pct": 100 * byt / (tot * 1e-6) / (PEAK_GBS * 1e9),
                    "l2_hit_pct": st.median(x["l2_hit_pct"] for x in xs)})
    return out


def report(out):
    cap = json.loads(Path(out + ".capture.json").read_text())
    if not cap.get("valid") or cap.get("nsys_rc") != 0 or cap.get("ncu_rc") != 0:
        sys.exit("refused: the capture record is not a valid, complete capture")
    ns, nc = nsys_step(out + ".nsys.sqlite"), ncu_step(out + ".ncu.csv")
    if ns["names"] != [n for n in nc["names"]]:
        sys.exit("refused: nsys and ncu decode steps differ in their launch sequence")
    if ns["grid"] != nc["grid"]:
        sys.exit("refused: nsys and ncu grids differ")
    L = [{"i": i, "kernel": ns["names"][i], "us": ns["us"][i], "grid": ns["grid"][i], "block": ns["block"][i],
          "regs": ns["regs"][i], "dram_bytes": nc["bytes"][i], "l2_hit_pct": nc["hit_pct"][i],
          "dram_pct": 100 * nc["bytes"][i] / (ns["us"][i] * 1e-6) / (PEAK_GBS * 1e9)} for i in range(len(ns["names"]))]
    busy = sum(x["us"] for x in L)
    res = {"capture": cap, "steps": ns["steps"], "wall_us": ns["wall_us"], "busy_us": busy,
           "dram_bytes": sum(x["dram_bytes"] for x in L), "groups": groups(L), "launches": L}
    Path(out + ".launches.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{out}: B {cap['B']} ctx {cap['ctx']}: {len(L)} launches/step, wall {ns['wall_us']:.1f} us, GPU-busy "
          f"{busy:.1f} us ({ns['steps']} nsys steps), DRAM {res['dram_bytes'] / 1e6:.1f} MB/step")
    print("| kernel | grid | n | us each | us/step | % busy | MB each | DRAM % | L2 hit % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in res["groups"]:
        print(f"| {r['kernel']} | {r['grid']} | {r['n']} | {r['us_each']:.1f} | {r['us']:.1f} | {r['pct_busy']:.1f} | "
              f"{r['mb_each']:.2f} | {r['dram_pct']:.0f} | {r['l2_hit_pct']:.0f} |")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["capture"] and len(a) in (4, 5):
        capture(a[1], a[2], a[3], *(Path(m) for m in a[4:]))
    elif a[:1] == ["report"] and len(a) == 2:
        report(a[1])
    else:
        sys.exit(__doc__)
