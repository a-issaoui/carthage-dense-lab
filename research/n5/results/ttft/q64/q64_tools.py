"""N5 queue 64 (research/n5/gpu_queue64.sh): the TTFT plan's step 0 trace, its helpers
(research/n5/plans/2026-11-12_ttft_7b_prefill.md, "Step 0: trace first" and "Power and clocks").

  q64_tools.py ids N OUT                      the first N ids of models/wikitext2-test.qwen25.i32 as whitespace text
                                              (CARTHAGE_BATCH_IDS for the dense `prefillprof`)
  q64_tools.py sample CSV MS -- CMD...        nvidia-smi samples SMI_QUERY every MS ms while CMD runs; exit = CMD's rc
  q64_tools.py clocks DB CSV OUT [--session REC [--case I]] [--require C1,C2|C3,...]
                                              per kernel class inside the window (the request's prefill, else the whole
                                              trace): launches, GPU s, nsys GPC / SYS clock, nvidia-smi SM / memory clock,
                                              power, clock-event reasons, and the dp4a / fp32 ceilings at that clock;
                                              exit 1 if a required class lacks launches or either clock sample
  q64_tools.py ncuskip DB PREFIX REC OUT      the last 3 launches of kernel PREFIX* in the request's prefill: their launch
                                              index from process start (ncu --launch-skip), grids, nsys durations
  q64_tools.py ncu CSV OUT --expect SKIP [--roles a,b,c] [--metrics M,...] [--sections S,...]
                                              per profiled launch: grid, duration, clocks, pipes, issue, stalls, occupancy,
                                              DRAM, bank conflicts; exit 1 if the grids are not SKIP's (ncu profiled
                                              other launches than the trace selected), or a listed metric lacks a
                                              number or a listed section its column in any launch
  q64_tools.py ab OUT --expect P:N,... A=REC B=REC B=REC A=REC
                                              a paired TTFT A/B (exactly A B B A): median per arm, per-pair ratio;
                                              exit 1 if a run failed, is marked .disturbed, a TTFT is not finite and
                                              positive, the order is not A B B A, a run did not serve exactly the
                                              --expect requests, or the tokens differ
  q64_tools.py dense LOG OUT SIZES            prefillprof's JSON lines -> OUT; exit 1 unless exactly one line per size
                                              (comma list), each with a finite, positive TTFT and an agreed token
  q64_tools.py settled MARK IDLE -- CMD...     wait (<= 2 x 600 s) for the 1-min load < IDLE + 1, then run CMD in this
                                              process (inside the caller's lock); never quiet: MARK is touched
  q64_tools.py cold OUT BIN K MAX_LEN REQ...  one `session` with no nvidia-smi anywhere (persistence A/B): READY, TTFT
  q64_tools.py pm-ab OUTDIR BIN K MAX_LEN REQ... [--settle-s S]
                                              persistence off / on / on / off (sudo -n systemctl stop|start
                                              nvidia-persistenced), one cold session each; the start state is restored
                                              in a finally; exit 1 if a run failed, tokens differ or the state is not back
  q64_tools.py report R OUT                   every plan prediction beside its measurement, % difference, > 15% flagged;
                                              exit 1 unless every row has a finite, positive measurement
CPU only, except `sample`, `cold` and `pm-ab`, which run under the measuring lock. Tests: tests/test_q64_tools.py.
Labels: [calc] arithmetic from the plan's measured rates and the .cbin header, [estimate] a judgement, [prior] a value
the plan measured earlier (nvidia-smi during queue 63) used as the prediction.
"""
import csv
import hashlib
import json
import math
import re
import signal
import sqlite3
import statistics
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "research/n5/results/g208/q63"))
TOKENS = ROOT / "models/wikitext2-test.qwen25.i32"
M7 = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
M15 = ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"
# the brief's fields plus `timestamp` (the sample's wall clock, to place it on the nsys timeline); the driver's name for
# the reasons is clocks_throttle_reasons.active (tools/bench_stats.py _TELEMETRY uses it)
SMI_QUERY = "timestamp,clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active"
CLASSES = (("qgemm2", re.compile(r"^qgemm2")), ("prefill_flash", re.compile(r"^prefill_flash")),
           ("prefill_attention", re.compile(r"^prefill_attention")), ("rebuild_w4", re.compile(r"^rebuild_w4")),
           ("decode", re.compile(r"^(decode_|gemv|qgemv|bpts_combine|argmax)")))
LANES = {(7, 5): 64}  # fp32 lanes per SM by compute capability (Turing); another GPU adds its row, never a guess
DP4A_OPS = 8  # int ops per lane per clock: 4 MACs
FP32_OPS = 2  # one FMA
S1_REQ = (4096, 16)  # the queue's step-1 request P:N (gpu_queue64.sh P / N; tests/test_q64_tools.py keeps them equal)
PM_REQ = (4096, 8)  # the persistence A/B's request (P:8)
CHUNK_7B = 256  # PREFILL_CHUNK, a constexpr (native/engine_bpts.h:83)
# the plan's measured rates at 13,496 tokens, KV8V, LO 0 (its "Problem, with numbers" table, q63/q5/n_13696.sqlite)
PLAN_T = 13496
PLAN = {"linear_s": 33.5, "pa2_s": 23.0, "qgemm2_s": 26.71, "flash_s": 23.04, "rebuild_s": 5.84, "rebuild_n": 53,
        "pa1_over_pa2": 3.3, "qgemm2_tops": 6.6, "gate_tops": 6.65, "down_tops": 6.73, "pa2_tflops": 1.59,
        "rebuild_gbps": 59.0, "x5_ncu_rebuild_gbps": 145.5, "sm_mhz": 1605.0, "mem_mhz": 6001.0, "power_w": 50.0,
        "nominal_mhz": 1785.0}


def pos(x) -> float | None:
    """The one check every number passes (Codex q64 r1 #3 / #8): a finite, positive int or float, else None."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) and x > 0 else None


def rc_ok(x) -> bool:
    """An exit status of exactly int 0 (r8 #3: False == 0 in Python, and a missing rc is not a success)."""
    return type(x) is int and x == 0


def is_int(x) -> bool:
    return type(x) is int  # r8 #3: never isinstance (a bool is an int)


# --- inputs --------------------------------------------------------------------------------------------------------

def ids(n: int, out: Path, src: Path = TOKENS) -> None:
    a = np.fromfile(src, dtype=np.int32)
    if not 0 < n <= len(a):
        raise SystemExit(f"ids {n}: the token file holds {len(a)}")
    out.write_text(" ".join(map(str, a[:n].tolist())) + "\n")


def header(cbin: Path) -> dict:
    """The .cbin's config and its matmul weights per token (every linear but embed / lm_head: prefill runs the head
    on the last row only), as tools/bpw.py reads it."""
    with open(cbin, "rb") as f:
        if f.read(8) != b"CBIN0001":
            raise SystemExit(f"{cbin}: not a .cbin")
        h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    lin = h["linears"]
    return {"config": h["config"], "weights": sum(v["n"] * v["k"] for k, v in lin.items() if k not in ("embed", "lm_head")),
            "linears": {k: (v["n"], v["k"]) for k, v in lin.items()}}


# --- a quiet host inside the lock -----------------------------------------------------------------------------------

def _load1() -> float:
    return float(open("/proc/loadavg").read().split()[0])


def settled(mark: Path, idle: float, cmd: list[str], load=_load1, sleep=time.sleep, run=None,
            max_wait_s: float = 1200, poll_s: float = 15) -> int:
    """queue_lib's settle (twice, 2 x 600 s), run INSIDE the locked command so no other job can take the GPU between
    the quiet check and the measurement (Codex q64 r7 #1). Waits until the 1-minute load average < idle + 1, then runs
    CMD; a host that never quiets is measured anyway and marked (MARK touched: the A/B verdict fails closed). A stale
    MARK is cleared first. Returns CMD's rc."""
    mark.unlink(missing_ok=True)
    limit, waited = idle + 1, 0.0
    while load() >= limit:
        if waited >= max_wait_s:
            mark.touch()
            print(f"settled: load still >= {limit} after {waited:.0f} s: {mark} marked", file=sys.stderr)
            break
        sleep(poll_s)
        waited += poll_s
    else:
        print(f"settled: load < {limit} after {waited:.0f} s", file=sys.stderr)
    return (run or (lambda c: subprocess.run(c).returncode))(cmd)


# --- the clock sampler ---------------------------------------------------------------------------------------------

def sample(csv_path: Path, ms: int, cmd: list[str], popen=subprocess.Popen, device: str = "0") -> int:
    """Start the sampler on DEVICE (the one nsys profiles: --gpu-metrics-devices=0; r2 #6), run CMD, stop the sampler
    however CMD ends (a timeout's TERM is forwarded to CMD)."""
    with open(csv_path, "w") as f:
        smi = popen(["nvidia-smi", "-i", device, f"--query-gpu={SMI_QUERY}", "--format=csv,noheader,nounits", "-lms",
                     str(ms)],
                    stdout=f, stderr=subprocess.DEVNULL)
        child = None
        try:
            child = popen(cmd)
            for s in (signal.SIGTERM, signal.SIGINT):
                signal.signal(s, lambda sig, _f: child.send_signal(sig))
            rc = child.wait()
            if smi.poll() is not None:  # r1 #4: a sampler that died early leaves no clocks: the step fails
                print(f"sample: nvidia-smi exited early (rc {smi.poll()})", file=sys.stderr)
                return rc or 1
            return rc
        finally:
            smi.terminate()
            try:
                smi.wait(30)
            except subprocess.TimeoutExpired:
                smi.kill()


def smi_rows(text: str) -> list[dict]:
    """nvidia-smi `csv,noheader,nounits` lines -> [{t_ns (epoch, local wall clock), sm, mem, w, reasons}]; a line with
    [N/A] or of another shape is skipped (never guessed)."""
    out = []
    for ln in text.splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) != 5:
            continue
        try:
            t = datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            out.append({"t_ns": int(round(t * 1e9)), "sm": float(f[1]), "mem": float(f[2]), "w": float(f[3]),
                        "reasons": f[4]})
        except ValueError:
            continue
    return out


# --- nsys ----------------------------------------------------------------------------------------------------------

def kclass(name: str) -> str:
    return next((c for c, rx in CLASSES if rx.search(name)), "other")


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("select name from sqlite_master where type='table'")}


def kernels(con) -> list[tuple[int, int, str, str]]:
    """[(start, end, short name, 'XxY[xZ]' grid)] in start order (nsys time, ns from the session start)."""
    rows = con.execute("select k.start, k.end, coalesce(s.value, '<unknown>'), k.gridX, k.gridY, k.gridZ "
                       "from CUPTI_ACTIVITY_KIND_KERNEL k left join StringIds s on s.id = k.shortName "
                       "order by k.start, k.end").fetchall()
    return [(a, b, n, f"{x}x{y}" + (f"x{z}" if z > 1 else "")) for a, b, n, x, y, z in rows]


def gpu_metrics(con) -> dict[str, list[tuple[int, float]]]:
    """{'gpc_mhz' / 'sys_mhz': [(t, MHz)]} from the GPU-metrics tables; missing tables or clock metrics are refused."""
    have = _tables(con)
    need = {"GPU_METRICS", "TARGET_INFO_GPU_METRICS"}
    if need - have:
        raise SystemExit(f"no GPU metrics in the trace (lacks {sorted(need - have)}): was --gpu-metrics-devices set?")
    cols = [r[1] for r in con.execute("PRAGMA table_info(GPU_METRICS)")]
    tcol = next((c for c in ("timestamp", "rawTimestamp", "start") if c in cols), None)
    if tcol is None:
        raise SystemExit(f"GPU_METRICS has no timestamp column: {cols}")
    names = {r[0]: r[1] for r in con.execute("select distinct metricId, metricName from TARGET_INFO_GPU_METRICS")}
    want = {}
    for mid, nm in names.items():
        low = nm.lower()
        if "gpc clock" in low:
            want[mid] = "gpc_mhz"
        elif "sys clock" in low:
            want[mid] = "sys_mhz"
    if "gpc_mhz" not in want.values():
        raise SystemExit(f"no GPC clock metric among {sorted(names.values())}")
    out: dict[str, list[tuple[int, float]]] = {"gpc_mhz": [], "sys_mhz": []}
    q = f"select {tcol}, metricId, value from GPU_METRICS where metricId in ({','.join(map(str, want))}) order by {tcol}"
    for t, mid, v in con.execute(q):
        out[want[mid]].append((int(t), float(v)))
    # DR4 (2026-11-12): nsys labels the clocks [MHz] but stores Hz on this driver; the unit is read from the
    # series' median against the physical range of a GPU clock (50 MHz - 10 GHz), anything else is refused
    for key, s in out.items():
        if not s:
            continue
        m = statistics.median(v for _, v in s)
        if 5e7 <= m <= 1e10:
            out[key] = [(ts, v / 1e6) for ts, v in s]
        elif not 50 <= m <= 1e4:
            raise SystemExit(f"{key.split('_')[0].upper()} clock median {m:g} is neither MHz nor Hz of a GPU clock")
    return out


def session_start(con) -> int:
    if "TARGET_INFO_SESSION_START_TIME" not in _tables(con):
        raise SystemExit("the trace has no TARGET_INFO_SESSION_START_TIME (cannot place wall-clock samples)")
    return int(con.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0])


def gpu_info(con) -> dict:
    r = con.execute("select name, smCount, computeMajor, computeMinor, clockRate, memoryBandwidth "
                    "from TARGET_INFO_GPU").fetchone()
    return {"name": r[0], "sms": int(r[1]), "cc": [int(r[2]), int(r[3])], "clock_rate_hz": int(r[4]),
            "memory_bandwidth_Bps": int(r[5])}


def window(rec: dict | None, case: int, t0: int, ks: list) -> tuple[int, int]:
    """The request's prefill on the nsys clock: [start_ns, start_ns + TTFT] (q63_session's wall clock), else the
    whole trace's kernels."""
    if rec is None:
        return (ks[0][0], ks[-1][1]) if ks else (0, 0)
    c = rec["cases"][case]
    a = int(c["start_ns"]) - t0
    return a, a + int(round(float(c["ttft_s"]) * 1e9))


def timeline(ks: list) -> tuple[list, list[int], list[int]]:
    """Kernels in start order, their starts and the running maximum of their ends (the index class_at searches)."""
    starts, reach, m = [], [], -1
    for k in ks:
        starts.append(k[0])
        m = max(m, k[1])
        reach.append(m)
    return ks, starts, reach


AMBIGUOUS = "<ambiguous>"


def clipped(ks: list, lo: int, hi: int) -> list:
    """The kernels overlapping [lo, hi), each clipped to it (r9 #5, r10 #1): one interval set for both the GPU
    seconds and the sample attribution, so nothing outside the window can be charged or credited."""
    return [(max(a, lo), min(b, hi), n, g) for a, b, n, g in ks if a < hi and b > lo]


def class_at(idx: tuple, t: int) -> str | None:
    """The class running at nsys time t; None if the GPU is idle; AMBIGUOUS if kernels of two classes overlap there
    (r5 #2: such a sample belongs to neither, and is dropped and counted). The search walks back from the last start
    <= t while some earlier kernel can still reach t (the running max of ends), so a long kernel under any number of
    later short ones is found (r2 #7)."""
    import bisect
    ks, starts, reach = idx
    j = bisect.bisect_right(starts, t) - 1
    found = set()
    while j >= 0 and reach[j] > t:
        if ks[j][1] > t:
            found.add(kclass(ks[j][2]))
        j -= 1
    return None if not found else found.pop() if len(found) == 1 else AMBIGUOUS


def _med(x: list[float]) -> float | None:
    return statistics.median(x) if x else None


def clocks(db: Path, smi_text: str, rec: dict | None = None, case: int = 0) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        ks, gm, t0, gpu = kernels(con), gpu_metrics(con), session_start(con), gpu_info(con)
    finally:
        con.close()
    lo, hi = window(rec, case, t0, ks)
    inw = clipped(ks, lo, hi)
    idx = timeline(inw)
    per: dict[str, dict] = {}
    for a, b, n, _g in inw:
        p = per.setdefault(kclass(n), {"launches": 0, "gpu_s": 0.0, "gpc": [], "sys": [], "sm": [], "mem": [], "w": [],
                                       "reasons": {}})
        p["launches"] += 1
        p["gpu_s"] += (b - a) / 1e9  # already clipped to the window
    amb = {"nsys": 0, "smi": 0}
    for key, src in (("gpc", "gpc_mhz"), ("sys", "sys_mhz")):
        for t, v in gm[src]:
            c = class_at(idx, t) if lo <= t < hi else None
            if c == AMBIGUOUS:
                amb["nsys"] += key == "gpc"
            elif c:
                per[c][key].append(v)
    smi = [r for r in smi_rows(smi_text) if lo <= r["t_ns"] - t0 < hi]
    for r in smi:
        c = class_at(idx, r["t_ns"] - t0)
        if c == AMBIGUOUS:
            amb["smi"] += 1
        elif c:
            p = per[c]
            p["sm"].append(r["sm"])
            p["mem"].append(r["mem"])
            p["w"].append(r["w"])
            p["reasons"][r["reasons"]] = p["reasons"].get(r["reasons"], 0) + 1
    lanes = LANES.get(tuple(gpu["cc"]))
    busy = sum(p["gpu_s"] for p in per.values())
    out = {"gpu": gpu, "window_s": (hi - lo) / 1e9, "busy_s": busy, "smi_samples": len(smi), "ambiguous": amb,
           "classes": {}}
    for c, p in sorted(per.items(), key=lambda kv: -kv[1]["gpu_s"]):
        f = _med(p["gpc"]) or _med(p["sm"])
        out["classes"][c] = {
            "launches": p["launches"], "gpu_s": round(p["gpu_s"], 4), "share": round(p["gpu_s"] / busy, 4) if busy else None,
            "nsys_samples": len(p["gpc"]), "gpc_mhz_median": _med(p["gpc"]),
            "gpc_mhz_mean": statistics.fmean(p["gpc"]) if p["gpc"] else None, "sys_mhz_median": _med(p["sys"]),
            "smi_samples": len(p["sm"]), "smi_sm_mhz_median": _med(p["sm"]), "smi_mem_mhz_median": _med(p["mem"]),
            "smi_power_w_median": _med(p["w"]), "smi_reasons": p["reasons"],
            "dp4a_ceiling_tops": gpu["sms"] * lanes * DP4A_OPS * f * 1e6 / 1e12 if f and lanes else None,
            "fp32_ceiling_tflops": gpu["sms"] * lanes * FP32_OPS * f * 1e6 / 1e12 if f and lanes else None}
    return out


def clocks_ok(rec: dict, need: list[str]) -> tuple[bool, list[str]]:
    """Each required class ('a|b' = either) has launches, at least one nsys GPC-clock sample and at least one
    nvidia-smi sample, counted over the class, not per launch (r2 #5: a sampler that printed only [N/A] must not
    pass as a clock trace; r5 #4: per-launch coverage was declined, the requirement is per class)."""
    why = []
    rule = "(>= 1 nsys and >= 1 nvidia-smi sample per class)"
    for alt in need:
        cs = [c for c in (rec["classes"].get(x) for x in alt.split("|")) if c and c["launches"]]
        if not cs:
            why.append(f"{alt}: no launch in the window {rule}")
        elif not any(c["nsys_samples"] and c["smi_samples"] for c in cs):
            kind = "nsys GPC-clock" if not any(c["nsys_samples"] for c in cs) else "nvidia-smi clock"
            why.append(f"{alt}: no {kind} sample in this class {rule}")
    return not why, why


def ncuskip(db: Path, prefix: str, rec: dict, case: int = 0, count: int = 3) -> dict:
    """The last COUNT launches of PREFIX* inside the request's prefill: ncu counts the launches matching its kernel
    filter from process start, so the skip is their index among ALL of this kernel's launches (load included)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        ks, t0 = kernels(con), session_start(con)
    finally:
        con.close()
    lo, hi = window(rec, case, t0, ks)
    mine = [k for k in ks if k[2].startswith(prefix)]
    idx = [i for i, k in enumerate(mine) if lo <= k[0] < hi]
    if len(idx) < count:
        raise SystemExit(f"{prefix}: {len(idx)} launches in the prefill window, {count} needed")
    sel = idx[-count:]
    return {"kernel": prefix, "skip": sel[0], "count": count, "launches_total": len(mine), "in_prefill": len(idx),
            "grids": [mine[i][3] for i in sel], "nsys_us": [(mine[i][1] - mine[i][0]) / 1e3 for i in sel]}


# --- ncu -----------------------------------------------------------------------------------------------------------

FREQ = {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "cycle/second": 1, "cycle/msecond": 1e3, "cycle/usecond": 1e6,
        "cycle/nsecond": 1e9}
TIME = {"nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "second": 1, "ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1}
BYTES = {"byte": 1, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9, "b": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9}


def _val(v: str, unit: str) -> float | None:
    s = str(v).replace(",", "").strip()
    try:
        x = float(s)
    except ValueError:
        return None
    u = unit.strip().lower()
    for table in (FREQ, TIME, BYTES):
        if u in table:
            return x * table[u]
    return x  # %, inst, warp, ratio, register/thread, ...: as printed


def ncu_table(text: str) -> list[dict]:
    """`ncu --csv --page raw` -> one {column: (value, unit)} per launch, in launch order (wide or long layout)."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith('"ID"')), None)
    if start is None:
        raise SystemExit("ncu CSV: no header row (\"ID\", ...)")
    rd = list(csv.DictReader(lines[start:]))
    if rd and "Metric Name" in rd[0]:
        by: dict[int, dict] = {}
        for r in rd:
            d = by.setdefault(int(r["ID"]), {k: (r[k], "") for k in ("ID", "Kernel Name", "Grid Size", "Block Size")
                                             if k in r})
            d[r["Metric Name"]] = (r["Metric Value"], r.get("Metric Unit", ""))
        return [by[i] for i in sorted(by)]
    units, body = rd[0], [r for r in rd[1:] if str(r.get("ID", "")).strip().isdigit()]
    return [{k: (v, units.get(k) or "") for k, v in r.items() if k is not None} for r in body]


def _grid(row: dict) -> str | None:
    g = row.get("Grid Size", ("", ""))[0]
    n = [int(x) for x in re.findall(r"\d+", g)]
    if len(n) != 3:
        return None
    return f"{n[0]}x{n[1]}" + (f"x{n[2]}" if n[2] > 1 else "")


STALL = re.compile(r"issue_stalled_([a-z0-9_]+?)_per_(?:issue|warp)_active\.(?:ratio|pct)$")


def ncu_launch(row: dict) -> dict:
    def g(m):
        v = row.get(m)
        return _val(*v) if v else None
    dur = g("gpu__time_duration.sum")
    if dur is None:
        raise SystemExit(f"ncu launch {row.get('ID')}: no gpu__time_duration.sum")
    rd, wr = g("dram__bytes_read.sum"), g("dram__bytes_write.sum")
    stalls = sorted(((STALL.search(k).group(1), _val(*v)) for k, v in row.items()
                     if k and STALL.search(k) and _val(*v) is not None), key=lambda kv: -kv[1])
    sm, dr = g("sm__cycles_elapsed.avg.per_second"), g("dram__cycles_elapsed.avg.per_second")
    pipes = {p: g(f"sm__inst_executed_pipe_{p}.sum") for p in ("alu", "fma", "fp16", "lsu")}
    inst = g("sm__inst_executed.sum")
    op = row.get("sass__inst_executed_per_opcode")
    return {"id": int(row["ID"][0]), "kernel": row.get("Kernel Name", ("", ""))[0], "grid": _grid(row),
            "dur_us": dur * 1e6, "sm_mhz": sm / 1e6 if sm else None, "dram_mhz": dr / 1e6 if dr else None,
            "issue_active_pct": g("smsp__issue_active.avg.pct_of_peak_sustained_active"),
            "warps_active_pct": g("sm__warps_active.avg.pct_of_peak_sustained_active"),
            "dram_pct": g("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
            "dram_bytes": (rd or 0) + (wr or 0) if rd is not None or wr is not None else None,
            "dram_gbps": ((rd or 0) + (wr or 0)) / dur / 1e9 if rd is not None or wr is not None else None,
            "pipes": pipes, "inst": inst,
            "pipe_share": {p: v / inst for p, v in pipes.items() if v is not None and inst} if inst else {},
            "bank_conflicts": {"ld": g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"),
                               "st": g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum")},
            "regs": g("launch__registers_per_thread"), "stalls_top": stalls[:5],
            "opcodes": op[0][:2000] if op else None}


# a column each requested section must produce (r4 #2); DR6 confirms the names on this ncu before the queue runs
SECTION_COLS = {"WarpStateStats": STALL, "Occupancy": re.compile(r"^launch__occupancy_limit_"),
                "InstructionStats": re.compile(r"^sass__inst_executed_per_opcode")}


def ncu_missing(rows: list[dict], metrics: list[str], sections: list[str]) -> list[str]:
    """Every configured metric with a number in every launch, and a column of every requested section (r4 #2)."""
    miss = [m for m in metrics if not rows or any(m not in r or _val(*r[m]) is None for r in rows)]
    for sec in sections:
        rx = SECTION_COLS.get(sec)
        if rx is None or not rows or not all(any(k and rx.search(k) and str(v[0]).strip() for k, v in r.items())
                                             for r in rows):
            miss.append(sec)
    return miss


def ncu_summary(text: str, expect: dict, roles: list[str] | None = None, metrics: list[str] | None = None,
                sections: list[str] | None = None) -> tuple[dict, bool]:
    table = ncu_table(text)
    ls = [ncu_launch(r) for r in table]
    grids = [x["grid"] for x in ls]
    missing = ncu_missing(table, metrics or [], sections or [])
    ok = grids == expect["grids"] and not missing
    for i, x in enumerate(ls):
        x["role"] = roles[i] if roles and i < len(roles) else None
        x["nsys_us"] = expect["nsys_us"][i] if i < len(expect["nsys_us"]) else None
    return {"kernel": expect["kernel"], "skip": expect["skip"], "grids": grids, "expected_grids": expect["grids"],
            "grids_match": grids == expect["grids"], "missing": missing, "launches": ls}, ok


def dense(log: str, sizes: list[int]) -> tuple[dict, bool]:
    """prefillprof's `{"S": ...}` lines: exactly one per expected size, each with a pos() TTFT and an agreed greedy
    token (first_token >= 0; -2 = the repetitions disagreed) (r1 #6). Unreadable or non-finite lines are dropped."""
    rows = []
    for ln in log.splitlines():
        if ln.startswith('{"S"'):
            try:
                rows.append(json.loads(ln, parse_constant=_strict))
            except ValueError:
                continue
    got = [x.get("S") for x in rows]
    return {"prefillprof": rows, "sizes_expected": sizes, "sizes_got": got}, dense_rows_ok(rows, sizes)


def dense_rows_ok(rows: list, sizes: list[int]) -> bool:
    """Exactly one row per size; each a pos() TTFT and an int first token >= 0 (r1 #6, r8 #3)."""
    return (isinstance(rows, list) and all(isinstance(x, dict) for x in rows)
            and all(is_int(x.get("S")) for x in rows) and sorted(x["S"] for x in rows) == sorted(sizes)
            and all(pos(x.get("ttft_ms_median")) and is_int(x.get("first_token")) and x["first_token"] >= 0
                    for x in rows))


# --- A/B -----------------------------------------------------------------------------------------------------------

def _ttft(rec: dict) -> float | None:
    """The median TTFT of a record's requests; None if there is none or any one fails pos() (r1 #8)."""
    v = [pos(c.get("ttft_s")) for c in rec.get("cases", [])]
    return statistics.median(v) if v and None not in v else None


def ab(runs: list[tuple[str, Path]], expect: list[tuple[int, int]] | None = None) -> tuple[dict, bool]:
    """Runs in their order (A B B A): per arm the median TTFT of each run, then the pair ratios (second arm / first)
    of runs (1, 2) and (4, 3); the tokens of every request must equal across all runs (a byte_identical lever)."""
    recs = [(arm, p, json.loads(p.read_text()) if p.exists() else {}) for arm, p in runs]
    arms = list(dict.fromkeys(a for a, _ in runs))
    labels = [a for a, _ in runs]
    abba = len(arms) == 2 and labels == [arms[0], arms[1], arms[1], arms[0]]  # r1 #7: exactly A B B A, A != B
    bad = [str(p) for _a, p, r in recs if not rc_ok(r.get("rc"))]
    shape = [[(c.get("prompt_tokens"), c.get("n_tokens")) for c in r.get("cases", [])] for _a, _p, r in recs]
    cases_ok = expect is None or all(  # r8 #1: every run served exactly the expected requests (ints)
        len(sh) == len(expect) and all(is_int(a) and is_int(b) and (a, b) == e for (a, b), e in zip(sh, expect,
                                                                                                    strict=False))
        for sh in shape)
    dist = [str(p) for _a, p, _r in recs if Path(f"{p}.disturbed").exists()]
    hashes = [[c.get("tokens_sha256") for c in r.get("cases", [])] for _a, _p, r in recs]
    have = all(h and all(isinstance(x, str) and x for x in h) for h in hashes)  # r2 #4: no hash, no comparison
    toks = {json.dumps(h) for h in hashes}
    exact = have and len(toks) == 1 and not bad
    per = {a: [_ttft(r) for x, _p, r in recs if x == a] for a in arms}
    pairs = []
    if len(arms) == 2:
        a0 = arms[0]
        t = [(x, _ttft(r)) for x, _p, r in recs]
        for i in range(0, len(t) - 1, 2):
            (xa, ta), (xb, tb) = t[i], t[i + 1]
            if ta and tb and xa != xb:
                pairs.append(tb / ta if xa == a0 else ta / tb)  # always arms[1] / arms[0]
    out = {"arms": arms, "order": labels, "abba": abba, "cases_ok": cases_ok, "expect": expect, "ttft_s": per, "ttft_median_s": {a: _med([x for x in v if x is not None]) for a, v in per.items()},
           "ratio_pairs": pairs, "ratio_median": _med(pairs), "ratio_is": f"{arms[-1]} / {arms[0]}",
           "tokens_identical": have and len(toks) == 1, "token_hashes_present": have, "failed": bad, "disturbed": dist,
           "loadavg_start": [r.get("loadavg_start") for _a, _p, r in recs]}
    finite = all(x is not None for v in per.values() for x in v)
    return out, exact and not dist and abba and finite and cases_ok


# --- cold start (no nvidia-smi) and the persistence A/B ------------------------------------------------------------

def cold(out: Path, binary: Path, k: int, max_len: int, reqs: list[str], popen=subprocess.Popen) -> dict:
    """One `session`: Popen -> READY (load_s) and each request's TTFT; nothing here opens the GPU besides the engine
    (q63_session's nvidia-smi samplers would keep the driver initialised and hide a persistence effect)."""
    import os

    import q63_session as qs
    rq = [qs.parse_req(r) for r in reqs]
    for p, n in rq:
        if p + n + 16 > max_len:
            raise SystemExit(f"request {p}:{n} does not fit max_len {max_len} (PROMPT + N + 16)")
    tok = np.fromfile(qs.TOKENS, dtype=np.int32)
    rec = {"binary": str(binary), "K": k, "max_len": max_len, "reqs": reqs, "cases": [], "rc": None,
           "env": {e: v for e, v in sorted(os.environ.items()) if e.startswith(("CARTHAGE_", "OMP_", "CUDA_"))},
           "loadavg_start": open("/proc/loadavg").read().split()[:3]}
    errf = out.with_suffix(".stderr")  # r5 #1: a file, never an undrained PIPE (a chatty engine would block)
    ef = open(errf, "w")
    t0 = time.time()
    p = popen([str(binary), "session", str(qs.MODEL), str(k), str(max_len)], stdin=subprocess.PIPE,
              stdout=subprocess.PIPE, stderr=ef, text=True, cwd=ROOT)
    try:
        if p.stdout.readline().strip() != "READY":
            ef.flush()
            rec["error"] = f"session failed to start: {errf.read_text(errors='replace')[-2000:]}"
            raise SystemExit(rec["error"])
        rec["load_s"] = round(time.time() - t0, 3)
        for n_prompt, n in rq:
            p.stdin.write(f"G {n} " + " ".join(map(str, tok[:n_prompt].tolist())) + "\n")
            p.stdin.flush()
            r = json.loads(p.stdout.readline())
            if len(r.get("tok", [])) != n:  # r4 #3: a short reply is a failed run, never a comparable token hash
                rec["error"] = f"request {n_prompt}:{n} returned {len(r.get('tok', []))} tokens, not {n} tokens"
                raise SystemExit(rec["error"])
            rec["cases"].append({"prompt_tokens": n_prompt, "n_tokens": len(r["tok"]), "ttft_s": round(r["t"][0], 4),
                                 "tokens_sha256": hashlib.sha256(json.dumps(r["tok"]).encode()).hexdigest()})
    finally:
        if p.poll() is None:
            p.stdin.close()
            try:
                p.wait(120)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(30)
        rec["rc"] = (p.returncode or 1) if rec.get("error") else p.returncode
        ef.close()
        rec["stderr_file"] = str(errf)
        out.write_text(json.dumps(rec, indent=1, allow_nan=False) + "\n")
    return rec


PM_UNIT = "nvidia-persistenced"
PM_ORDER = (("off", False), ("on", True), ("on", True), ("off", False))  # A B B A, A = the installed default (off)


PM_TIMEOUT_S = 60  # a wedged systemctl / sudo must not hang the A/B or its restore (the safety pass)


def pm_state(run=subprocess.run) -> str:
    return run(["systemctl", "is-active", PM_UNIT], capture_output=True, text=True,
               timeout=PM_TIMEOUT_S).stdout.strip() or "unknown"


def pm_set(on: bool, run=subprocess.run) -> None:
    run(["sudo", "-n", "systemctl", "start" if on else "stop", PM_UNIT], check=True, capture_output=True, text=True,
        timeout=PM_TIMEOUT_S)


def pm_ab(outdir: Path, binary: Path, k: int, max_len: int, reqs: list[str], settle_s: float = 20.0,
          run=subprocess.run, cold_fn=cold, sleep=time.sleep) -> tuple[dict, bool]:
    """Persistence off / on / on / off, one cold session each after SETTLE_S idle seconds (the driver tears the GPU
    state down only once its last client has gone; settle_s is that wait, [estimate], recorded). The start state is
    restored in a finally, then re-read: a state not back fails the step."""
    if run(["systemctl", "cat", PM_UNIT], capture_output=True, text=True, timeout=PM_TIMEOUT_S).returncode != 0:
        raise SystemExit(f"{PM_UNIT}: no such unit")
    orig = pm_state(run)
    if orig not in ("active", "inactive"):  # r1 #9: refuse before any change; a restore could not return to it
        raise SystemExit(f"{PM_UNIT} is {orig!r}, not active or inactive: refused before any change")
    rows = []
    try:
        for i, (arm, on) in enumerate(PM_ORDER, 1):
            pm_set(on, run)
            got = pm_state(run)
            sleep(settle_s)
            before = pm_state(run)  # r6 #2: the state the engine actually starts under, and keeps until it exits
            r = cold_fn(outdir / f"pm_{i}_{arm}.json", binary, k, max_len, reqs)
            after = pm_state(run)
            rows.append({"run": i, "arm": arm, "state": got, "state_before": before, "state_after": after,
                         "rc": r.get("rc"), "load_s": pos(r.get("load_s")),
                         "ttft_s": _ttft(r), "tokens": [c.get("tokens_sha256") for c in r.get("cases", [])],
                         "requests": [[c.get("prompt_tokens"), c.get("n_tokens")] for c in r.get("cases", [])]})
    finally:
        try:
            pm_set(orig == "active", run)
        finally:
            back = pm_state(run)
    med = {a: {"load_s": _med([r["load_s"] for r in rows if r["arm"] == a and r["load_s"] is not None]),
               "ttft_s": _med([r["ttft_s"] for r in rows if r["arm"] == a and r["ttft_s"] is not None])}
           for a in ("off", "on")}
    states_ok = all(r[k] == ("active" if r["arm"] == "on" else "inactive")
                    for r in rows for k in ("state", "state_before", "state_after"))
    have = all(r["tokens"] and all(isinstance(x, str) and x for x in r["tokens"]) for r in rows)  # r2 #4
    exact = (have and len({json.dumps(r["tokens"]) for r in rows}) == 1 and all(rc_ok(r["rc"]) for r in rows)
             and all(len(r["tokens"]) == len(reqs) for r in rows))  # one case per request (self-scan)
    finite = all(r["load_s"] is not None and r["ttft_s"] is not None for r in rows)  # r1 #8
    rec = {"original": orig, "restored": back, "restored_ok": back == orig, "settle_s": settle_s, "runs": rows,
           "median": med, "states_ok": states_ok, "tokens_identical": exact,
           "ready_on_over_off": (med["on"]["load_s"] / med["off"]["load_s"])
           if med["on"]["load_s"] and med["off"]["load_s"] else None,
           "ttft_on_over_off": (med["on"]["ttft_s"] / med["off"]["ttft_s"])
           if med["on"]["ttft_s"] and med["off"]["ttft_s"] else None}
    rec["finite"] = finite
    return rec, back == orig and exact and finite and states_ok and len(rows) == len(PM_ORDER)


# --- the predictions vs the measurements ---------------------------------------------------------------------------

def predictions_7b(t: int, h: dict) -> dict:
    """[calc] the plan's per-token / T^2 model scaled from 13,496 to T tokens (KV8V, LO 0) and per-launch costs."""
    f, f2 = t / PLAN_T, (t / PLAN_T) ** 2
    c = h["config"]
    chunks = math.ceil(t / CHUNK_7B)
    attn_flop = 2 * c["heads"] * c["head_dim"] * c["layers"] * t * t  # QK^T + PV, causal, 2 FLOP per MAC
    gate_n, gate_k = h["linears"]["layers.0.gate"]
    down_n, down_k = h["linears"]["layers.0.down"]
    last = (chunks - 1) * CHUNK_7B  # the last chunk's first row; its rows see keys up to their own position
    rows = min(CHUNK_7B, t - last)
    keys = rows * last + rows * (rows + 1) // 2
    return {"ttft_kv8v_s": PLAN["linear_s"] * f + PLAN["pa2_s"] * f2,
            "ttft_fp16_s": PLAN["linear_s"] * f + PLAN["pa1_over_pa2"] * PLAN["pa2_s"] * f2,
            "qgemm2_s": PLAN["qgemm2_s"] * f, "flash_s": PLAN["flash_s"] * f2,
            "rebuild_s": PLAN["rebuild_s"] * chunks / PLAN["rebuild_n"],
            "pa1_s": PLAN["pa1_over_pa2"] * PLAN["flash_s"] * f2,
            "int_ops": 2 * h["weights"] * t, "attn_flop": attn_flop, "chunks": chunks,
            "rebuild_bytes": chunks * h["weights"],  # 1 B per weight per rebuild (the plan's table)
            "gate_ms": 2 * CHUNK_7B * gate_n * gate_k / (PLAN["gate_tops"] * 1e12) * 1e3,
            "down_ms": 2 * CHUNK_7B * down_n * down_k / (PLAN["down_tops"] * 1e12) * 1e3,
            "gate_bytes": gate_n * gate_k, "down_bytes": down_n * down_k,
            "flash_late_ms": 4 * c["heads"] * c["head_dim"] * keys / (PLAN["pa2_tflops"] * 1e12) * 1e3}


def predictions_dense(t: int, h: dict) -> float:
    """[calc] TTFT of a dense model at T: matmuls at the 7B's measured qgemm2 rate + PA2 attention at its rate."""
    c = h["config"]
    return (2 * h["weights"] * t / (PLAN["qgemm2_tops"] * 1e12)
            + 2 * c["heads"] * c["head_dim"] * c["layers"] * t * t / (PLAN["pa2_tflops"] * 1e12))


def row(name: str, pred, meas, unit: str, label: str, source: str) -> dict:
    """One report row; both numbers pass pos() (r1 #3): a non-finite or non-positive one is None (unmeasured)."""
    pred, meas = pos(pred), pos(meas)
    d = (meas - pred) / pred * 100 if pred is not None and meas is not None else None
    return {"quantity": name, "predicted": pred, "measured": meas, "unit": unit, "label": label,
            "diff_pct": round(d, 1) if d is not None else None,
            "miss_15pct": bool(d is not None and abs(d) > 15), "source": source}


def _strict(c: str):
    raise ValueError(f"non-finite {c} in a result file")


def _load(p: Path):
    """A result file, or None; NaN / Infinity make it unreadable (r1 #3: strict JSON in and out)."""
    try:
        return json.loads(p.read_text(), parse_constant=_strict)
    except (OSError, ValueError):
        return None


def _cls(ck, c, key):
    return ((ck or {}).get("classes", {}).get(c) or {}).get(key)


def _first(ncu, role):
    for x in (ncu or {}).get("launches", []):
        if x.get("role") == role:
            return x
    return None


def _flags(rec, keys, empty=()) -> list[str]:
    """The pass flags a stored verdict must carry (each exactly True) and the lists that must be exactly []."""
    if not isinstance(rec, dict):
        return ["missing or unreadable"]
    return ([f"{k} is {rec.get(k)!r}, not true" for k in keys if rec.get(k) is not True]
            + [f"{k} is {rec.get(k)!r}, not []" for k in empty if rec.get(k) != [] or not isinstance(rec.get(k), list)])


def input_problems(r: Path) -> list[str]:
    """Every stored verdict the report reads, re-checked here (r8 #2 and the self-scan): the report is the last
    gate, and a cached file is read without its producer's exit status, so each input's own pass condition (rc,
    shape, flags, empty missing-lists) must hold again. Any problem makes the report incomplete."""
    out = []

    def add(name, probs):
        out.extend(f"{name}: {x}" for x in probs)
    prompts = []
    for kv in ("kv8v", "fp16"):
        rec = _load(r / f"s1/{kv}.json")
        if not isinstance(rec, dict):
            add(f"s1/{kv}.json", ["missing or unreadable"])
        else:
            cs = rec.get("cases")
            add(f"s1/{kv}.json", ([] if rc_ok(rec.get("rc")) else [f"rc is {rec.get('rc')!r}, not 0"])
                + ([] if isinstance(cs, list) and len(cs) == 1 and isinstance(cs[0], dict)
                   and is_int(cs[0].get("prompt_tokens")) and is_int(cs[0].get("n_tokens"))
                   and (cs[0]["prompt_tokens"], cs[0]["n_tokens"]) == S1_REQ
                   else [f"not exactly one {S1_REQ[0]}:{S1_REQ[1]} request (the queue's step-1 shape, r9 #2)"]))
            if isinstance(cs, list) and cs and isinstance(cs[0], dict):
                prompts.append(cs[0].get("prompt_tokens"))
        add(f"s1/{kv}_clocks.json", _flags(_load(r / f"s1/{kv}_clocks.json"), (), ("missing",)))
    if len(prompts) == 2 and prompts[0] != prompts[1]:
        add("s1/fp16.json", [f"prompt {prompts[1]} is not kv8v's {prompts[0]}"])
    add("s2/dense_clocks.json", _flags(_load(r / "s2/dense_clocks.json"), (), ("missing",)))
    d = _load(r / "s2/dense.json")
    if not (isinstance(d, dict) and dense_rows_ok(d.get("prefillprof"), [4096, 13500])):
        add("s2/dense.json", ["not exactly one valid row each for 4,096 and 13,500"])
    for kk in ("qgemm2", "flash", "rebuild"):
        for cc in ("none", "locked"):
            add(f"s3/{kk}_{cc}.json", _flags(_load(r / f"s3/{kk}_{cc}.json"), ("grids_match",), ("missing",)))
    add("s4/ab.json", _flags(_load(r / "s4/ab.json"), ("abba", "tokens_identical", "cases_ok"), ("failed", "disturbed")))
    pm = _load(r / "s5/pm.json")
    add("s5/pm.json", _flags(pm, ("tokens_identical", "states_ok", "restored_ok", "finite")))
    runs = pm.get("runs") if isinstance(pm, dict) else None
    if not (isinstance(runs, list) and all(isinstance(x, dict) for x in runs)
            and [x.get("arm") for x in runs] == [a for a, _ in PM_ORDER]):  # r9 #3
        add("s5/pm.json", ["runs are not exactly " + ",".join(a for a, _ in PM_ORDER)])
    elif not all(isinstance(x.get("requests"), list) and len(x["requests"]) == 1
                 and isinstance(x["requests"][0], list) and len(x["requests"][0]) == 2
                 and all(is_int(v) for v in x["requests"][0]) and tuple(x["requests"][0]) == PM_REQ for x in runs):
        add("s5/pm.json", [f"a run did not serve exactly one {PM_REQ[0]}:{PM_REQ[1]} request (PM_REQ, r10 #2)"])
    return out


def report(r: Path, h7: dict | None = None, h15: dict | None = None) -> dict:
    h7 = h7 or header(M7)
    rows = []
    s1 = {kv: (_load(r / f"s1/{kv}.json"), _load(r / f"s1/{kv}_clocks.json")) for kv in ("kv8v", "fp16")}
    kvr = s1["kv8v"][0] or {}
    t = int(kvr["cases"][0]["prompt_tokens"]) if kvr.get("cases") else 4096
    p = predictions_7b(t, h7)
    src = "plan 'Problem, with numbers' (13,496 tokens) scaled by T / T^2"
    for kv, key in (("kv8v", "ttft_kv8v_s"), ("fp16", "ttft_fp16_s")):
        rec = s1[kv][0]
        rows.append(row(f"7B TTFT {kv} at {t}", p[key], _ttft(rec) if rec else None, "s", "calc", src))
    ck, ckf = s1["kv8v"][1], s1["fp16"][1]
    for c, key in (("qgemm2", "qgemm2_s"), ("prefill_flash", "flash_s"), ("rebuild_w4", "rebuild_s")):
        rows.append(row(f"7B kv8v {c} GPU s", p[key], _cls(ck, c, "gpu_s"), "s", "calc", src))
    rows.append(row("7B fp16 PA1 (prefill_attention) GPU s", p["pa1_s"], _cls(ckf, "prefill_attention", "gpu_s"), "s",
                    "calc", "plan F3: PA1 = 3.3 x PA2"))
    for c in ("qgemm2", "prefill_flash", "rebuild_w4"):
        rows.append(row(f"7B kv8v SM clock in {c}", PLAN["sm_mhz"], _cls(ck, c, "gpc_mhz_median"), "MHz", "prior",
                        "plan power section: 1,590-1,620 MHz under the 50 W SW power cap (nvidia-smi, queue 63)"))
        rows.append(row(f"7B kv8v memory clock in {c}", PLAN["mem_mhz"], _cls(ck, c, "smi_mem_mhz_median"), "MHz",
                        "prior", "plan: memory 6,001 MHz max"))
        rows.append(row(f"7B kv8v power in {c}", PLAN["power_w"], _cls(ck, c, "smi_power_w_median"), "W", "prior",
                        "plan: 49.6-51.4 W in GPU bursts (50 W cap)"))
    rows.append(row("dp4a ceiling at the qgemm2 clock", 12.8 * PLAN["sm_mhz"] / PLAN["nominal_mhz"],
                    _cls(ck, "qgemm2", "dp4a_ceiling_tops"), "TOPS", "calc", "plan: ~11.5 TOPS under the cap"))
    rows.append(row("fp32 ceiling at the prefill_flash clock", 3.2 * PLAN["sm_mhz"] / PLAN["nominal_mhz"],
                    _cls(ck, "prefill_flash", "fp32_ceiling_tflops"), "TFLOP/s", "calc", "plan: ~2.9 TFLOP/s"))
    q, fl, rb = (_cls(ck, c, "gpu_s") for c in ("qgemm2", "prefill_flash", "rebuild_w4"))
    rows.append(row("qgemm2 rate", PLAN["qgemm2_tops"], p["int_ops"] / q / 1e12 if q else None, "TOPS", "calc",
                    "plan: 52% of 12.8 TOPS nominal"))
    rows.append(row("prefill_flash (PA2) rate", PLAN["pa2_tflops"], p["attn_flop"] / fl / 1e12 if fl else None,
                    "TFLOP/s", "calc", "plan: 50% of 3.2 TFLOP/s"))
    rows.append(row("rebuild_w4 bandwidth (nsys)", PLAN["rebuild_gbps"], p["rebuild_bytes"] / rb / 1e9 if rb else None,
                    "GB/s", "calc", "plan F1: 59 GB/s in q63's nsys"))
    out = _load(r / "s2/dense.json") or {}
    h15 = h15 or (header(M15) if M15.exists() else None)
    for s in (4096, 13500):
        m = next((x for x in out.get("prefillprof", []) if x.get("S") == s), None)
        rows.append(row(f"1.5B dense TTFT at {s}", predictions_dense(s, h15) if h15 else None,
                        m["ttft_ms_median"] / 1e3 if m else None, "s", "calc",
                        "matmuls at the 7B's 6.6 TOPS + PA2 at 1.59 TFLOP/s, the 1.5B's header"))
    no_nsys: list[str] = []
    for kk, roles in (("qgemm2", (("gate", "gate_ms"), ("down", "down_ms"))), ("rebuild", ()), ("flash", ())):
        nn, lk = _load(r / f"s3/{kk}_none.json"), _load(r / f"s3/{kk}_locked.json")
        for role, key in roles:
            for cc, n in (("none", nn), ("locked", lk)):
                x = _first(n, role)
                rows.append(row(f"ncu qgemm2 {role} ({cc}) duration", p[key], x["dur_us"] / 1e3 if x else None, "ms",
                                "calc", "plan class rate (gate/up 6.65, q+o+down 6.73 TOPS) x the header shape"))
        if kk == "flash":
            for cc, n in (("none", nn), ("locked", lk)):
                ls = (n or {}).get("launches", [])
                rows.append(row(f"ncu prefill_flash late chunk ({cc}) duration", p["flash_late_ms"],
                                _med([x["dur_us"] / 1e3 for x in ls]), "ms", "calc",
                                "the last chunk's causal FLOP at the plan's 1.59 TFLOP/s"))
        if kk == "rebuild":
            for cc, n in (("none", nn), ("locked", lk)):
                for role, b in (("gate", p["gate_bytes"]), ("down", p["down_bytes"])):
                    x = _first(n, role)
                    rows.append(row(f"ncu rebuild_w4 {role} ({cc}) GB/s", PLAN["x5_ncu_rebuild_gbps"],
                                    b / (x["dur_us"] * 1e-6) / 1e9 if x else None, "GB/s",
                                    "estimate" if cc == "none" else "prior",
                                    "x5's ncu 143-148 GB/s (locked); none: the same if F1 is DMA contention, "
                                    "not the clock (1 B per weight)"))
        for cc, n in (("none", nn), ("locked", lk)):  # ncu vs the nsys durations of the same launches
            for x in (n or {}).get("launches", []):
                if pos(x.get("nsys_us")) is None:  # r6 #3: a launch with no nsys duration leaves the report incomplete
                    no_nsys.append(f"{kk} {cc} launch {x.get('id')}")
                else:
                    rows.append(row(f"ncu {kk} launch {x['id']} {x.get('role') or ''} ({cc}) vs its nsys duration",
                                    x["nsys_us"], x["dur_us"], "us", "estimate",
                                    "the same launch in step 1's trace (capped clocks, PF-OV DMA alongside)"))
    a = _load(r / "s4/ab.json")
    rows.append(row("OMP PASSIVE / ACTIVE TTFT", 1.0, (a or {}).get("ratio_median"), "x", "estimate",
                    "plan lever 7: 0 to a few %"))
    pm = _load(r / "s5/pm.json")
    rows.append(row("persistence on / off TTFT", 1.0, (pm or {}).get("ttft_on_over_off"), "x", "estimate",
                    "plan: a cold-start-only lever"))
    rows.append(row("persistence on / off cold start to READY", None, (pm or {}).get("ready_on_over_off"), "x",
                    "estimate", "plan: direction only (on <= off), no number"))
    return {"T": t, "rows": rows, "calc_misses": [x["quantity"] for x in rows if x["miss_15pct"] and x["label"] == "calc"],
            "unmeasured": [x["quantity"] for x in rows if x["measured"] is None],
            "ncu_without_nsys": no_nsys, "input_problems": (probs := input_problems(r)),
            "complete": complete(rows) and not no_nsys and not probs}


def report_complete(rep: dict) -> bool:
    """The report's own verdict: every row measured and predicted (complete), every ncu launch with its nsys
    duration (r6 #3), and every input's own pass condition re-checked (input_problems, r8 #2)."""
    return complete(rep["rows"]) and not rep.get("ncu_without_nsys") and not rep.get("input_problems")


def complete(rows: list[dict]) -> bool:
    """Every row measured, and every [calc] row predicted: a model input that vanished (a header) is not a pass (r4 #4)."""
    return all(x["measured"] is not None and (x["label"] != "calc" or x["predicted"] is not None) for x in rows)


# --- CLI -----------------------------------------------------------------------------------------------------------

def _opt(a: list[str], name: str, default=None):
    if name in a:
        i = a.index(name)
        v = a[i + 1]
        del a[i:i + 2]
        return v
    return default


def emit(out: Path, rec: dict, ok: bool = True) -> int:
    text = json.dumps(rec, indent=1, allow_nan=False)  # r1 #3: strict JSON; a NaN raises
    out.write_text(text + "\n")
    print(("PASS " if ok else "FAIL ") + json.dumps(rec, allow_nan=False)[:400])
    return 0 if ok else 1


def main(a: list[str]) -> int:
    if not a:
        raise SystemExit(__doc__)
    c, r = a[0], a[1:]
    if c == "ids" and len(r) == 2:
        ids(int(r[0]), Path(r[1]))
        return 0
    if c == "settled" and len(r) >= 4 and r[2] == "--":
        return settled(Path(r[0]), float(r[1] or 0), r[3:])
    if c == "sample" and len(r) >= 4 and r[2] == "--":
        return sample(Path(r[0]), int(r[1]), r[3:])
    if c == "clocks" and len(r) >= 3:
        sess, case, need = _opt(r, "--session"), int(_opt(r, "--case", "0")), _opt(r, "--require", "")
        rec = clocks(Path(r[0]), Path(r[1]).read_text(), _load(Path(sess)) if sess else None, case)
        ok, rec["missing"] = clocks_ok(rec, [x for x in need.split(",") if x])
        return emit(Path(r[2]), rec, ok)
    if c == "ncuskip" and len(r) == 4:
        rec = ncuskip(Path(r[0]), r[1], json.loads(Path(r[2]).read_text()))
        Path(r[3]).write_text(json.dumps(rec, indent=1, allow_nan=False) + "\n")
        print(rec["skip"])
        return 0
    if c == "ncu" and len(r) >= 2:
        exp, roles = _opt(r, "--expect"), _opt(r, "--roles")
        mets, secs = _opt(r, "--metrics", ""), _opt(r, "--sections", "")
        if not exp:
            raise SystemExit("ncu: --expect SKIP.json is required")
        rec, ok = ncu_summary(Path(r[0]).read_text(), json.loads(Path(exp).read_text()),
                              roles.split(",") if roles else None, [x for x in mets.split(",") if x],
                              [x for x in secs.split(",") if x])
        return emit(Path(r[1]), rec, ok)
    if c == "dense" and len(r) == 3:  # LOG OUT SIZES: the prefillprof JSON lines of a log -> OUT
        rec, ok = dense(Path(r[0]).read_text(errors="replace"), [int(x) for x in r[2].split(",")])
        return emit(Path(r[1]), rec, ok)
    if c == "ab" and len(r) >= 3:
        ex = _opt(r, "--expect")
        if not ex:
            raise SystemExit("ab: --expect P:N,... (the requests every run must serve) is required")
        runs = [(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in r[1:]]
        rec, ok = ab(runs, [tuple(map(int, e.split(":"))) for e in ex.split(",")])
        return emit(Path(r[0]), rec, ok)
    if c == "cold" and len(r) >= 5:
        rec = cold(Path(r[0]), Path(r[1]), int(r[2]), int(r[3]), r[4:])
        return 0 if rec["rc"] == 0 else 1
    if c == "pm-ab" and len(r) >= 5:
        settle = float(_opt(r, "--settle-s", "20"))
        out = Path(r[0])
        out.mkdir(parents=True, exist_ok=True)
        rec, ok = pm_ab(out, Path(r[1]), int(r[2]), int(r[3]), r[4:], settle)
        return emit(out / "pm.json", rec, ok)
    if c == "report" and len(r) == 2:
        rec = report(Path(r[0]))
        for x in rec["rows"]:
            print(f"{x['quantity']:<62} pred {x['predicted']!s:>10.10} meas {x['measured']!s:>10.10} {x['unit']:<8}"
                  f" {x['diff_pct']!s:>7}% [{x['label']}]{'  MISS > 15%' if x['miss_15pct'] else ''}")
        return emit(Path(r[1]), rec, report_complete(rec))  # r1 #1 / r4 #4 / r6 #3: anything missing fails the step
    raise SystemExit(f"unknown or malformed command {c}\n{__doc__}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
