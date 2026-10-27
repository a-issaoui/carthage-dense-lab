#!/usr/bin/env python3
"""Minimal V5 (ROADMAP V5, phase 0 gate): environment fingerprint + a 10-minute steady-state decode run, telemetry
logged per generation (ported from gpu:bench/step5/e1_sustained.py and gpu:tools/drift_sentinel.py's fingerprint).

  python3 tools/soak.py fingerprint                                   # print the environment fingerprint
  python3 tools/measuring_lock.py run -- python3 tools/soak.py run TAG [--secs 600]
  python3 tools/soak.py analyze TAG                                   # verdict vs the thresholds below (rc 0 / 1)

One fresh `carthage-native session` (production artifact, recommended flags, the served OpenMP setting) generates
G 128 tokens from 10 cycled 512-token WikiText-2 windows for >= SECS seconds; per generation: decode tok/s (tokens
FROM.. by the engine's own timestamps), latency, nvidia-smi SM clock / temperature / power / VRAM / throttle reasons,
thermalctl status. Writes reports/soak/TAG.json.

Thresholds (written before the first run, docs/GATES.md style; a FAIL is reported, never re-run until it passes):
  steady     >= 25 generations, every one G tokens long
  drift      R = mean tok/s of the last fifth / first fifth; FAIL if the 95% block-bootstrap CI upper bound < 0.97
  vram       FAIL if the session's own VRAM grows between the end of the first fifth and the end of the run (> 0 MiB; nothing is
             allocated per token on the decode path), or exceeds the 3,400 MiB cap at any probe
"""
import argparse
import hashlib
import json
import os
import random
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
WINDOWS = ROOT / "reports/quality/longctx/items_wt2.txt"
OUT = ROOT / "reports/soak"
RECOMMENDED = {"CARTHAGE_PAIR_SILUFUSE": "1", "CARTHAGE_O_RESFUSE": "1", "CARTHAGE_D_RESFUSE": "1",
               "CARTHAGE_HEAD_ARGMAX": "1", "CARTHAGE_TRW1": "1"}
SECS, G, CTX, FROM, NPROMPT = 600, 128, 512, 21, 10
MIN_GEN, DRIFT_FLOOR, VRAM_CAP = 25, 0.97, 3400
SMI = "clocks.sm,temperature.gpu,power.draw,memory.used,clocks_throttle_reasons.active"


def sh(argv):
    r = subprocess.run(argv, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return ""


def fingerprint():
    """What a timing depends on besides the source: hardware, driver, toolchain, OS, power policy, binaries, model."""
    epp = sorted({read(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/energy_performance_preference")})
    cpu = next((l.split(":", 1)[1].strip() for l in read("/proc/cpuinfo").splitlines() if l.startswith("model name")), "")
    nvcc = sh(["nvcc", "--version"]).splitlines()
    return {"gpu": sh(["nvidia-smi", "--query-gpu=name,vbios_version,pcie.link.gen.max,pcie.link.width.max",
                       "--format=csv,noheader"]),
            "driver": sh(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
            "nvcc": nvcc[-1] if nvcc else "", "kernel": os.uname().release, "cpu": cpu,
            "tuned": read("/etc/tuned/active_profile"), "epp": epp,
            "thermal_mode": (read("/run/thermalctl.status").split() or [""])[0],
            "commit": sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
            "binary_sha256": sha(EXE) if EXE.exists() else "", "model_sha256": sha(MODEL) if MODEL.exists() else ""}


def probe(pid=None):
    """GPU telemetry; with `pid`, also that process's own VRAM (the device total includes other processes)."""
    q = sh(["nvidia-smi", f"--query-gpu={SMI}", "--format=csv,noheader,nounits"])
    f = [x.strip() for x in q.split(",")]
    if len(f) != 5:
        raise SystemExit(f"nvidia-smi telemetry missing: {q!r}")
    r = {"sm_mhz": int(f[0]), "temp_c": int(f[1]), "power_w": float(f[2]), "gpu_vram_mib": int(f[3]), "throttle": f[4],
         "thermal": read("/run/thermalctl.status")}
    if pid is not None:
        apps = sh(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        mine = [int(l.split(",")[1]) for l in apps.splitlines() if l.split(",")[0].strip() == str(pid)]
        if len(mine) != 1:
            raise SystemExit(f"session pid {pid} not in nvidia-smi compute apps: {apps!r}")
        r["vram_mib"] = mine[0]
    return r


def prompts():
    lines = WINDOWS.read_text().splitlines()
    out = [l.split()[:CTX] for l in lines[:NPROMPT]]
    if len(out) != NPROMPT or any(len(p) != CTX for p in out):
        raise SystemExit(f"{WINDOWS}: need {NPROMPT} windows of >= {CTX} tokens")
    return out


def run(tag, secs):
    if not os.environ.get("CARTHAGE_GPU_LOCK_HELD"):
        raise SystemExit("run under the measuring lock: python3 tools/measuring_lock.py run -- ...")
    out = OUT / f"{tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: a soak run is recorded once")
    from release_gate import gated
    why = gated()  # a timing of a build that was never gated is not recorded (ROADMAP V1)
    if why:
        raise SystemExit(f"refusing to time an ungated build: {why}")
    import serving_env as SE
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env = {**SE.without_omp(env), **SE.omp(MODEL), **RECOMMENDED}
    fp, P = fingerprint(), prompts()
    start = probe()
    p = subprocess.Popen([str(EXE), "session", str(MODEL), "1", "1024"], env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    if p.stdout.readline().strip() != "READY":
        raise SystemExit("session failed to start")
    rows, t0, i = [], time.monotonic(), 0
    while time.monotonic() - t0 < secs:
        a = time.monotonic()
        p.stdin.write(f"G {G} " + " ".join(P[i % NPROMPT]) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise SystemExit(f"session ended early (rc {p.wait()})")
        t = json.loads(line)["t"]
        lat = time.monotonic() - a
        if len(t) != G:
            raise SystemExit(f"{len(t)} timestamps, want {G}")
        rows.append({"i": i, "wall_s": a - t0, "tok_s": (G - FROM) / (t[-1] - t[FROM - 1]), "latency_s": lat,
                     "prompt": i % NPROMPT, **probe(p.pid)})
        i += 1
    p.stdin.close()
    if p.wait(timeout=60) != 0:
        raise SystemExit(f"session rc {p.returncode}")
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tag": tag, "secs": secs, "fingerprint": fp, "env": {k: env[k] for k in sorted(env)
                               if k.startswith(("CARTHAGE_", "OMP_", "GOMP_"))}, "start": start, "end": probe(),
                               "rows": rows}, indent=1) + "\n")
    print(f"{tag}: {len(rows)} generations, median {st.median(r['tok_s'] for r in rows):.2f} tok/s -> {out}")


def acf(x, lag):
    m = st.fmean(x)
    d = sum((a - m) ** 2 for a in x)
    return sum((x[i] - m) * (x[i + lag] - m) for i in range(len(x) - lag)) / d if d else 0.0


def analyze_rows(rows):
    x = [r["tok_s"] for r in rows]
    n = len(x)
    if n < MIN_GEN:
        return {"n": n, "verdict": "FAIL", "why": [f"only {n} generations (< {MIN_GEN})"]}
    f, cap = n // 5, max(1, n // 10)
    b = next((lag for lag in range(1, cap + 1) if acf(x, lag) < 0.2), cap)  # block length: autocorrelation < 0.2
    first, last = x[:f], x[-f:]
    rng = random.Random(18)

    def boot(seg):
        out = []
        while len(out) < len(seg):
            s0 = rng.randrange(0, len(seg) - b + 1)
            out += seg[s0:s0 + b]
        return out[:len(seg)]
    bs = sorted(st.fmean(boot(last)) / st.fmean(boot(first)) for _ in range(10000))
    lo, hi = bs[249], bs[9749]
    vram = [r["vram_mib"] for r in rows]
    growth = vram[-1] - vram[f - 1]
    lat = sorted(r["latency_s"] for r in rows)
    why = []
    if hi < DRIFT_FLOOR:
        why.append(f"decode slows down: R CI upper {hi:.3f} < {DRIFT_FLOOR}")
    if growth > 0:
        why.append(f"VRAM grew {growth} MiB after warm-up")
    if max(vram) > VRAM_CAP:
        why.append(f"VRAM {max(vram)} MiB > cap {VRAM_CAP}")
    return {"n": n, "median_tok_s": st.median(x), "cv": st.pstdev(x) / st.fmean(x), "block_len": b,
            "R_last_over_first": st.fmean(last) / st.fmean(first), "R_ci95": [lo, hi],
            "vram_mib": [min(vram), max(vram)], "vram_growth_after_warmup_mib": growth,
            "latency_p50_s": lat[n // 2], "latency_p95_s": lat[min(n - 1, int(0.95 * n))],
            "temp_c": [min(r["temp_c"] for r in rows), max(r["temp_c"] for r in rows)],
            "sm_mhz": [min(r["sm_mhz"] for r in rows), max(r["sm_mhz"] for r in rows)],
            "throttle_seen": sorted({r["throttle"] for r in rows}), "verdict": "FAIL" if why else "PASS", "why": why}


def analyze(tag):
    rec = json.loads((OUT / f"{tag}.json").read_text())
    res = analyze_rows(rec["rows"])
    (OUT / f"{tag}.analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if res["verdict"] == "PASS" else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fingerprint")
    p = sub.add_parser("run")
    p.add_argument("tag")
    p.add_argument("--secs", type=int, default=SECS)
    sub.add_parser("analyze").add_argument("tag")
    a = ap.parse_args()
    if a.cmd == "fingerprint":
        print(json.dumps(fingerprint(), indent=1))
        return 0
    if a.cmd == "run":
        if a.secs < SECS:
            raise SystemExit(f"--secs >= {SECS}: the phase 0 gate is a 10-minute run")
        run(a.tag, a.secs)
        return 0
    return analyze(a.tag)


if __name__ == "__main__":
    sys.exit(main())
