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
import math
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
REPLY_TIMEOUT, SAMPLE_S = 120, 1.0  # a generation answers within REPLY_TIMEOUT s; VRAM is also sampled every SAMPLE_S
SMI = "clocks.sm,temperature.gpu,power.draw,memory.used,clocks_throttle_reasons.active"


def sh(argv):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):  # a host without nvcc records an empty field
        return ""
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
        r["vram_mib"] = session_vram(pid)
        if r["vram_mib"] is None:
            raise SystemExit(f"session pid {pid} not in nvidia-smi compute apps")
    return r


def session_vram(pid):
    apps = sh(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    mine = [int(l.split(",")[1]) for l in apps.splitlines() if l.split(",")[0].strip() == str(pid)]
    return mine[0] if len(mine) == 1 else None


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
    import queue
    import threading
    import serving_env as SE
    from release_gate import BINS, sha as bsha
    built = {b: bsha(ROOT / "build" / b) for b in BINS}  # the gated bytes; re-checked before launch and at the end
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env = {**SE.without_omp(env), **SE.omp(MODEL), **RECOMMENDED}
    fp, P = fingerprint(), prompts()
    start = probe()
    if {b: bsha(ROOT / "build" / b) for b in BINS} != built:
        raise SystemExit("build/ changed after the gate check")
    p = subprocess.Popen([str(EXE), "session", str(MODEL), "1", "1024"], env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    stdin, stdout = p.stdin, p.stdout
    if stdin is None or stdout is None:  # PIPE always creates both
        raise SystemExit("session has no pipes")
    lines, stop, samples = queue.Queue(), threading.Event(), []
    threading.Thread(target=lambda: [lines.put(l) for l in stdout] + [lines.put("")], daemon=True).start()
    t0 = time.monotonic()

    def sampler():  # between probes too: an allocation freed before the reply would escape a per-generation probe;
        while not stop.wait(SAMPLE_S):  # one living < SAMPLE_S can still escape (polling; no engine high-water mark)
            samples.append([time.monotonic() - t0, session_vram(p.pid)])  # None = a failed sample: the run FAILs
    sam = threading.Thread(target=sampler, daemon=True)
    sam.start()

    def reply():
        try:
            line = lines.get(timeout=REPLY_TIMEOUT)
        except queue.Empty:
            p.kill()
            raise SystemExit(f"session gave no reply within {REPLY_TIMEOUT} s") from None
        if not line:
            raise SystemExit(f"session ended early (rc {p.wait()})")
        return line
    try:
        if reply().strip() != "READY":
            raise SystemExit("session failed to start")
        rows, t0, i = [], time.monotonic(), 0
        samples.clear()  # load-time samples are not part of the run
        while time.monotonic() - t0 < secs:
            a = time.monotonic()
            stdin.write(f"G {G} " + " ".join(P[i % NPROMPT]) + "\n")
            stdin.flush()
            t = json.loads(reply()).get("t")
            lat = time.monotonic() - a
            if (not isinstance(t, list) or len(t) != G or
                    not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in t) or
                    any(b <= a_ for a_, b in zip(t, t[1:], strict=False))):
                got = len(t) if isinstance(t, list) else type(t).__name__  # len() of a non-list would raise here
                raise SystemExit(f"invalid timestamps ({got}, want {G} finite and strictly increasing)")
            rows.append({"i": i, "wall_s": a - t0, "tok_s": (G - FROM) / (t[-1] - t[FROM - 1]), "latency_s": lat,
                         "prompt": i % NPROMPT, **probe(p.pid)})
            i += 1
        elapsed = time.monotonic() - t0
        stdin.close()
        try:
            rc = p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            raise SystemExit("session did not exit within 60 s of EOF") from None
        if rc != 0:
            raise SystemExit(f"session rc {rc}")
    finally:
        stop.set()
        sam.join()  # its last sample is in before the record is written
        if p.poll() is None:
            p.kill()
            p.wait()
    if {b: bsha(ROOT / "build" / b) for b in BINS} != built:
        raise SystemExit("build/ changed during the run: not recorded")
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tag": tag, "secs": secs, "elapsed_s": elapsed, "vram_samples": samples,
                               "binaries_sha256": built, "fingerprint": fp,
                               "env": {k: env[k] for k in sorted(env) if k.startswith(("CARTHAGE_", "OMP_", "GOMP_"))},
                               "start": start, "end": probe(), "rows": rows}, indent=1) + "\n")
    print(f"{tag}: {len(rows)} generations, median {st.median(r['tok_s'] for r in rows):.2f} tok/s -> {out}")


def acf(x, lag):
    m = st.fmean(x)
    d = sum((a - m) ** 2 for a in x)
    return sum((x[i] - m) * (x[i + lag] - m) for i in range(len(x) - lag)) / d if d else 0.0


def analyze_rows(rows, elapsed_s=None, samples=()):
    """samples: [[wall s, session MiB | None]] taken every SAMPLE_S between the per-generation probes."""
    x = [r["tok_s"] for r in rows]
    n = len(x)
    if n < MIN_GEN:
        return {"n": n, "verdict": "FAIL", "why": [f"only {n} generations (< {MIN_GEN})"]}
    if not (isinstance(elapsed_s, (int, float)) and math.isfinite(elapsed_s) and elapsed_s >= SECS):
        return {"n": n, "verdict": "FAIL", "why": [f"ran {elapsed_s} s (< {SECS})"]}
    if not all(math.isfinite(v) and v > 0 for v in x):
        return {"n": n, "verdict": "FAIL", "why": ["non-positive or non-finite decode rates"]}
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
    warm = rows[f - 1]["wall_s"] + rows[f - 1]["latency_s"]  # end of the warm-up fifth
    later = vram[f:] + [m for w, m in samples if w > warm and m is not None]
    growth = max(later) - vram[f - 1]  # any later sample above the end of warm-up, not only the last
    peak = max(vram + [m for _, m in samples if m is not None])
    lat = sorted(r["latency_s"] for r in rows)
    why = []
    if hi < DRIFT_FLOOR:
        why.append(f"decode slows down: R CI upper {hi:.3f} < {DRIFT_FLOOR}")
    if growth > 0:
        why.append(f"VRAM grew {growth} MiB after warm-up")
    if peak > VRAM_CAP:
        why.append(f"VRAM {peak} MiB > cap {VRAM_CAP}")
    if any(m is None for _, m in samples):
        why.append(f"{sum(m is None for _, m in samples)} VRAM sample(s) failed: the run was not fully observed")
    return {"n": n, "median_tok_s": st.median(x), "cv": st.pstdev(x) / st.fmean(x), "block_len": b,
            "R_last_over_first": st.fmean(last) / st.fmean(first), "R_ci95": [lo, hi],
            "vram_mib": [min(vram), max(vram)], "vram_peak_mib": peak, "vram_samples": len(samples), "vram_growth_after_warmup_mib": growth,
            "latency_p50_s": lat[n // 2], "latency_p95_s": lat[min(n - 1, int(0.95 * n))],
            "temp_c": [min(r["temp_c"] for r in rows), max(r["temp_c"] for r in rows)],
            "sm_mhz": [min(r["sm_mhz"] for r in rows), max(r["sm_mhz"] for r in rows)],
            "throttle_seen": sorted({r["throttle"] for r in rows}), "verdict": "FAIL" if why else "PASS", "why": why}


def analyze(tag):
    rec = json.loads((OUT / f"{tag}.json").read_text())
    res = analyze_rows(rec["rows"], rec.get("elapsed_s"), rec.get("vram_samples", []))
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
