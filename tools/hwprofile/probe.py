"""carthage-probe (P4-1c, DESIGN §2.3, §10 R4): measure this machine into its hardware profile.

  python3 -m hwprofile.probe --quick [--profile PATH] [--dry-run]
      preflight -> hwbench (CPU / RAM / caches / VRAM / L2 / compute / PCIe / launch) -> measured records with
      provenance "probed-quick", written atomically into the profile. Never touches "legacy" (certified scenarios keep
      their frozen constants until Phase 7 decides otherwise, §11 S7).
  python3 -m hwprofile.probe --full ...
      --quick, then the SECOND_HARDWARE_PROTOCOL §2 kernel probes (hwprofile/fullprobe.py; records "probed-full", raw
      outputs in tools/hardware_profiles/raw/<machine key[:16]>/); a probe that fails or is not wired is reported as
      FAILED / NOT RUN, never silently skipped. Build the probes first: make probes.
Preflight (refuses to run): another GPU compute process present (exclusive GPU), free VRAM below the probes' need,
profile/machine mismatch. Probe sizes come from detection (benchmarks/hw/*: SM count, L2, caches).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from . import ROOT, ProfileError, load, resolve

PROBE_VRAM_BYTES = 2 * (512 << 20) + (64 << 20)  # hwbench_gpu: two 512 MiB buffers + slack (pinned host not counted)
UNIT = {"GB/s": ("bytes_per_s", 1e9), "G/s": ("op_per_s", 1e9), "us": ("s", 1e-6), "ns": ("s", 1e-9), "GFLOP/s": ("flop_per_s", 1e9),
        "GOP/s": ("op_per_s", 1e9)}
FULL_SUITE = [  # SECOND_HARDWARE_PROTOCOL §2, in order
    ("dram_read_vs_threads", "build/readbw"),
    ("cuda_context_granularity", "build/cuda_ctx_probe"),
    ("gemv_templates", "tools/gemv_probe.py (under ncu)"),
    ("cpu_expert_kernel", "build/bwtest"),
    ("cpu_gpu_handoff", "build/handoff_probe"),
]


def busy_gpu():
    return subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.split()


def preflight(profile, detect_fn=None):
    problems = []
    gpus = profile.require("devices", "gpus")
    if len(gpus) != 1:  # hwbench measures CUDA's default device only (Codex 22 #2)
        problems.append(f"{len(gpus)} GPUs in the profile: per-device probing is not implemented; refuse")
    if detect_fn is not None:  # the profile must describe THIS machine (Codex 22 #4)
        now = detect_fn()["identity"]
        if now != profile.require("fingerprint", "identity"):
            problems.append("profile identity differs from the detected machine (identity mismatch)")
    apps = busy_gpu()
    if apps:
        problems.append(f"GPU not exclusive: compute processes {apps}")
    for g in gpus:
        free = subprocess.run(["nvidia-smi", "-i", g["uuid"], "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        if not free or int(free) << 20 < PROBE_VRAM_BYTES:
            problems.append(f"{g['uuid']}: free VRAM {free} MiB < probe need {PROBE_VRAM_BYTES >> 20} MiB")
        tier = next(t for t in profile.require("memory_tiers") if t["device"] == g["uuid"])
        if tier["usable_bytes"] < PROBE_VRAM_BYTES:
            problems.append(f"{g['uuid']}: usable VRAM under the policy cap < probe need")
    if problems:
        raise ProfileError("preflight failed: " + "; ".join(problems))


def key(area, what):
    return (area + "." + what).lower().replace(" ", "_").replace(",", "").replace("(", "").replace(")", "") \
        .replace("->", "to").replace("+", "plus").replace("/", "_")


def conditions(profile):
    """What the measurements depend on, stored with every record (Codex 22 #5)."""
    import platform
    from . import detect
    g = profile.require("devices", "gpus", 0)
    smi = subprocess.run(["nvidia-smi", "-i", g["uuid"], "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,"
                          "pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return {"gpu_uuid": g["uuid"], "cpu_threads": os.cpu_count(), "governor": detect.governor(),
            "thermalctl": detect.thermal_state(), "gpu_state_at_start": smi, "kernel": platform.release()}


def quick_records(cond=None):
    sys.path.insert(0, str(ROOT / "benchmarks/hw"))
    import hwbench
    rows, raw, _ = hwbench.collect()
    now = datetime.now().isoformat(timespec="seconds")
    recs = {}
    for area, what, v, unit, _peak, _src in rows:
        if v != v:  # NaN: the probe line was missing
            raise ProfileError(f"probe produced no value for {area} / {what}")
        cu, f = UNIT.get(unit, (unit, 1.0))
        recs[key(area, what)] = {"value": v * f, "unit": cu, "provenance": "probed-quick", "probe": "benchmarks/hw/hwbench.py",
                                 "date": now, "label": f"{area} / {what}", "conditions": cond}
    return recs, raw


def run_full(cond):
    """Every FULL_SUITE probe in order; a probe that fails is reported (and the profile stays 'probed-quick'), never
    silently skipped."""
    from . import fullprobe
    recs, raw, status = {}, {}, {}
    for name, tool in FULL_SUITE:
        runner = fullprobe.RUNNERS.get(name)
        if runner is None:
            status[name] = f"NOT RUN (not wired; run manually: {tool})"
            continue
        try:
            recs.update(runner(cond, raw))
            status[name] = "ok"
        except Exception as e:  # noqa: BLE001 - reported per probe, the others still run
            status[name] = f"FAILED: {e}"
    return recs, raw, status


def save_raw(profile, raw):
    """Raw probe outputs next to the profile, per machine, so the fits can be redone off the machine."""
    from .tuning import machine_key
    d = Path(profile.source).parent / "raw" / machine_key(profile)[:16]
    d.mkdir(parents=True, exist_ok=True)
    for name, text in raw.items():
        (d / f"{name}.txt").write_text(text)


def write_atomic(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    if path.exists():
        os.chmod(tmp, path.stat().st_mode & 0o777)  # keep the destination's permissions (Codex 22 #13)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--profile")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    prof = load(a.profile) if a.profile else resolve()
    from . import detect
    preflight(prof, detect_fn=detect.fingerprint)
    recs, raw = quick_records(conditions(prof))
    if busy_gpu():  # something started during the measurement: discard it (Codex 22 #6)
        raise ProfileError(f"GPU became busy during probing ({busy_gpu()}); nothing written")
    report = {"quick": sorted(recs)}
    level = "probed-quick"
    if a.full:
        full, raw, report["full"] = run_full(conditions(prof))
        if busy_gpu():
            raise ProfileError(f"GPU became busy during the full suite ({busy_gpu()}); nothing written")
        recs.update(full)
        if not a.dry_run:
            save_raw(prof, raw)
        if all(v == "ok" for v in report["full"].values()):
            level = "probed-full"
    data = json.loads(Path(prof.source).read_text())
    data.setdefault("measured", {}).update(recs)
    # "probed-full" only when every full-suite probe ran (Codex 22 #3)
    data.setdefault("provenance", {})["measured"] = level
    if a.dry_run:
        print(json.dumps({k: recs[k] for k in list(recs)[:5]}, indent=1), "...", len(recs), "records (dry run)")
    else:
        write_atomic(prof.source, data)
        print(f"wrote {len(recs)} measured records into {prof.source}")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
