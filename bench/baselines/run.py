"""Baseline orchestrator (Phase 3 PROTOCOL.md sections 1, 6): one driver run with identity, cool-down, sampling.

Copied 2026-10-26 from the historical tree's bench/phase3/run.py (/home/anarchy/Dev/gpu @ deea3db). Changes: paths
(reports/baselines/runs, this repository's tools), the engine's context limit set from the workload (Carthage max_len,
llama.cpp context per slot, vLLM max_model_len: max(1024, prompt + 256)), and the resolved Carthage KV cache recorded.

  python3 run.py ENGINE CELL WORKLOAD TAG CONFIG_JSON [RUNS]

Writes reports/baselines/runs/ENGINE/CELL/WORKLOAD/TAG/{driver.jsonl, driver.log, gpu.csv, apps.csv, run.json}.
Refuses to start while another GPU compute process exists (one GPU job at a time).
"""
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from common import REF, ROOT, RUNS
from engines import ENGINES

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
import hwfacts  # noqa: E402  (P4-1b)
import gpu_probe  # noqa: E402  (N5 G133: NVML in-process)

CAP_MIB = hwfacts.vram_cap_mib()  # A1: the machine's VRAM policy cap


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.stdout.strip()


def thermal():
    try:
        return Path("/run/thermalctl.status").read_text().strip()
    except OSError:
        return None


def temps():
    st = dict(kv.split("=", 1) for kv in (thermal() or "").split() if "=" in kv)
    cpu = float(st.get("cpu", "nan").rstrip("C") or "nan")
    gpu = float(sh("nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits") or "nan")
    return cpu, gpu


def cooldown(max_wait=600):
    t0 = time.time()
    while time.time() - t0 < max_wait:
        cpu, gpu = temps()
        if gpu <= 55 and cpu <= 70:
            return {"waited_s": round(time.time() - t0, 1), "cpu_c": cpu, "gpu_c": gpu}
        time.sleep(5)
    cpu, gpu = temps()
    return {"waited_s": max_wait, "cpu_c": cpu, "gpu_c": gpu, "timeout": True}


SHA_CACHE = ROOT / "third_party/sha_cache.json"


def file_sha(p):
    """sha256, cached by (realpath, inode, size, mtime, ctime) so multi-GB artifacts are hashed once and a file
    replaced in place (even with the same size and mtime) is hashed again."""
    st = os.stat(p)
    key = f"{os.path.realpath(p)}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}|{st.st_ctime_ns}"
    cache = json.loads(SHA_CACHE.read_text()) if SHA_CACHE.exists() else {}
    if key in cache:
        return cache[key]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    cache[key] = h.hexdigest()
    SHA_CACHE.write_text(json.dumps(cache, indent=0))
    return cache[key]


def artifact_identity(path):
    p = Path(path)
    if p.is_file() and "-00001-of-" in p.name:  # split GGUF: every part
        files = sorted(p.parent.glob(p.name.split("-00001-of-")[0] + "-0000*-of-*"))
    else:
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file() and ".cache" not in q.parts)
    if not files:
        raise SystemExit(f"no artifact files at {path}")
    return {str(q): file_sha(q) for q in files}


def run_timeout(workload, cfg):
    """The driver's wall-clock budget in seconds: 900 for tune, 7200 otherwise, or the config's declared timeout_s
    (an int in 60 .. 86400, removed from cfg) for a run known to be longer (N5 G211: a 619-item 7B GSM8K D on llama.cpp
    partial offload needs ~5.3 h)."""
    t = cfg.pop("timeout_s", None)
    if t is None:
        return 900 if workload == "tune" else 7200
    if type(t) is not int or not 60 <= t <= 86400:
        sys.exit(f"run.py REFUSED: timeout_s={t!r} must be an int of seconds in 60 .. 86400")
    return t


def engine_identity(py, cfg, engine="", adapter="carthage"):
    ident = {"python": py, "python_sha256": file_sha(os.path.realpath(py))}
    if "bin" in cfg:  # llama.cpp: binaries + its shared libraries
        b = Path(cfg["bin"])
        ident["bin"] = {q.name: file_sha(q) for q in sorted(b.iterdir())
                        if q.is_file() and (q.name.startswith("llama-server") or ".so" in q.name)}
        src = b.parents[1]
        ident["git"] = sh(f"git -C {src} log -1 --format='%H %cd' --date=iso")
        ident["git_status"] = sh(f"git -C {src} status --porcelain --untracked-files=no")
    elif py != "/usr/bin/python3":
        ident["pip_freeze"] = sh(f"uv pip freeze --python {py.removesuffix('-mpi')} 2>/dev/null")
    else:
        # audit H5: the binary THIS engine runs (every 7B row used to record carthage-native's hash): the session
        # executable, or the C library for adapter_carthage_lib
        if adapter == "carthage_lib":
            b = ROOT / "build/libcarthage_dense.so"
            ident["carthage_lib"], ident["carthage_lib_sha256"] = str(b.relative_to(ROOT)), file_sha(b)
        elif adapter == "bpts":
            b = ROOT / "build/carthage-bpts"
            ident["carthage_bin"], ident["carthage_bin_sha256"] = str(b.relative_to(ROOT)), file_sha(b)
        else:
            b = ROOT / "build/carthage-native"
            ident["carthage_bin"], ident["carthage_bin_sha256"] = str(b.relative_to(ROOT)), file_sha(b)
        ident["git"] = sh(f"git -C {ROOT} log -1 --format='%H'")
        ident["git_status"] = sh(f"git -C {ROOT} status --porcelain --untracked-files=no")
    return ident


def gpu_busy():
    return [str(p) for p in gpu_probe.compute_pids()]  # N5 G133: ~1 ms in-process, not a ~16 ms spawn


def session_of(pid):
    """Session id of a process (field 6 of /proc/PID/stat), or None once it has exited."""
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[3])
    except (OSError, IndexError, ValueError):
        return None


def session_members(sid):
    """Pids of the live processes in session sid (a /proc scan: cheap enough for a 50 ms poll)."""
    return {p.name for p in Path("/proc").iterdir() if p.name.isdigit() and session_of(p.name) == sid}


def watch_foreign(sid, stop, seen, own):
    """From the start and then every 0.25 s (NVML in-process, N5 G133; it was a 1 s nvidia-smi spawn), record GPU
    compute processes outside the driver's session (sid): a foreign job during the run. The session's own processes go
    to own from a 50 ms /proc scan, so an engine that lives less than one GPU poll is still attributed when the 100 ms
    apps.csv is reconciled after."""
    while True:
        for pid in gpu_busy():
            s = session_of(pid.strip())
            if s is not None:
                (own if s == sid else seen).add(pid.strip())
        for _ in range(5):
            own |= session_members(sid)
            if stop.wait(0.05):
                own |= session_members(sid)
                return


def unattributed(apps_csv, own, seen):
    """GPU processes apps.csv sampled that the watcher never attributed (a job shorter than its 1 s poll): fail closed."""
    pids = {l.split(",")[1].strip() for l in open(apps_csv) if l.count(",") >= 2 and l.split(",")[1].strip().isdigit()}
    return sorted(pids - own - seen)


def declared_cap():
    """The VRAM cap a row is judged at: the declared VRAM_KILL_MB, never above the machine's policy cap."""
    try:
        cap = float(os.environ["VRAM_KILL_MB"])
    except (KeyError, ValueError):
        sys.exit("run.py REFUSED: VRAM_KILL_MB must be declared as a number of MiB (step 5: 3400)")
    if not 0 < cap <= CAP_MIB:
        sys.exit(f"run.py REFUSED: VRAM_KILL_MB={cap:g} is outside (0, {CAP_MIB:.0f}] (the machine's cap)")
    return cap


def main():
    import env_guard  # this directory's copy
    env_guard.check("run.py")  # audit H4: ambient engine / OpenMP switches would silently change the measured config
    cap = declared_cap()  # round-2 K9: a row must be judged at a DECLARED cap (step 5: 3400)
    engine, cell, workload, tag, cfg = sys.argv[1:6]
    runs = sys.argv[6] if len(sys.argv) > 6 else "3"
    if not runs.isdigit() or int(runs) < 1:
        sys.exit(f"run.py REFUSED: RUNS must be a positive integer, got {runs!r}")
    py, adapter, table, base = ENGINES[engine]
    user = json.loads(cfg)
    cfg = {**base, **user}
    if isinstance(base.get("env"), dict) and isinstance(user.get("env"), dict):
        cfg["env"] = {**base["env"], **user["env"]}  # audit H6: a cfg env adds / overrides keys, never drops the base's
    model = cfg.pop("model", None) or (table[cell] if isinstance(table, dict) else table)  # one artifact per engine id here
    out = RUNS / engine / cell / workload.split(":")[0] / tag
    if (out / "run.json").exists():  # directories are keyed by workload type: say when a tag holds another length
        held = json.loads((out / "run.json").read_text()).get("workload")
        raise SystemExit(f"{out} already has a result ({held}); use a new tag"
                         + (f" - it holds {held}, not {workload}: put the length in the tag" if held != workload else ""))
    out.mkdir(parents=True, exist_ok=True)
    if gpu_busy():
        raise SystemExit(f"GPU busy: {gpu_busy()}")
    if adapter == "llamacpp":
        cfg["server_log"] = str(out / "server.log")
    if workload in ("w2", "w2n4", "w2n16"):  # closed batches of up to 8 (w2n4: 4, w2n16: 16) need as many slots
        slots = {"w2": 8, "w2n4": 4, "w2n16": 16}[workload]
        if adapter == "llamacpp":
            cfg.setdefault("np", slots)
        if adapter == "carthage":
            cfg.setdefault("n_slots", slots)
    # the context limit each engine is created with: max(1024, longest prompt + 256) (wlong:N -> N + 256; gsm8k: 2048).
    # For Carthage it also selects the KV cache (CARTHAGE_KV8V=auto: KV8V from max_len 2048)
    need = 1024
    if workload.startswith("wlong:"):
        need = int(workload.split(":")[1]) + 256
    elif workload.startswith("gsm8k:"):
        need = 2048
    key = {"carthage": "max_len", "carthage_lib": "max_len", "llamacpp": "ctx_per_slot", "vllm": "max_model_len"}.get(adapter)
    if key:
        cfg.setdefault(key, need)
        if not isinstance(cfg[key], int) or cfg[key] < need:  # round-2 H6: a shorter limit truncates the prompt
            sys.exit(f"run.py REFUSED: {key}={cfg[key]!r} is below the {need} positions {workload} needs")
    limit = run_timeout(workload, cfg)  # popped before cfg is recorded and handed to the driver
    meta = {"engine": engine, "cell": cell, "workload": workload, "tag": tag, "cfg": cfg, "runs": runs,
            "model": model, "argv": sys.argv, "start": time.time()}
    meta["identity"] = engine_identity(py, cfg, engine, adapter)
    if adapter in ("carthage", "carthage_lib"):  # ROADMAP V1: a build whose kernels changed since the last gate is not timed
        sys.path.insert(0, str(ROOT / "tools"))
        import release_gate
        why = release_gate.gated()
        if why and os.environ.get("BASELINE_UNGATED") != "1":
            sys.exit(f"run.py REFUSED: {why} (BASELINE_UNGATED=1 times it anyway, labelled ungated)")
        meta["release_gate"] = why or "gated"
    meta["artifact_sha256"] = artifact_identity(cfg.get("gguf", model))
    meta["reference_manifest_sha256"] = file_sha(REF / cell / "manifest.json")
    meta["system"] = {"driver": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
                      "kernel": sh("uname -r"),
                      "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                      "gpu_clocks": sh("nvidia-smi --query-gpu=clocks.max.sm,clocks.max.mem,power.limit --format=csv,noheader"),
                      "ac": sh("cat /sys/class/power_supply/AC*/online 2>/dev/null"),
                      # audit H4: what a row needs to be audited later - EPP (moves DRAM bandwidth 20-25%), the cap the
                      # over-cap verdict used, and the engine-relevant environment the child inherits
                      "epp": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null"),
                      "cap_mib": CAP_MIB, "cap_judged_mib": cap,
                      # round-2 K9: a comparison row must say which cap it was judged at (step 5: VRAM_KILL_MB=3400)
                      "cap_declared": os.environ.get("VRAM_KILL_MB"),
                      "env": {k: v for k, v in os.environ.items() if k.startswith(("CARTHAGE_", "OMP_", "GOMP_", "KMP_",
                                                                                  "CUDA_", "VRAM_KILL"))}}
    meta["cooldown"] = cooldown() if not os.environ.get("CARTHAGE_SOAKED") else {"skipped": "A10 soak block: measured at thermal steady state"}
    if meta["cooldown"].get("timeout"):
        (out / "run.json").write_text(json.dumps({**meta, "rc": "COOLDOWN_TIMEOUT"}, indent=1))
        raise SystemExit(f"cool-down not reached in 600 s: {meta['cooldown']}")
    meta["idle_vram_mib"] = gpu_probe.memory_used_mib()  # as nvidia-smi memory.used (NVML v2, N5 G133)
    meta["telemetry_before"] = gpu_probe.telemetry()
    meta["thermalctl_before"] = thermal()
    gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                            "--format=csv,noheader,nounits", "-lms", "100"], stdout=open(out / "gpu.csv", "w"))
    apps = subprocess.Popen(["nvidia-smi", "--query-compute-apps=timestamp,pid,used_memory", "--format=csv,noheader,nounits",
                             "-lms", "100"], stdout=open(out / "apps.csv", "w"))
    t0 = time.time()
    # the driver leads its own session, so a timeout kills its engine processes too (llama-server, vLLM workers),
    # and a GPU process outside that session during the run is a foreign job
    try:
        d = subprocess.Popen([py, str(HERE / "driver.py"), adapter, model, json.dumps(cfg),
                              str(REF / cell / "manifest.json"), workload, str(out / "driver.jsonl"), runs], cwd=HERE,
                             stdout=open(out / "driver.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    except OSError:  # round-2 H9: the monitors must not outlive a driver that never started
        for s in (gpu, apps):
            s.terminate()
            s.wait(10)
        raise
    stop, foreign, own = threading.Event(), set(), set()
    watcher = threading.Thread(target=watch_foreign, args=(d.pid, stop, foreign, own), daemon=True)
    watcher.start()
    try:
        rc = d.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        rc = "timeout"
    finally:
        try:
            os.killpg(d.pid, signal.SIGKILL)  # leftovers of the driver's session; the driver has closed its adapter
        except ProcessLookupError:
            pass
        d.wait()
        stop.set()
        watcher.join()
        for s in (gpu, apps):
            s.terminate()
            s.wait(10)
    gpu_ok = gpu.returncode in (0, -signal.SIGTERM)
    meta["rc"] = rc
    meta["seconds"] = round(time.time() - t0, 1)
    if adapter in ("carthage", "carthage_lib"):  # the engine's stderr is in driver.log: "CARTHAGE_KV8V=auto -> <cache> cache (...)"
        log = (out / "driver.log").read_text(errors="replace")
        explicit = cfg.get("env", {}).get("CARTHAGE_KV8V", "0")
        meta["kv_cache"] = ("kv8v" if "-> KV8V cache" in log else "fp16" if "-> FP16 cache" in log
                            else "kv8v" if explicit == "1" else "fp16")
    meta["thermalctl_after"] = thermal()
    used = [int(l.split(",")[1]) for l in open(out / "gpu.csv") if l.count(",") >= 5 and l.split(",")[1].strip().isdigit()]
    meta["peak_vram_total_mib"] = max(used) if used else None
    meta["peak_vram_over_idle_mib"] = (max(used) - meta["idle_vram_mib"]) if used else None
    meta["over_cap"] = bool(used) and max(used) > cap
    meta["foreign_gpu_pids"] = sorted(foreign)
    meta["unattributed_gpu_pids"] = unattributed(out / "apps.csv", own, foreign)
    foreign = foreign or meta["unattributed_gpu_pids"]
    if meta["over_cap"]:
        meta["rc_driver"], meta["rc"] = rc, "OOM_OVER_CAP"  # A1: the row is rejected
    elif not used or not gpu_ok:  # no VRAM samples: the cap was not enforced, so the row cannot be accepted
        meta["rc_driver"], meta["rc"] = rc, "MONITOR_FAIL"
    elif foreign:
        meta["rc_driver"], meta["rc"] = rc, "FOREIGN_GPU_PROCESS"
    if workload == "smoke" and meta["rc"] == 0:  # the verdict (SCORE criteria or A3 reference re-scoring) is part of the row
        v = subprocess.run(["python3", str(HERE / "smoke_eval.py"), cell, str(out / "driver.jsonl")],
                           capture_output=True, text=True, cwd=HERE)
        meta["smoke_verdict"] = v.stdout.strip()
        if " PASS " not in v.stdout:
            meta["rc"] = "SMOKE_FAIL"
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    print(f"{engine} {cell} {workload} {tag}: rc={meta['rc']} peak={meta['peak_vram_total_mib']} MiB "
          f"{'OVER CAP ' if meta['over_cap'] else ''}{meta['seconds']} s -> {out}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tools"))
    from measuring_lock import measuring  # build/ binaries must not be rebuilt while measured (2026-10-04)
    with measuring(f"bench/baselines/run.py {' '.join(sys.argv[1:5])}"):
        main()
    # checker audit #4: a failed / over-cap / smoke-failed / timed-out row exits non-zero (chains used to see rc 0)
    _tag = Path(RUNS / sys.argv[1] / sys.argv[2] / sys.argv[3].split(":")[0] / sys.argv[4] / "run.json")
    if _tag.exists() and json.loads(_tag.read_text()).get("rc") != 0:
        sys.exit(f"run.py: row {sys.argv[1:5]} rc = {json.loads(_tag.read_text()).get('rc')}")
