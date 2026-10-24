"""HWT1b (docs/HWTUNE.md): the OpenMP settings an engine is launched with, from per-machine tuning entries, else L0.

Store: tools/hardware_profiles/tuning/<machine key[:16]>.json = {"profile_key": ..., "entries": [entry, ...]}, kept
outside the profile files (the frozen v2 profile is never rewritten). An entry is selectable only when every key it
was measured under still matches (invariant i): the resolved profile's hardware identity + software (not its policy:
the VRAM cap is not a CPU fact; an entry also names the cap it was measured at, as evidence), the
stage's kernel source digest, the compiler recorded in the engine binary, and the OpenMP runtime the binary loads.
Anything else - no profile, a stale profile, no entry, a key mismatch, a malformed entry - gives L0 with the reason
(invariant ii: deterministic, never an error). Affinity scope is what the env says (invariant iii): OMP_PROC_BIND /
OMP_PLACES are OpenMP's process-level binding (the initial thread included); nothing here binds workers only.

  python3 -m hwprofile.tuning show ENGINE [--binary B] [--model M]   the env this machine would launch ENGINE with, and why
  python3 -m hwprofile.tuning record ENGINE ENV_JSON EVIDENCE [--binary B] [--models M1,M2]   add a confirmed end-to-end
      entry (current keys)
  B = the artifact actually loaded (a launcher's shared library); default the engine executable.
  M = the model (its .cbin file stem). An entry with "models" applies ONLY to those models (HWT2 item 1: OMP2 measured
  binding on the two MoE models; PROC_BIND also pins the main thread of every other model on the same engine, which was
  never measured) - any other model, or no model, skips it. An entry without "models" applies engine-wide.
"""
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import ProfileError, digest, resolve

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "tools/hardware_profiles/tuning"
ENGINES = {  # engine -> (binary, the CPU stage whose OpenMP regions the settings tune, its kernel sources)
    "carthage": ("build/carthage-native", "moe-cpu-experts", ["kernels/cpu_moe.cpp", "kernels/cpu_moe.h"]),
    "carthage-bpts": ("build/carthage-bpts", "bpts-residual", ["native/cpu_residual.cpp"]),
}
OMP_KEYS = ("OMP_NUM_THREADS", "OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES")
_ENV_OK = {"OMP_NUM_THREADS": re.compile(r"[1-9][0-9]{0,3}"), "OMP_WAIT_POLICY": re.compile(r"(?i)active|passive"),
           "OMP_PROC_BIND": re.compile(r"(?i)false|true|close|spread|master|primary"),
           "OMP_PLACES": re.compile(r"(?i)threads|cores|sockets|(\{[0-9,]+\},?)+")}


def topology():
    """(allowed logical CPUs, ALLOWED hardware threads of the first allowed CPU's core) from /sys and this process's
    affinity mask. FOUND_ISSUES #28: the sibling list was used unfiltered, so under taskset 0-3 the core of CPU 0 counted
    CPU 6 too and L0 reserved 2 of 4 CPUs."""
    allowed = sorted(os.sched_getaffinity(0))
    sib = Path(f"/sys/devices/system/cpu/cpu{allowed[0]}/topology/thread_siblings_list")
    width = 1
    try:  # a cpulist: "0,6" or "0-1"; unreadable / malformed -> 1 (Codex r1 #7)
        cpus = set()
        for part in sib.read_text().strip().split(","):
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
        width = max(1, len(cpus & set(allowed)))
    except (OSError, ValueError):
        pass
    return len(allowed), width


def l0():
    """Derived default (no probe): every allowed logical CPU except the spinning host thread's core (its ALLOWED
    hardware threads), but never fewer than one worker (OMP1 / OMP1R: 10 of 12 here, 0.98-1.00 load / quiet vs 0.10
    for the libgomp default); ACTIVE wait; unbound. Must equal native/hwtune.h's l0 (tests/test_hwtune.py)."""
    n, w = topology()
    return {"OMP_NUM_THREADS": str(max(1, n - min(w, n - 1))), "OMP_WAIT_POLICY": "ACTIVE"}


def _sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.encode() + b"\0" + (ROOT / p).read_bytes())
    return h.hexdigest()[:16]


def _compiler(binary):
    r = subprocess.run(["readelf", "-p", ".comment", str(binary)], capture_output=True, text=True)
    lines = sorted({l.split("]", 1)[1].strip() for l in r.stdout.splitlines() if "]" in l})
    return "; ".join(lines) or None


def _omp_runtime(binary):
    r = subprocess.run(["ldd", str(binary)], capture_output=True, text=True)
    for l in r.stdout.splitlines():
        if "libgomp" in l or "libomp" in l or "libiomp" in l:
            path = l.split("=>")[-1].split("(")[0].strip()
            return os.path.basename(os.path.realpath(path)) if path else None
    return None


def keys(engine, profile_key, binary=None):
    """The entry's validity keys; `binary` = the artifact actually loaded (a launcher's shared library), default the
    engine executable (Codex r1 #1)."""
    default, stage, src = ENGINES[engine]
    b = Path(binary) if binary else ROOT / default
    return {"profile_key": profile_key, "stage": stage, "kernel_digest": _sha(src),
            "compiler": _compiler(b) if b.exists() else None, "omp_runtime": _omp_runtime(b) if b.exists() else None}


def machine_key(profile):
    f = profile.require("fingerprint")
    return digest({k: f[k] for k in ("identity", "software")})


def _valid_env(env):
    return isinstance(env, dict) and env and all(k in _ENV_OK and isinstance(v, str) and _ENV_OK[k].fullmatch(v)
                                                 for k, v in env.items())


def _models_ok(models):
    return isinstance(models, list) and models and all(  # stems only (Codex r1 #4): no path, no .cbin suffix
        isinstance(m, str) and m and "/" not in m and not m.endswith(".cbin") for m in models)


def resolve_env(engine, profile_fn=resolve, store=STORE, binary=None, model=None):
    """-> (env, source, reason). source = 'tuning' (a valid entry) or 'L0'."""
    if engine not in ENGINES:
        return l0(), "L0", f"no tuning stage for engine {engine!r}"
    try:
        pkey = machine_key(profile_fn())
    except Exception as e:  # noqa: BLE001 - Codex r1 #3; HWT2c: detection itself failing (RuntimeError from cudaprops) -> L0
        return l0(), "L0", f"no valid hardware profile ({type(e).__name__}: {e})"
    f = store / f"{pkey[:16]}.json"
    try:
        data = json.loads(f.read_text())
    except FileNotFoundError:
        return l0(), "L0", f"no tuning store {f.name}"
    except (OSError, ValueError) as e:
        return l0(), "L0", f"unreadable tuning store {f.name} ({e})"
    if not isinstance(data, dict) or data.get("profile_key") != pkey or not isinstance(data.get("entries"), list):
        return l0(), "L0", f"tuning store {f.name} does not belong to this profile"
    try:
        cur = keys(engine, pkey, binary)
    except (OSError, ValueError, subprocess.SubprocessError) as e:  # Codex r1 #2
        return l0(), "L0", f"cannot compute the tuning keys ({e})"
    if any(v is None for v in cur.values()):  # Codex r1 #4: an unidentified key never matches
        return l0(), "L0", f"tuning keys not identifiable {cur}"
    for e in reversed(data["entries"]):  # the latest matching entry wins
        if not isinstance(e, dict) or e.get("engine") != engine:
            continue
        if e.get("keys") != cur:
            continue
        if "models" in e:
            if not _models_ok(e["models"]):
                return l0(), "L0", f"tuning entry for {engine} is malformed (models)"
            if model not in e["models"]:
                continue  # scoped to other models
        if not _valid_env(e.get("env")):
            return l0(), "L0", f"tuning entry for {engine} is malformed"
        return dict(e["env"]), "tuning", f"{e.get('provenance')} {e.get('evidence')}"
    return l0(), "L0", f"no tuning entry for {engine} (model {model}) matching the current keys {cur}"


def apply(engine, environ=None, binary=None, model=None):
    """Set the resolved OMP_* in environ (default os.environ) unless the caller set any OMP_* itself (explicit wins);
    returns (applied env or None, source, reason). Must run before the OpenMP runtime is loaded in this process."""
    environ = os.environ if environ is None else environ
    if any(k in environ for k in OMP_KEYS):
        return None, "caller", "OMP_* already set by the caller"
    env, src, why = resolve_env(engine, binary=binary, model=model)
    environ.update(env)
    return env, src, why


def record(engine, env, evidence, store=STORE, binary=None, models=None):
    """binary = the artifact the launcher loads (its keys must match at launch; Codex r2 #3); models = the model stems
    the evidence covers (None = engine-wide)."""
    if not _valid_env(env):
        raise SystemExit(f"invalid OMP env {env}")
    if models is not None and not _models_ok(models):
        raise SystemExit(f"invalid models {models}")
    pkey = machine_key(resolve())
    k = keys(engine, pkey, binary)
    if any(v is None for v in k.values()):
        raise SystemExit(f"tuning keys not identifiable {k}")
    store.mkdir(parents=True, exist_ok=True)
    f = store / f"{pkey[:16]}.json"
    with open(store / ".lock", "w") as lk:  # Codex r2 #4: one read-modify-write at a time
        fcntl.flock(lk, fcntl.LOCK_EX)
        data = json.loads(f.read_text()) if f.exists() else {"profile_key": pkey, "entries": []}
        entry = {"engine": engine, "env": env, "keys": k, "provenance": "confirmed-e2e", "evidence": evidence,
                 "date": datetime.now().isoformat(timespec="seconds")}
        if models is not None:
            entry["models"] = models
        data["entries"].append(entry)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1) + "\n")
        os.replace(tmp, f)
    print(f"recorded {engine} {env} models={models} -> {f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cmd", choices=("show", "record"))
    ap.add_argument("engine", choices=sorted(ENGINES))
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--binary")
    ap.add_argument("--model")
    ap.add_argument("--models")
    a = ap.parse_args()
    if a.cmd == "show" and not a.rest and not a.models:
        print(json.dumps(dict(zip(("env", "source", "reason"), resolve_env(a.engine, binary=a.binary, model=a.model))),
                         indent=1))
    elif a.cmd == "record" and len(a.rest) == 2 and not a.model:
        record(a.engine, json.loads(a.rest[0]), a.rest[1], binary=a.binary,
               models=a.models.split(",") if a.models is not None else None)  # r2 #5: "" is malformed
    else:
        sys.exit(__doc__)
