"""Hardware facts for the runtime / server (P4-1b): one resolved profile (tools/hwprofile) per process.

placement(key, derive): this machine's declared placement default (profile policy "placement", legacy-policy on the
GTX 1650), else derive() (machines without legacy entries). Nothing here hard-codes a hardware fact.
"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hwfacts  # noqa: E402


def placement(key, derive):
    pol = hwfacts.profile().require("policy")
    val = pol.get("placement", {}).get(key)
    return val if val is not None else derive()


def vram_usable_mib(gpu=0):
    return hwfacts.vram_usable_mib(gpu)


def _omp_runtime_mapped():
    try:
        with open("/proc/self/maps") as f:
            return any(x in f.read() for x in ("libgomp", "libomp", "libiomp"))
    except OSError:
        return True  # unknown -> keep the marker (never claim a fresh runtime)


_OMP_FIRST = []  # (engine, model) the process's OpenMP settings were applied for - libgomp reads them once per process
_OMP_LOCK = threading.Lock()  # red-team 15.17: check, environment update and record are one step across threads


def _stem(model):
    name = Path(model).name if model else ""
    return (name[:-5] if name.endswith(".cbin") else name) or None  # Codex r1 #1: never Path.stem on a bare stem


def apply_omp(engine, binary=None, model=None):
    """HWT1b: set this process's OMP_* for ENGINE running MODEL (a .cbin path or stem; a valid per-machine tuning entry,
    else L0; caller-set OMP_* wins) before an engine library first loads the OpenMP runtime. Process-wide once (Codex
    r1 #3): a later engine / model keeps the first settings (stderr note). Returns the OMP_* keys this call added, for
    undo_omp() if the library then fails to load (Codex r1 #2), or None when an earlier call already applied them
    (nothing to undo: r2 #1). One stderr line says what was applied and why."""
    with _OMP_LOCK:
        return _apply_omp(engine, binary, model)


def _apply_omp(engine, binary, model):
    from hwprofile import tuning
    m = _stem(model)
    if _OMP_FIRST:
        if _OMP_FIRST[0] != (engine, m):
            print(f"hwtune: OpenMP settings were applied for {_OMP_FIRST[0]}; {engine} {m} runs with them (one OpenMP "
                  f"runtime per process)", file=sys.stderr)
        return None
    if _omp_runtime_mapped():  # another library loaded OpenMP first: it read its settings already, ours are ignored
        print(f"hwtune: WARNING an OpenMP runtime is already loaded in this process - {engine} {m} keeps its "
              f"settings, not the tuned / L0 ones", file=sys.stderr)
    env, src, why = tuning.apply(engine, binary=binary, model=m)
    _OMP_FIRST.append((engine, m))
    print(f"hwtune: {engine} {m}: {src} {env or ''} ({why})", file=sys.stderr)
    return dict(env or {})


def undo_omp(added):
    """The library load after apply_omp failed: remove exactly the keys it added, so a retry resolves afresh - only
    if this call made the first application (added is not None, r2 #1) and no OpenMP runtime got mapped before the
    failure (it would keep the settings it read: r2 #3)."""
    import os
    with _OMP_LOCK:
        if added is None or _omp_runtime_mapped():
            return
        for k, v in added.items():
            if os.environ.get(k) == v:
                del os.environ[k]
        _OMP_FIRST.clear()


def gpu_memory():
    """(used_bytes, total_bytes, name) of GPU 0 from nvidia-smi - for health / metrics endpoints, which must not create a
    CUDA context in the server process (FOUND_ISSUES S3: torch.cuda.mem_get_info put one there, beside the workers)."""
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,name", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return 0, 0, "unknown"
    out = r.stdout.strip().splitlines()
    # red-team 15.19: a failing nvidia-smi prints its error on stdout ("NVIDIA-SMI has failed ..."), not a CSV row
    if r.returncode or not out or out[0].count(",") < 2:
        return 0, 0, "unknown"
    used, total, name = [x.strip() for x in out[0].split(",", 2)]
    num = lambda x: int(float(x)) << 20 if x.replace(".", "", 1).isdigit() else 0  # noqa: E731  ("[N/A]" -> 0)
    return num(used), num(total), name


_TL = __import__("threading").local()


def cpu_threads_for(carthage_cpu) -> None:
    """FOUND_ISSUES S11: the PyTorch engine's CPU layers / experts ran at torch's libgomp default thread count (6 here,
    never measured). Set the derived L0 count (tools/hwprofile/tuning.l0) once per calling thread - omp_set_num_threads
    is per-thread. Wait policy cannot be changed inside torch's already-initialised runtime."""
    if getattr(_TL, "set", False):
        return
    from hwprofile import tuning
    carthage_cpu.set_threads(int(tuning.l0()["OMP_NUM_THREADS"]))
    _TL.set = True
