"""Shared helpers for paired, thermally interleaved benchmark drivers.

* ``launch_env`` builds a child environment that always carries the measured launch configuration of a known
  artifact (runtime/production_config.py) before any explicit A/B variant values, so a driver can never silently
  benchmark the raw-default (non-fused) path of an accepted artifact.
* ``paired_summary`` compares a candidate with a baseline round by round.  Each complete interleaved round yields one
  candidate/baseline ratio; the summary is the median ratio and a percentile bootstrap CI over rounds, which removes
  slow thermal drift between rounds instead of letting it leak into a comparison of per-arm medians.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import statistics
import sys
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.production_config import accepted_environment  # noqa: E402


def launch_env(model: str | Path, base: Mapping[str, str], variant: Mapping[str, str]) -> dict[str, str]:
    """Child environment: base, then the artifact's accepted launch flags (unless base sets them), then variant.

    Measurements pin the KV cache: an inherited CARTHAGE_KV8V=auto (the artifact's serving policy, resolved from
    max_len at engine load) becomes the explicit FP16 cache, so baselines stay comparable with the recorded evidence and
    a cache format is measured only when the base environment or a variant names it."""
    env = dict(base)
    for key, value in accepted_environment(model).items():
        env.setdefault(key, value)
    if env.get("CARTHAGE_KV8V") == "auto" and "CARTHAGE_KV8V" not in base:
        env["CARTHAGE_KV8V"] = "0"
    env.update(variant)
    return env


def _lock_held() -> bool:
    """This process or a live ancestor holds the lock (a bare inherited CARTHAGE_GPU_LOCK_HELD can be stale: a detached
    child outliving its holder, or a value set by hand)."""
    from tools.measuring_lock import HELD, _nested
    return os.environ.get(HELD) == str(os.getpid()) or _nested()


def warn_if_unlocked(tool: str) -> bool:
    """Timing without tools/measuring_lock.py is neither rebuild-safe nor watched for foreign GPU processes."""
    if _lock_held():
        return False
    print(f"{tool}: WARNING not running under `python3 tools/measuring_lock.py run -- ...`; results are not protected "
          "against rebuilds or concurrent GPU jobs", file=sys.stderr, flush=True)
    return True


def ensure_locked(tool: str) -> bool:
    """Re-execute the current command under tools/measuring_lock.py unless it already holds the lock.

    Returns False when it holds the lock. CARTHAGE_BENCH_NO_LOCK=1 opts out (then warns and returns True)."""
    if _lock_held():
        return False
    if os.environ.get("CARTHAGE_BENCH_NO_LOCK") == "1":
        return warn_if_unlocked(tool)
    lock = str(ROOT / "tools" / "measuring_lock.py")
    os.execv(sys.executable, [sys.executable, lock, "run", "--", sys.executable, *sys.argv])
    raise AssertionError("unreachable")


_TELEMETRY = "temperature.gpu,clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active,pstate"


def gpu_telemetry() -> dict:
    """GPU thermal / clock state at one instant (recorded next to every timed process)."""
    import subprocess
    try:
        proc = subprocess.run(["nvidia-smi", f"--query-gpu={_TELEMETRY}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:  # absent or wedged driver: an error record, never a hang
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}
    if proc.returncode or not proc.stdout.strip():
        return {"error": (proc.stderr or proc.stdout).strip()[:200]}
    values = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")]
    return dict(zip(_TELEMETRY.split(","), values, strict=True))


def file_sha256(path: Path) -> str:
    """The sha256 of a file, read in 8 MiB blocks (a model or an executable; E40: every run names what it measured)."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def device_state() -> dict:
    """What else holds the GPU before a run (E40 / G154 (a)): tools/gpu_probe.device_state, or an error record."""
    try:
        from tools import gpu_probe
        return gpu_probe.device_state()
    except Exception as exc:  # noqa: BLE001 - diagnostic metadata, never a reason to measure nothing
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}


def _probe_into(gpu_probe, box: list[list[int]]) -> None:
    try:
        box.append(gpu_probe.compute_pids())
    except Exception:  # noqa: BLE001 - a probe that cannot answer is not an idle GPU
        box.append([-1])


def foreign_compute_pids(wait_s: float = 30.0, poll_s: float = 1.0, probe_s: float = 10.0) -> list[int]:
    """Compute processes on the GPU right before a timed row (E44: another engine on this GPU, or a straggler), after
    waiting up to wait_s for the previous child's teardown; [] means clear. A probe that fails or does not answer
    within probe_s (an NVML call can hang on a lost GPU) counts as busy ([-1])."""
    import threading
    import time
    from tools import gpu_probe
    deadline = time.monotonic() + wait_s
    while True:
        box: list[list[int]] = []  # this probe's own answer: an abandoned probe writes only into its own box (r2 #1)
        t = threading.Thread(target=_probe_into, args=(gpu_probe, box), daemon=True)  # a hung probe is abandoned
        t.start()
        t.join(probe_s)
        pids = box[0] if box else [-1]
        left = deadline - time.monotonic()
        if not pids or left <= 0:
            return pids
        time.sleep(min(poll_s, left))  # Codex E44 #2: never past the deadline


def carthage_env(env: Mapping[str, str]) -> dict[str, str]:
    return {k: v for k, v in sorted(env.items()) if k.startswith("CARTHAGE_")}


def bootstrap_ci(values: Sequence[float], *, reps: int = 10000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the median."""
    if not values:
        raise ValueError("bootstrap_ci: no values")
    rng = random.Random(seed)
    n = len(values)
    meds = sorted(statistics.median(rng.choice(values) for _ in range(n)) for _ in range(reps))
    lo = meds[int((1.0 - level) / 2 * reps)]
    hi = meds[min(reps - 1, int((1.0 + level) / 2 * reps))]
    return lo, hi


def paired_summary(baseline: Sequence[float], candidate: Sequence[float], *, higher_is_better: bool,
                   seed: int = 0) -> dict:
    """Per-round candidate/baseline ratios (same round index = same thermal window)."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("paired_summary: one baseline and one candidate value per round required")
    if not all(math.isfinite(v) and v > 0 for v in (*baseline, *candidate)):  # a NaN ratio would count as a win
        raise ValueError("paired_summary: every measurement must be finite and positive")
    ratios = [c / b for b, c in zip(baseline, candidate, strict=True)]
    lo, hi = bootstrap_ci(ratios, seed=seed)
    return {
        "rounds": len(ratios),
        "ratio_definition": "candidate / baseline per round",
        "higher_is_better": higher_is_better,
        "ratio_median": statistics.median(ratios),
        "ratio_ci95": [lo, hi],
        "ratios": ratios,
        "candidate_wins": sum((r > 1.0) == higher_is_better and r != 1.0 for r in ratios),
    }


def quantile(values: Sequence[float], q: float) -> float:
    """Nearest-rank quantile (the same definition as carthage-native decodebench)."""
    v = sorted(values)
    if not v:
        raise ValueError("quantile: no values")
    return v[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))]
