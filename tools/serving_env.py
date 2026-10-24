"""The OpenMP environment a model is SERVED with (FOUND_ISSUES H2: most step-5 timing tools forced OMP_PLACES=cores /
OMP_PROC_BIND=close with no thread count - 12 bound threads, a point neither the record nor serving ever ran). Same
resolution as the serving worker: the machine's validity-keyed tuning entry for this model, else L0 (tools/hwprofile/
tuning.py). Timing tools use omp(cbin) so they measure what ships."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


_CACHE = {}


def omp(cbin) -> dict:
    """Resolved ONCE per model per process (regression review #6: per-trial re-detection costs a CUDA context between
    timed runs, and a one-off detection failure would hand that trial L0)."""
    key = str(Path(cbin).resolve())
    if key not in _CACHE:
        _CACHE[key] = _resolve(cbin)
    return dict(_CACHE[key])


def _resolve(cbin) -> dict:
    from hwprofile import tuning
    stem = Path(cbin).name.removesuffix(".cbin")
    engine = "carthage-bpts" if "bpts" in stem else "carthage"
    binary = ROOT / ("build/carthage-bpts" if engine == "carthage-bpts" else "build/carthage-native")
    env, src, why = tuning.resolve_env(engine, binary=binary, model=stem)
    print(f"serving_env: {stem}: {src} {env} ({why[:80]})", file=sys.stderr)
    return dict(env)


def without_omp(env: dict) -> dict:
    return {k: v for k, v in env.items() if not k.startswith(("OMP_", "GOMP_"))}
