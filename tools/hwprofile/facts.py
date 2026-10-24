"""Measured device facts the VRAM models need (docs/FOUND_ISSUES.md #11): the CUDA context's device memory and the
cudaMalloc granularity rows, per machine. They were constants in tools/vram_model.py / vram_model_bpts.py (53.9 MiB,
the probe of 2026-10-02 on this laptop) - right here, wrong on another GPU / driver.

Store: tools/hardware_profiles/facts/<machine key[:16]>.json, keyed like the tuning store (the resolved profile's
identity + software, i.e. this GPU AND this driver); the frozen profile files are never rewritten.

  python3 -m hwprofile.facts probe   run build/cuda_ctx_probe on an idle GPU, record the facts (GPU job: take the lock)
  python3 -m hwprofile.facts show    what the models would use, and why

context_mib() / rows() never fail: no valid record -> the 2026-10-02 constant + one stderr line (the models' predictions
are then labelled with that source)."""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import resolve
from .tuning import machine_key

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "tools/hardware_profiles/facts"
PROBE = ROOT / "build/cuda_ctx_probe"
FALLBACK_CONTEXT_MIB = 53.9  # results/serving/cuda_ctx_probe.txt (2026-10-02, GTX 1650, driver of that day)
MIB = 2**20
_warned = set()


def _key():
    return machine_key(resolve())


def _gpu_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                         text=True, timeout=10).stdout.split()
    if len(out) != 1:
        raise RuntimeError(f"{len(out)} GPUs: per-device facts are not implemented")
    return float(out[0])


def probe(store=STORE):
    k = _key()
    base = min(_gpu_used() for _ in range(5))
    r = subprocess.run([str(PROBE)], capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise SystemExit(f"{PROBE} failed: {r.stderr.strip()[:200]}")
    lines = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
    ctx = next(l["context_used_mib"] for l in lines if "context_used_mib" in l) - base
    rows = [{"alloc_bytes": l["alloc_bytes"], "x": l["x"], "delta_mib": l["delta_mib"]} for l in lines if "alloc_bytes" in l]
    rec = {"profile_key": k, "cuda_context_mib": round(ctx, 1), "baseline_mib": base, "alloc_rows": rows,
           "rule_reproduces_rows": rule_ok(rows), "date": datetime.now().isoformat(timespec="seconds"),
           "source": "build/cuda_ctx_probe"}
    store.mkdir(parents=True, exist_ok=True)
    (store / f"{k[:16]}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return rec


def rule_cost(size, n):
    """The VRAM models' rounding rule (vram_model.rounded v3.2) for n allocations of one size."""
    if size < MIB:
        return -(-size * n // (2 * MIB)) * 2 * MIB
    return n * (size if size == MIB else -(-size // (2 * MIB)) * 2 * MIB)


def rule_ok(rows):
    return all(abs(rule_cost(r["alloc_bytes"], r["x"]) / MIB - r["delta_mib"]) < 0.01 for r in rows)


_CACHE = {}


def _record(store=STORE):
    """Once per process and store (resolve() runs detection, which briefly creates a CUDA context)."""
    if store not in _CACHE:
        _CACHE[store] = _load(store)
    return _CACHE[store]


def _load(store):
    try:
        k = _key()
        rec = json.loads((store / f"{k[:16]}.json").read_text())
        return rec if rec.get("profile_key") == k else None, None
    except Exception as e:  # noqa: BLE001 - never fail a prediction for a missing fact
        return None, e


def context_mib(store=STORE):
    rec, err = _record(store)
    if rec is not None:
        return rec["cuda_context_mib"], "measured"
    if "ctx" not in _warned:
        _warned.add("ctx")
        print(f"hwprofile.facts: no measured CUDA context for this machine ({err or 'no record'}) - using the "
              f"2026-10-02 constant {FALLBACK_CONTEXT_MIB} MiB (run python3 -m hwprofile.facts probe)", file=sys.stderr)
    return FALLBACK_CONTEXT_MIB, "fallback-constant"


def rounding_valid(store=STORE):
    """False when this machine's measured granularity rows contradict the models' rounding rule (predictions UNKNOWN)."""
    rec, _ = _record(store)
    return True if rec is None else bool(rec.get("rule_reproduces_rows"))


if __name__ == "__main__":
    if sys.argv[1:] == ["probe"]:
        probe()
    elif sys.argv[1:] == ["show"]:
        print(json.dumps({"cuda_context_mib": context_mib(), "rounding_valid": rounding_valid()}))
    else:
        sys.exit(__doc__)
