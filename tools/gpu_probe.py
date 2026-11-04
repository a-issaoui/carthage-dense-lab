"""GPU telemetry in-process through NVML (N5 G133), in place of one nvidia-smi subprocess per poll (~16 ms each,
measured; an NVML query takes ~1 ms). nvidia-smi is the fallback when NVML cannot be initialised, so callers never go
blind. Memory is NVML's v2 "used" (excluding driver-reserved memory), which equals nvidia-smi's memory.used.

  python3 tools/gpu_probe.py        one JSON line: pids, memory used, clocks, power, temperature (and the source)
"""
import json
import subprocess
import sys
from typing import Any

_nvml: Any = None  # the pynvml module once initialised, False if it cannot be


def _init():
    global _nvml
    if _nvml is None:
        try:
            import pynvml
            pynvml.nvmlInit()
            _nvml = pynvml
        except Exception:  # noqa: BLE001 - no NVML: fall back to nvidia-smi, never fail the caller
            _nvml = False
    return _nvml


def _handle(index=0):
    return _nvml.nvmlDeviceGetHandleByIndex(index)


def _smi(query, kind="gpu"):
    arg = f"--query-{kind}={query}"
    r = subprocess.run(["nvidia-smi", arg, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    if r.returncode:
        raise RuntimeError(f"nvidia-smi exit {r.returncode}: {(r.stderr or r.stdout).strip()[:200]}")
    return r.stdout


def compute_pids():
    """PIDs of the compute processes on every GPU (what nvidia-smi --query-compute-apps=pid lists); an NVML query error
    falls back to nvidia-smi (Codex c3 #3 / #8)."""
    if _init():
        try:
            return [p.pid for i in range(_nvml.nvmlDeviceGetCount())
                    for p in _nvml.nvmlDeviceGetComputeRunningProcesses(_handle(i))]
        except Exception:  # noqa: BLE001 - NVML_ERROR_NOT_SUPPORTED, GPU_IS_LOST, ...: the slow path still answers
            pass
    return [int(x) for x in _smi("pid", "compute-apps").split() if x.isdigit()]


def memory_used_mib(index=0):
    """Device memory in use, MiB, as nvidia-smi's memory.used (NVML v2: excludes driver-reserved memory)."""
    if _init():
        try:
            return _nvml.nvmlDeviceGetMemoryInfo(_handle(index), version=_nvml.nvmlMemory_v2).used // (1 << 20)
        except Exception:  # noqa: BLE001 - fall back (Codex c3 #3)
            pass
    return int(_smi("memory.used").split()[index])


def telemetry(index=0):
    """One sample: memory, SM / memory clocks (MHz), power (W), temperature (C), and which source answered."""
    if _init():
        try:
            return _nvml_telemetry(index)
        except Exception:  # noqa: BLE001 - fall back (Codex c3 #3)
            pass
    return _smi_telemetry(index)


def _nvml_telemetry(index):
    h = _handle(index)
    mem = _nvml.nvmlDeviceGetMemoryInfo(h, version=_nvml.nvmlMemory_v2).used // (1 << 20)  # no partial fallback (round 2)
    return {"source": "nvml", "memory_used_mib": mem,
            "clock_sm_mhz": _nvml.nvmlDeviceGetClockInfo(h, _nvml.NVML_CLOCK_SM),
            "clock_mem_mhz": _nvml.nvmlDeviceGetClockInfo(h, _nvml.NVML_CLOCK_MEM),
            "power_w": _nvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
            "temperature_c": _nvml.nvmlDeviceGetTemperature(h, _nvml.NVML_TEMPERATURE_GPU)}


def _smi_telemetry(index):
    rows = _smi("memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu").strip().splitlines()
    mem, sm, mclk, pw, t = (x.strip() for x in rows[index].split(","))
    return {"source": "nvidia-smi", "memory_used_mib": int(mem), "clock_sm_mhz": int(sm), "clock_mem_mhz": int(mclk),
            "power_w": float(pw), "temperature_c": int(t)}


if __name__ == "__main__":
    print(json.dumps({**telemetry(), "compute_pids": compute_pids()}))
    sys.exit(0)
