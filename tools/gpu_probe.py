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


def compute_pids(index=0):
    """PIDs of the compute processes on the GPU (what nvidia-smi --query-compute-apps=pid lists)."""
    if _init():
        return [p.pid for p in _nvml.nvmlDeviceGetComputeRunningProcesses(_handle(index))]
    return [int(x) for x in _smi("pid", "compute-apps").split() if x.isdigit()]


def memory_used_mib(index=0):
    """Device memory in use, MiB, as nvidia-smi's memory.used (NVML v2: excludes driver-reserved memory)."""
    if _init():
        return _nvml.nvmlDeviceGetMemoryInfo(_handle(index), version=_nvml.nvmlMemory_v2).used // (1 << 20)
    return int(_smi("memory.used").split()[0])


def telemetry(index=0):
    """One sample: memory, SM / memory clocks (MHz), power (W), temperature (C), and which source answered."""
    if _init():
        h = _handle(index)
        return {"source": "nvml", "memory_used_mib": memory_used_mib(index),
                "clock_sm_mhz": _nvml.nvmlDeviceGetClockInfo(h, _nvml.NVML_CLOCK_SM),
                "clock_mem_mhz": _nvml.nvmlDeviceGetClockInfo(h, _nvml.NVML_CLOCK_MEM),
                "power_w": _nvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
                "temperature_c": _nvml.nvmlDeviceGetTemperature(h, _nvml.NVML_TEMPERATURE_GPU)}
    mem, sm, mclk, pw, t = (x.strip() for x in _smi("memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu").split(","))
    return {"source": "nvidia-smi", "memory_used_mib": int(mem), "clock_sm_mhz": int(sm), "clock_mem_mhz": int(mclk),
            "power_w": float(pw), "temperature_c": int(t)}


if __name__ == "__main__":
    print(json.dumps({**telemetry(), "compute_pids": compute_pids()}))
    sys.exit(0)
