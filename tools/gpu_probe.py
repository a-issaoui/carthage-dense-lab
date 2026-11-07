"""GPU telemetry in-process through NVML (N5 G133), in place of one nvidia-smi subprocess per poll (~16 ms each,
measured; an NVML query takes ~1 ms). nvidia-smi is the fallback when NVML cannot be initialised, so callers never go
blind. Memory is NVML's v2 "used" (excluding driver-reserved memory), which equals nvidia-smi's memory.used.

  python3 tools/gpu_probe.py        one JSON line: pids, memory used, clocks, power, temperature (and the source)
"""
import json
import re
import subprocess
import sys
from typing import Any

_nvml: Any = None  # the pynvml module once initialised, False if it cannot be
NOT_AVAILABLE = (1 << 64) - 1  # NVML_VALUE_NOT_AVAILABLE for a process's memory (Codex E40 r2 #2)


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


# a process row of nvidia-smi's table: GPU, GI, CI, PID, type, name, memory ("|    0   N/A  N/A   5227   G   /usr/bin/gnome-shell   1MiB |";
# the memory may print as N/A: the row still counts, with used_mib None)
_PROC_ROW = re.compile(r"^\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+(\S+)\s+(.*?)\s+(?:(\d+)MiB|N/A)\s*\|$")


def graphics_processes(index=0):
    """[{pid, name, used_mib}] of the graphics (type G) processes on the GPU, e.g. a desktop compositor (G154 (a): a
    65 MiB gnome-shell refused a capped 7B in the original tree). NVML reports no memory for them on some drivers (None);
    nvidia-smi's table is the fallback."""
    if _init():
        try:
            out = []
            for p in _nvml.nvmlDeviceGetGraphicsRunningProcesses(_handle(index)):
                try:
                    name = _nvml.nvmlSystemGetProcessName(p.pid)
                    name = name.decode() if isinstance(name, bytes) else name
                except Exception:  # noqa: BLE001 - the name is diagnostic
                    name = None
                used = p.usedGpuMemory  # None, or 2**64 - 1 (NVML_VALUE_NOT_AVAILABLE) when the driver hides it
                ok = isinstance(used, int) and used < NOT_AVAILABLE
                out.append({"pid": p.pid, "name": name, "used_mib": used // (1 << 20) if ok else None})
            return out
        except Exception:  # noqa: BLE001 - fall back (Codex c3 #3)
            pass
    r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
    if r.returncode:
        raise RuntimeError(f"nvidia-smi exit {r.returncode}: {(r.stderr or r.stdout).strip()[:200]}")
    return parse_graphics_rows(r.stdout, index)


def parse_graphics_rows(table, index=0):
    """The type-G rows of nvidia-smi's process table for GPU `index`."""
    out = []
    for line in table.splitlines():
        m = _PROC_ROW.match(line.strip())
        if m and int(m.group(1)) == index and m.group(3) == "G":
            out.append({"pid": int(m.group(2)), "name": m.group(4), "used_mib": int(m.group(5)) if m.group(5) else None})
    return out


def device_state(index=0):
    """What else holds the GPU before a run (E40 / G154 (a)): device memory in use, compute PIDs and graphics processes.
    Recorded in run metadata, so a cap refusal or a disturbed row can be traced to a foreign holder."""
    return {"memory_used_mib": memory_used_mib(index), "compute_pids": compute_pids(),
            "graphics_processes": graphics_processes(index)}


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


class Sampler:
    """N5 E61: telemetry() every period_s in a background thread while a measured process runs (`with Sampler() as s:`),
    so a capture records the SM / memory clocks it ran at, not an idle snapshot. period_s [stated bound]: 20 ms; one
    telemetry() round (four NVML queries) took ~9 ms here, so ~35 samples per second [measured, 2026-11-06: 7 in 0.2 s]:
    ~6 in the shortest capture (the 0.5B's 64 tokens, ~0.18 s), more with --iterations 128."""

    def __init__(self, period_s=0.02, index=0):
        import threading
        self.period_s, self.index, self.samples = period_s, index, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        import time
        t0 = time.monotonic()
        while not self._stop.is_set():
            try:
                self.samples.append({"t_s": round(time.monotonic() - t0, 3), **telemetry(self.index)})
            except Exception as exc:  # noqa: BLE001 - a failed sample is recorded, never fatal to the measurement
                self.samples.append({"t_s": round(time.monotonic() - t0, 3), "error": f"{type(exc).__name__}"})
            self._stop.wait(self.period_s)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(5)
        return False

    def summary(self):
        """{field: [min, median, max]} over the samples for the clocks, power and temperature."""
        import statistics as st
        out = {"samples": len(self.samples), "period_s": self.period_s}
        for f in ("clock_sm_mhz", "clock_mem_mhz", "power_w", "temperature_c"):
            v = [s[f] for s in self.samples if f in s]
            if v:
                out[f] = [min(v), st.median(v), max(v)]
        return out


if __name__ == "__main__":
    print(json.dumps({**telemetry(), "compute_pids": compute_pids()}))
    sys.exit(0)
