"""tools/gpu_probe.py (N5 G133): NVML in-process reads what nvidia-smi reports (memory used, compute PIDs), and the
nvidia-smi fallback answers when NVML is unavailable. Reads the GPU, launches nothing on it."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gpu_probe  # noqa: E402


def smi(query, kind="gpu"):
    return subprocess.run(["nvidia-smi", f"--query-{kind}={query}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True).stdout


def test_nvml_agrees_with_nvidia_smi():
    t = gpu_probe.telemetry()
    assert t["source"] == "nvml", t  # pynvml is installed here: the fast path must be the one in use
    smi_mem = int(smi("memory.used").split()[0])
    assert abs(t["memory_used_mib"] - smi_mem) <= 16, (t, smi_mem)  # two reads a moment apart
    assert set(gpu_probe.compute_pids()) == {int(x) for x in smi("pid", "compute-apps").split() if x.isdigit()}
    assert t["clock_sm_mhz"] > 0 and t["power_w"] > 0 and 0 < t["temperature_c"] < 110


def test_the_fallback_answers_without_nvml(monkeypatch):
    monkeypatch.setattr(gpu_probe, "_nvml", False)
    t = gpu_probe.telemetry()
    assert t["source"] == "nvidia-smi" and t["memory_used_mib"] > 0
    assert isinstance(gpu_probe.compute_pids(), list)


def test_an_nvml_query_error_falls_back(monkeypatch):
    """Codex c3 #3: NVML initialised but its queries fail (NOT_SUPPORTED, GPU_IS_LOST): nvidia-smi still answers."""
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError("NVML_ERROR_GPU_IS_LOST")
    monkeypatch.setattr(gpu_probe, "_nvml", Broken())
    assert gpu_probe.telemetry()["source"] == "nvidia-smi"
    assert gpu_probe.memory_used_mib() > 0
    assert isinstance(gpu_probe.compute_pids(), list)


def test_device_state_names_the_graphics_processes(monkeypatch):
    """E40 / G154 (a): both backends answer with the record's shape (live sets are not compared: a desktop process may
    start or exit between two reads, Codex E40 #3), and the table parser keeps type G only, memory N/A included."""
    for nvml in (gpu_probe._init(), False):
        monkeypatch.setattr(gpu_probe, "_nvml", nvml)
        st = gpu_probe.device_state()
        assert st["memory_used_mib"] >= 0 and isinstance(st["compute_pids"], list)
        assert all(set(p) == {"pid", "name", "used_mib"} for p in st["graphics_processes"]), st
    table = ("|    0   N/A  N/A            5227      G   /usr/bin/gnome-shell                      1MiB |\n"
             "|    0   N/A  N/A            7001      C   ./build/carthage-native                2048MiB |\n"
             "|    1   N/A  N/A            7002      G   Xorg                                      9MiB |\n")
    assert gpu_probe.parse_graphics_rows(table) == [{"pid": 5227, "name": "/usr/bin/gnome-shell", "used_mib": 1}]
    na = "|    0   N/A  N/A            5227      G   /usr/bin/gnome-shell                        N/A |\n"
    assert gpu_probe.parse_graphics_rows(na) == [{"pid": 5227, "name": "/usr/bin/gnome-shell", "used_mib": None}]


def test_nvml_hidden_process_memory_is_none(monkeypatch):
    """Codex E40 r2 #2: NVML's not-available sentinel (2**64 - 1) is no memory figure."""
    class P:
        def __init__(self, pid, used):
            self.pid, self.usedGpuMemory = pid, used

    class Fake:
        def nvmlDeviceGetHandleByIndex(self, i):
            return i

        def nvmlDeviceGetGraphicsRunningProcesses(self, h):
            return [P(1, gpu_probe.NOT_AVAILABLE), P(2, None), P(3, 5 << 20)]

        def nvmlSystemGetProcessName(self, pid):
            return b"gnome-shell"
    monkeypatch.setattr(gpu_probe, "_nvml", Fake())
    assert [p["used_mib"] for p in gpu_probe.graphics_processes()] == [None, None, 5]
