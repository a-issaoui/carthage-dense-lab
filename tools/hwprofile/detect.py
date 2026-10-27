"""Static hardware discovery (P4-1a, DESIGN §11 S2): read-only queries, no kernels, no allocations.

GPU: build/cudaprops (CUDA device properties) + nvidia-smi (max clocks, power limit, PCIe current/max link, vBIOS).
CPU / RAM: /proc/cpuinfo, lscpu -J, /sys (NUMA, caches, governor), /proc/meminfo, uname.
Every value carries provenance "detected"; nothing is guessed.
"""
import json
import os
import platform
import re
import subprocess
from pathlib import Path

from . import ROOT, digest
from . import policy as policy_mod

CUDAPROPS = ROOT / "build/cudaprops"
SMI_FIELDS = ["index", "uuid", "name", "driver_version", "vbios_version", "power.limit", "clocks.max.sm",
              "clocks.max.mem", "pcie.link.gen.current", "pcie.link.gen.max", "pcie.link.width.current",
              "pcie.link.width.max", "memory.total"]


TIMEOUT_S = 60  # red-team 15.18: a wedged driver query must fail resolution, not hang it


def _run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd[0]} timed out after {TIMEOUT_S} s") from None
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr.strip()[:200]}")
    return r.stdout


def gpus():
    if not CUDAPROPS.exists():
        raise RuntimeError(f"{CUDAPROPS} missing: build it (nvcc -o build/cudaprops tools/hwprofile/cudaprops.cu)")
    props = json.loads(_run([str(CUDAPROPS)]))
    smi = {}
    out = _run(["nvidia-smi", "--query-gpu=" + ",".join(SMI_FIELDS), "--format=csv,noheader,nounits"])
    for line in out.strip().split("\n"):
        vals = [v.strip() for v in line.split(",")]
        row = dict(zip(SMI_FIELDS, vals, strict=True))
        smi[row["uuid"]] = row  # matched by UUID, never by index (index order can differ: R9)
    devs = []
    for d in props["devices"]:
        s = smi.get(d["uuid"], {})
        devs.append({
            "uuid": d["uuid"], "name": d["name"], "cc": d["cc"], "sms": d["sms"], "warp": d["warp"],
            "max_threads_per_sm": d["max_threads_per_sm"], "regs_per_sm": d["regs_per_sm"],
            "smem_per_sm_bytes": d["smem_per_sm_bytes"], "smem_per_block_optin_bytes": d["smem_per_block_optin_bytes"],
            "l2_bytes": d["l2_bytes"], "vram_bytes": d["vram_bytes"], "bus_width_bits": d["bus_width_bits"],
            "sm_clock_max_hz": int(float(s["clocks.max.sm"]) * 1e6) if s.get("clocks.max.sm") else None,
            "mem_clock_max_hz": int(float(s["clocks.max.mem"]) * 1e6) if s.get("clocks.max.mem") else None,
            "pci": d["pci"], "integrated": bool(d["integrated"]),
            "tpcs": tpcs(d["sms"], d["cc"]), "tpcs_source": "arch-table: 2 SMs per TPC (Pascal..Blackwell)",
            "isa": {"dp4a": d["cc"] >= [6, 1], "tensor_cores": tensor_cores(d["name"], d["cc"]),
                    "bf16": d["cc"] >= [8, 0], "fp8": d["cc"] >= [8, 9]},
        })
    return devs, smi, props


def tpcs(sms, cc):
    """CUDA does not report TPCs; every NVIDIA architecture from Pascal (6.x) to Blackwell has 2 SMs per TPC."""
    if cc < [6, 0] or sms % 2:
        raise RuntimeError(f"TPC layout unknown for cc {cc} with {sms} SMs: declare it in the profile")
    return sms // 2


# sm_7.5 (Turing) contains both TU10x parts (tensor cores) and TU116 / TU117 parts (none); CUDA exposes no property
# for it, so sm_7.5 is decided by this table and an unknown sm_7.5 name is an error (fail loudly, DESIGN §0).
TU_NO_TC = r"GTX 16\d\d|MX\s?[45]\d0|Quadro T(400|600|1000|1200|2000)\b|\bT(400|550|600|1000|1200)\b"
TU_TC = r"RTX 20\d\d|TITAN RTX|Quadro RTX|\bT4\b|RTX [3-8]000\b|RTX 2080|Tesla T4"


def tensor_cores(name, cc):
    if cc < [7, 0]:
        return False
    if cc != [7, 5]:
        return True  # Volta 7.0 / 7.2 and every Ampere+ part have tensor cores
    if re.search(TU_NO_TC, name):
        return False
    if re.search(TU_TC, name):
        return True
    raise RuntimeError(f"sm_75 device {name!r}: tensor-core presence unknown; add it to detect.TU_NO_TC / TU_TC")


def _field(pattern: str, text: str, what: str) -> str:
    """The first group of a required /proc field; a missing one is named (not an AttributeError on None)."""
    m = re.search(pattern, text, re.M)
    if m is None:
        raise RuntimeError(f"{what} not found")
    return m.group(1)


def cpus():
    info = Path("/proc/cpuinfo").read_text()
    flags = set(_field(r"^flags\s*:\s*(.*)$", info, "/proc/cpuinfo flags").split())
    model = _field(r"^model name\s*:\s*(.*)$", info, "/proc/cpuinfo model name").strip()
    micro = re.search(r"^microcode\s*:\s*(.*)$", info, re.M)
    lscpu = {e["field"].rstrip(":"): e["data"] for e in json.loads(_run(["lscpu", "-J"]))["lscpu"]}
    nodes = sorted(p.name for p in Path("/sys/devices/system/node").glob("node[0-9]*"))
    caches = {}
    for c in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
        lvl, typ = (c / "level").read_text().strip(), (c / "type").read_text().strip()
        size = (c / "size").read_text().strip()
        caches[f"L{lvl}{'' if typ == 'Unified' else typ[0].lower()}"] = int(size[:-1]) * 1024 if size.endswith("K") else int(size)
    threads = int(lscpu.get("CPU(s)", os.cpu_count()))
    tpc = int(lscpu.get("Thread(s) per core", 1))
    return [{
        "model": model, "microcode": micro.group(1).strip() if micro else None,
        "threads": threads, "cores": threads // tpc, "threads_per_core": tpc, "numa_nodes": len(nodes) or 1,
        "caches_bytes": caches,
        "isa": {k: k in flags for k in ("avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx_vnni", "amx_tile")},
    }]


def ram_bytes():
    return int(_field(r"^MemTotal:\s+(\d+) kB", Path("/proc/meminfo").read_text(), "/proc/meminfo MemTotal")) * 1024


def governor():
    try:
        return Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        return None


def thermal_state():
    try:
        return Path("/run/thermalctl.status").read_text().strip()
    except OSError:
        return None


REQUIRED_CONDITIONS = ("governor", "power_limit_w", "pcie_width_current")  # change calibration -> stale (Codex 19 #3)
# Not required: pcie_gen_current (the link downclocks to gen 1 at idle) and the thermalctl mode (changes with load);
# both are recorded per run as observed state variables instead.


def snapshot():
    """ONE detection pass; fingerprint and static profile are both derived from it (Codex 19 #10)."""
    gs, smi, props = gpus()
    return {"gpus": gs, "smi": smi, "props": props, "cpus": cpus(), "policy": policy_mod.current(), "ram": ram_bytes()}


def fingerprint(snap=None):
    """Split cache key (R4): identity / software / policy must match for reuse; conditions are validated, not keyed."""
    snap = snap or snapshot()
    gs, smi, props, cs, pol = snap["gpus"], snap["smi"], snap["props"], snap["cpus"], snap["policy"]
    identity = {"gpus": [{k: g[k] for k in ("uuid", "name", "cc", "sms", "vram_bytes")} for g in gs],
                "vbios": [smi.get(g["uuid"], {}).get("vbios_version") for g in gs],
                # installed RAM in whole GiB: MemTotal moves by kilobytes between boots (kernel reservations), which made
                # an exact byte count break the profile match after a reboot (2026-10-04); the tier keeps exact bytes
                "cpu": cs[0]["model"], "ram_gib": round(snap["ram"] / 2**30),
                "pcie_max": [[smi.get(g["uuid"], {}).get("pcie.link.gen.max"), smi.get(g["uuid"], {}).get("pcie.link.width.max")]
                             for g in gs]}
    software = {"driver": next(iter(smi.values()), {}).get("driver_version"), "cuda_runtime": props.get("cuda_runtime"),
                "kernel": platform.release(), "cpu_microcode": cs[0]["microcode"]}
    conditions = {"governor": governor(), "power_limit_w": [smi.get(g["uuid"], {}).get("power.limit") for g in gs],
                  "pcie_gen_current": [smi.get(g["uuid"], {}).get("pcie.link.gen.current") for g in gs],
                  "pcie_width_current": [smi.get(g["uuid"], {}).get("pcie.link.width.current") for g in gs],
                  "thermal_policy": (thermal_state() or "").split(" ")[0] or None}
    return {"identity": identity, "software": software, "policy": pol, "conditions": conditions,
            "_digests": {k: digest(v) for k, v in (("identity", identity), ("software", software), ("policy", pol))}}


def static_profile(snap=None):
    """Detected devices / tiers / links / policy (no measurements)."""
    snap = snap or snapshot()
    gs, smi, cs, pol = snap["gpus"], snap["smi"], snap["cpus"], snap["policy"]

    def usable(cap_total):  # the cap counts total used VRAM; the margin keeps a plan strictly below it (Codex 19 #1)
        cap = min(cap_total, pol["vram_cap_bytes"]) if pol.get("vram_cap_bytes") is not None else cap_total
        return max(0, cap - pol["vram_margin_bytes"])
    tiers = [{"id": f"gpu{i}.vram", "device": g["uuid"], "capacity_bytes": g["vram_bytes"], "usable_bytes": usable(g["vram_bytes"])}
             for i, g in enumerate(gs)]
    tiers.append({"id": "host.dram", "device": "cpu0", "capacity_bytes": snap["ram"], "usable_bytes": snap["ram"]})
    links = [{"from": "host.dram", "to": f"gpu{i}.vram", "kind": "pcie",
              "gen_current": int(smi[g["uuid"]]["pcie.link.gen.current"]), "gen_max": int(smi[g["uuid"]]["pcie.link.gen.max"]),
              "width_current": int(smi[g["uuid"]]["pcie.link.width.current"]),
              "width_max": int(smi[g["uuid"]]["pcie.link.width.max"])} for i, g in enumerate(gs)]
    return {"devices": {"gpus": gs, "cpus": cs}, "memory_tiers": tiers, "links": links, "policy": pol}
