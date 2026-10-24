"""Calibrate THIS machine (FOUND_ISSUES M2): measure, then refit every constant file the cost / attention / inventory /
p95 / v4 models read, into this machine's calibration store (hwfacts.save_calibration; the laptop's legacy files are
never touched). Order and inputs: docs/SECOND_HARDWARE_PROTOCOL.md §2 and tools/calib/.

  python3 -m hwprofile.calibrate status [--as-new-machine]        per constant file: legacy / calibrated / MISSING
  python3 -m hwprofile.calibrate measure [--as-new-machine] [--only S,..]   GPU steps (takes the measuring lock once)
  python3 -m hwprofile.calibrate fit [--as-new-machine] [--only S,..]       CPU fits, in dependency order
  python3 -m hwprofile.calibrate all [--as-new-machine]                     measure, then fit

--as-new-machine (the laptop's pipeline check): ignore the legacy blocks, write into tools/hardware_profiles/calibrated/
and the workdir results/calibration/<machine key[:16]>/ exactly as another machine would; then
`python3 -m hwprofile.compare tools/hardware_profiles/calibrated` lists every constant against the frozen one.
Model-empirical inputs transfer as-is (routing popularity: results/v4/routing_qwen_p_train.json, protocol amendment).
GPU minutes on the laptop (estimates from the original runs): probe 10, gemv 25, attn 2, vprof 15, vram 3,
pass_decomp 45-60, cpu_cal 27, p95 50 -> ~3 h.
"""
import argparse
import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import hwfacts  # noqa: E402

PY = sys.executable
STEMS = ["hardware_gtx1650", "attn_model_constants", "attn_model_a2_constants", "inventory_constants",
         "inventory_o3_constants", "inventory_o4_constants", "gemv_insitu_constants", "gemv_g2_constants",
         "gemv_g3_constants", "hardware_gtx1650_v4", "p95_model_constants"]


def workdir():
    from .tuning import machine_key
    return ROOT / "results/calibration" / machine_key(hwfacts.profile())[:16]


def activate(as_new):
    """Calibration mode: inputs from the workdir, outputs to the store. A machine WITH legacy constants (the laptop:
    certified evidence) is calibrated only on request (--as-new-machine); its legacy files stay untouched either way."""
    if not as_new and (hwfacts.profile().data.get("legacy") or {}):
        raise SystemExit("calibrate: this machine carries legacy (certified) constants - pass --as-new-machine to run the "
                         "pipeline check into the calibration store; the legacy files are never rewritten")
    w = workdir()
    w.mkdir(parents=True, exist_ok=True)
    hwfacts.use_calibration_store(hwfacts.CALIB, workdir=w)
    if as_new:
        print(f"calibrate: --as-new-machine - legacy constants ignored, store {hwfacts.CALIB}, workdir {w}")
    return w


# ---------------------------------------------------------------- measure (GPU)
def measure_steps(w):
    calib = TOOLS / "calib"
    sets = json.loads((calib / "pass_decomp_set.json").read_text())
    cfgs = w / "v4/pass_decomp/configs_calibration.json"
    return [
        ("probe", [[PY, "-m", "hwprofile.probe", "--full"]], TOOLS),
        ("gemv", [[PY, str(calib / "gemv_capture.py"), str(w)]], ROOT),
        ("attn", [[PY, str(calib / "attn_sweep.py"), str(w)]], ROOT),
        ("vprof", [[PY, str(calib / "vprof_capture.py"), str(w)]], ROOT),
        ("vram", [[PY, str(calib / "vram_v3.py"), str(w)]], ROOT),
        ("pass_decomp", [["WRITE", str(cfgs), json.dumps(sets["configs"])],
                         [PY, str(TOOLS / "pass_decomp.py"), "run", str(cfgs)],
                         [PY, str(TOOLS / "pass_decomp.py"), "report"]], ROOT),
        ("cpu_cal", [[PY, str(TOOLS / "cpu_cal.py"), "run", "2"], [PY, str(TOOLS / "cpu_cal.py"), "report"]], ROOT),
        ("p95", [[PY, str(calib / "p95_runs.py"), "run", str(w)]], ROOT),
    ]


def measure(as_new, only):
    import measuring_lock
    w = activate(as_new)
    with measuring_lock.measuring("hwprofile.calibrate measure"):
        # built INSIDE the lock: measuring() sets CARTHAGE_GPU_LOCK_HELD, so a child that locks itself (gemv_capture)
        # nests instead of being refused as busy (rc 75 - FOUND_ISSUES #56, the 2026-10-18 laptop run)
        env = dict(__import__("os").environ, CARTHAGE_CALIB_WORKDIR=str(w))  # hwfacts: children write into the workdir
        for name, cmds, cwd in measure_steps(w):
            if only and name not in only:
                continue
            print(f"== measure {name}", flush=True)
            for c in cmds:
                if c[0] == "WRITE":
                    Path(c[1]).parent.mkdir(parents=True, exist_ok=True)
                    Path(c[1]).write_text(c[2])
                    continue
                r = subprocess.run(c, cwd=cwd, env=env)
                if r.returncode:
                    raise SystemExit(f"calibrate: step {name} failed (rc {r.returncode}): {' '.join(c)}")


# ---------------------------------------------------------------- fit (CPU)
def _quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a)


def assemble_hw(w):
    """Cost model v3's hardware block (the frozen hardware_gtx1650.json schema) from this machine's measurements."""
    from calib import hw_simple, mla_attention
    import vprof_analyze as va
    prof = hwfacts.profile()
    meas = prof.data.get("measured") or {}

    def rec(k):
        if k not in meas:
            raise SystemExit(f"calibrate: profile record {k} missing - run `calibrate measure --only probe`")
        return meas[k]["value"]
    gemv = json.loads((w / "gemv_section.json").read_text())
    tv = _quiet(va.calib, str(w / "vprof"), ["llama3.2-1b-gptq-had-v8-head4", "qwen2.5-1.5b-gptq-had-v8-head4",
                                             "qwen2.5-3b-gptq-had-v8-head4", "smollm2-360m-mix"])
    mla = _quiet(mla_attention.fit, str(w / "vprof_mla"))["mla_attention"]
    vram = json.loads((w / "calib/vram_v3.json").read_text())["vram_v3"]
    raw = (Path(prof.source).parent / "raw" / prof_key()[:16] / "cpu_expert_kernel.txt").read_text()
    samples = hw_simple.parse_fullprobe_log(raw)
    groups = sorted({k[len("full.cpu_expert_bw_g"):].split("_")[0] for k in meas if k.startswith("full.cpu_expert_bw_g")},
                    key=int)
    return {
        "device": " / ".join(str(v) for v in prof.require("fingerprint", "identity").values())[:200],
        "gemv": gemv,
        "attention": dict(tv["attention"], calib_ctx=300, ctx_exp=0.0, provenance="implementation-empirical",
                          source=f"tools/vprof_analyze.py calib {w / 'vprof'} (tools/calib/vprof_capture.py)"),
        "other_per_layer": dict(tv["other_per_layer"], provenance="implementation-empirical",
                                source=f"tools/vprof_analyze.py calib {w / 'vprof'}"),
        "cpu": {"dram_bw_bytes_s": hw_simple.dram_bw_bytes_s(samples), "provenance": "kernel",
                "source": "build/bwtest experts alone, g128 sym0+sym1 median (hwprofile.probe --full)"},
        "pcie": {"h2d_bytes_s": rec("pcie.host_to_gpu_pinned"), "provenance": "hardware",
                 "source": "hwprofile.probe --quick: pcie / host->gpu pinned"},
        "pass_fixed_s": 0.0,
        "provenance_classes": {"hardware": "device property measured by a probe",
                               "kernel": "property of one Carthage kernel on this device, measured in isolation",
                               "implementation-empirical": "engine-level term measured on specific models' traces"},
        "mla_attention": {"t_fixed_s": mla["t_fixed_s"], "t_headdim_row_s": mla["t_headdim_row_s"],
                          "provenance": "implementation-empirical",
                          "source": f"tools/calib/mla_attention.py {w / 'vprof_mla'} (stored in the frozen x1e-3 units, "
                                    "costmodel.MLA_ROW_UNITS)"},
        "moe_handoff": {"gpu_layer_s": rec("full.handoff_gpu_layer"), "cpu_layer_s": rec("full.handoff_cpu_layer"),
                        "cpu_layer_row_s": rec("full.handoff_cpu_layer_row"), "provenance": "hardware+implementation",
                        "source": "build/handoff_probe (hwprofile.probe --full)"},
        "cpu_v3": {"bw_bytes_s": {gg: {"asym": rec(f"full.cpu_expert_bw_g{gg}_asym"),
                                       "sym": rec(f"full.cpu_expert_bw_g{gg}_sym")}
                                  for gg in groups},
                   "t_row_per_mac_s": {gg: rec(f"full.cpu_expert_t_row_per_mac_g{gg}") for gg in groups},
                   "provenance": "kernel", "source": "build/bwtest group x symmetric x rows (hwprofile.probe --full)"},
        "vram_v3": vram,
    }


def prof_key():
    from .tuning import machine_key
    return machine_key(hwfacts.profile())


def fit_steps(w):
    import attn_model as am
    import calibrate_v4
    import gemv_insitu as gi
    import gemv_per_launch as gpl
    import inventory_model as im
    import p95_model as pm
    from calib import quantize_per_launch as qpl
    import cpu_cal
    return [
        ("hardware", lambda: hwfacts.save_calibration(TOOLS / "hardware_gtx1650.json", assemble_hw(w),
                                                      inputs=[str(w)])),
        ("attn_a1", am.fit), ("attn_a2", am.fit_a2),
        ("quantize", qpl.main), ("inventory_o2", im.fit), ("inventory_o3", im.fit_o3), ("inventory_o4", im.fit_o4),
        ("gemv_g1", gi.fit), ("gemv_per_launch", gpl.main), ("gemv_g2", gi.fit_g2), ("gemv_g3", gi.fit_g3),
        ("cpu_cal_report", cpu_cal.report), ("v4", calibrate_v4.main), ("p95", pm.fit),
    ]


def fit(as_new, only):
    w = activate(as_new)
    for name, f in fit_steps(w):
        if only and name not in only:
            continue
        print(f"== fit {name}", flush=True)
        _quiet(f)


def status(as_new):
    if as_new:
        activate(True)
    for s in STEMS:
        try:
            src = "legacy (laptop)" if hwfacts._legacy_block(s) is not None else None
            if src is None:
                p = hwfacts.calibration_path(s)
                src = f"calibrated {json.loads(p.read_text())['date']}" if p.exists() else "MISSING"
        except Exception as e:  # noqa: BLE001
            src = f"ERROR {e}"
        print(f"{s:28s} {src}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "measure", "fit", "all"])
    ap.add_argument("--as-new-machine", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = {s for s in a.only.split(",") if s}
    if a.cmd == "status":
        return status(a.as_new_machine)
    if a.cmd in ("measure", "all"):
        measure(a.as_new_machine, only if a.cmd == "measure" else set())
    if a.cmd in ("fit", "all"):
        if a.cmd == "all":  # Codex M2 #4: the probe rewrote the profile in a subprocess - reload it (and its facts)
            hwfacts.set_profile(None)
            from . import facts
            facts._CACHE.clear()
        fit(a.as_new_machine, only if a.cmd == "fit" else set())
    print("done - check with: python3 -m hwprofile.compare", hwfacts.CALIB)


if __name__ == "__main__":
    main()
