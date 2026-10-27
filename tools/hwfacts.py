"""One resolved hardware profile per process for the tools (docs/phase4/DESIGN.md §10 R4, P4-1b).

  hwfacts.profile()          the resolved Profile (tools/hwprofile.resolve), cached; inject another with set_profile()
  hwfacts.legacy_json(path)  a pre-Phase-4 constant file's data, served from the profile's verbatim copy. If the file on
                             disk exists and differs from the migrated copy, it refuses (constants changed without
                             re-migration). The certified scenarios keep exactly these values (§11 S7).
                             Another machine has no legacy block: it reads ITS OWN calibration record instead
                             (tools/hardware_profiles/calibrated/<machine key[:16]>/<stem>.json, written by the fit scripts
                             through save_calibration - python3 -m hwprofile.calibrate runs them), else refuses (M1 / M2).
  hwfacts.sms(), vram_usable_mib(), ...   execution facts
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import hwprofile

_PROFILE = None
CALIB = Path(__file__).parent / "hardware_profiles/calibrated"
_CALIB_STORE = None  # set by use_calibration_store(): read / write the calibration store even where a legacy block exists


def set_profile(p):
    global _PROFILE
    _PROFILE = p


def profile():
    global _PROFILE
    if _PROFILE is None:
        _PROFILE = hwprofile.resolve()
    return _PROFILE


def use_calibration_store(store=CALIB, workdir=None):
    """Treat this machine as a new one: legacy blocks are ignored, constants come from / go to `store` (hwprofile.calibrate
    --as-new-machine, which re-derives the laptop's constants to check the pipeline; tests). `workdir`: where this
    calibration's measurements live (calib_input maps the fit scripts' results/ inputs into it)."""
    global _CALIB_STORE, _CALIB_WORK
    _CALIB_STORE = None if store is None else Path(store)
    _CALIB_WORK = None if workdir is None else Path(workdir)


_CALIB_WORK = None
# hwprofile.calibrate hands calibration mode to its measurement subprocesses (pass_decomp, cpu_cal, ...) through the
# environment, so a child never writes into the frozen results/ while a calibration runs
if __import__("os").environ.get("CARTHAGE_CALIB_WORKDIR"):
    _CALIB_WORK = Path(__import__("os").environ["CARTHAGE_CALIB_WORKDIR"])
    _CALIB_STORE = CALIB


def calib_input(rel):
    """A fit script's input path: the frozen laptop evidence (results/...) normally; during a calibration run the same
    relative path under the calibration's workdir (results/X -> WORK/X), so a new machine's fits read ITS measurements
    and the laptop's evidence is never overwritten."""
    p = Path(rel)
    if _CALIB_WORK is None:
        return p
    parts = p.parts[p.parts.index("results") + 1:] if "results" in p.parts else p.parts
    return _CALIB_WORK.joinpath(*parts)


def _legacy_block(stem):
    if _CALIB_STORE is not None:
        return None
    return (profile().data.get("legacy") or {}).get(stem)


def calibration_path(stem):
    from hwprofile.tuning import machine_key
    return (_CALIB_STORE or CALIB) / machine_key(profile())[:16] / f"{stem}.json"


def legacy_json(path):
    p = Path(path)
    blk = _legacy_block(p.stem)
    if blk is not None:
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != blk["sha256"]:
            raise hwprofile.ProfileError(f"{p} differs from the profile's migrated copy: re-run hwprofile.migrate")
        return json.loads(blk["text"])
    rec_path = calibration_path(p.stem)
    if not rec_path.exists():
        raise hwprofile.ProfileError(f"no {p.stem} constants for this machine: no legacy block (laptop only, M1) and no "
                                     f"calibration record {rec_path} - calibrate this machine (gpu:tools/hwprofile/calibrate.py, not carried here)")
    from hwprofile.tuning import machine_key
    rec = json.loads(rec_path.read_text())
    if rec.get("profile_key") != machine_key(profile()) or rec.get("stem") != p.stem:
        raise hwprofile.ProfileError(f"{rec_path}: calibration record of another machine / constant file")
    return rec["data"]


def save_calibration(path, out, inputs=None):
    """Where a fit script writes its constants: the laptop (legacy block present) keeps writing the legacy file in tools/
    (then hwprofile.migrate, as before); any other machine - or use_calibration_store() - gets its own record."""
    p = Path(path)
    if _legacy_block(p.stem) is not None:
        p.write_text(json.dumps(out, indent=1))
        return p
    from hwprofile.tuning import machine_key
    from hwprofile.probe import write_atomic
    dest = calibration_path(p.stem)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(dest, {"profile_key": machine_key(profile()), "stem": p.stem, "data": out, "inputs": inputs,
                        "date": datetime.now().isoformat(timespec="seconds"), "provenance": "calibrated on this machine"})
    return dest


def sms(gpu=0):
    return profile().gpu(gpu)["sms"]


def tpcs(gpu=0):
    """TPC count: a profile fact (detect.tpcs, provenance recorded). Used by the O4 inventory model's quantize step."""
    return profile().require("devices", "gpus", gpu, "tpcs")


def vram_usable_mib(gpu=0):
    """Planner capacity: min(VRAM, policy cap) - margin, in MiB (float, like the legacy planner arithmetic)."""
    tier = next(t for t in profile().require("memory_tiers") if t["id"] == f"gpu{gpu}.vram")
    return tier["usable_bytes"] / 2**20


def vram_cap_mib():
    cap = profile().policy("vram_cap_bytes")
    if cap is None:
        raise hwprofile.ProfileError("no VRAM cap declared on this machine")
    return float(cap) / 2**20


def vram_margin_mib():
    return float(profile().policy("vram_margin_bytes")) / 2**20


def require_fitted_sms(fitted, what):
    """FOUND_ISSUES M3: constants fitted on a GPU with `fitted` SMs must not be combined with another GPU's live SM count
    (wave structure from the new GPU, coefficients from the old one) - refuse, re-calibrate on this GPU."""
    live = sms()
    if fitted is not None and int(fitted) != int(live):
        raise hwprofile.ProfileError(f"{what}: constants fitted at {fitted} SMs, this GPU has {live} - re-calibrate "
                                     f"them on this machine")
