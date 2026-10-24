"""Policy resolver (P4-1a, DESIGN §11 S2): environment rules that are not hardware facts.

On this laptop: the user's VRAM watchdog (~/.local/bin/vram-watchdog.sh) kills GPU processes above a total-VRAM
threshold; that threshold IS the usable VRAM cap. The idle baseline (desktop + driver) is a measured environment value.
Each value records where it came from. A missing policy source is an explicit "no cap" only when declared via
CARTHAGE_POLICY_NO_VRAM_CAP=1; otherwise the resolver refuses (execution needs declared policy, R4).
"""
import os
import re
from pathlib import Path

MIB = 1 << 20
WATCHDOG = Path.home() / ".local/bin/vram-watchdog.sh"
# The certified VRAM gate's margin: predict_mib + 20 <= cap (tools/cert_retest.py, retest R1). Declared policy of THIS
# machine's certification, recorded with its source; other machines must declare their own (CARTHAGE_VRAM_MARGIN_MIB).
LEGACY_MARGIN = (20, "legacy-policy:tools/cert_retest.py VRAM gate (+20 MiB)")


def watchdog_cap_mib(path=WATCHDOG):
    """The watchdog's own declaration: KILL_MB="${VRAM_KILL_MB:-<default>}" (MiB, compared to total used VRAM).
    Any other format is an error: the script changed and this parser must be updated, not guessed."""
    m = re.search(r'^KILL_MB="\$\{VRAM_KILL_MB:-(\d+)\}"', path.read_text(), re.M)
    if not m:
        raise ValueError(f"{path}: KILL_MB declaration not found (watchdog format changed?)")
    return int(os.environ.get("VRAM_KILL_MB", m.group(1)))


def _positive(name, v):
    if v <= 0:
        raise ValueError(f"{name} must be > 0 MiB, got {v}")
    return v


def margin():
    if os.environ.get("CARTHAGE_VRAM_MARGIN_MIB"):
        return _positive("CARTHAGE_VRAM_MARGIN_MIB", int(os.environ["CARTHAGE_VRAM_MARGIN_MIB"])), "override:CARTHAGE_VRAM_MARGIN_MIB"
    if WATCHDOG.exists():  # this machine's certified setup
        return LEGACY_MARGIN
    raise RuntimeError("VRAM margin undeclared: set CARTHAGE_VRAM_MARGIN_MIB")


def current():
    if os.environ.get("CARTHAGE_VRAM_CAP_MIB"):
        cap, src = _positive("CARTHAGE_VRAM_CAP_MIB", int(os.environ["CARTHAGE_VRAM_CAP_MIB"])), "override:CARTHAGE_VRAM_CAP_MIB"
    elif WATCHDOG.exists():
        cap, src = _positive("watchdog KILL_MB", watchdog_cap_mib()), f"watchdog:{WATCHDOG}"
    elif os.environ.get("CARTHAGE_POLICY_NO_VRAM_CAP") == "1":
        cap, src = None, "declared-none"
    else:
        raise RuntimeError("VRAM policy undeclared: no watchdog found; set CARTHAGE_VRAM_CAP_MIB or "
                           "CARTHAGE_POLICY_NO_VRAM_CAP=1")
    m, msrc = margin()
    return {"vram_cap_bytes": cap * MIB if cap is not None else None, "vram_cap_source": src,
            "vram_margin_bytes": m * MIB, "vram_margin_source": msrc}
