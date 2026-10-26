"""Refuse ambient engine switches (cloud review 2026-10-16, G2).

Copied 2026-10-26 verbatim from the historical tree's tools/env_guard.py (/home/anarchy/Dev/gpu @ deea3db).

The engine reads many CARTHAGE_* / CPUEXP_* switches that select an older code path (CARTHAGE_KV1=0, NQ1=0, PA1=0,
CF1=0, PIPELINE=0, ...). Tools pass os.environ through to both sides, so a switch left in the operator's shell makes a
certificate or an A/B test the old path - and pass. Measurement tools call check() first: any CARTHAGE_* / CPUEXP_*
variable not on the allow-list stops the run. Switches a tool sets ON PURPOSE are added by the tool to the child env,
never read from the shell.
"""
import os
import sys

# tool configuration, not engine switches
ALLOWED = {"CARTHAGE_GPU_LOCK_HELD", "CARTHAGE_GATE_BASE_CACHE", "CARTHAGE_GATE_FRESH_BASE", "CARTHAGE_GATE_DIGEST",
           "CARTHAGE_SOAKED",  # run.py / settle_7b.py soak protocol flag (regression review #3: the run.py guard refused it)
           "CARTHAGE_VRAM_CAP_MIB", "CARTHAGE_VRAM_MARGIN_MIB", "CARTHAGE_POLICY_NO_VRAM_CAP"}  # VRAM policy, not engine
# 2026-10-18 audit H4: OpenMP variables in the shell silently replace the engines' thread setup (they disable the
# binaries' L0 re-exec and the tuning entries) and also reach llama.cpp's libgomp - refused like engine switches
PREFIXES = ("CARTHAGE_", "CPUEXP_", "OMP_", "GOMP_")  # KMP_* only affect Intel / LLVM OpenMP (not libgomp): set by libs


def offending(env=None):
    env = os.environ if env is None else env
    return sorted(k for k in env if k.startswith(PREFIXES) and k not in ALLOWED)


def check(tool):
    bad = offending()
    if bad:
        sys.exit(f"{tool} REFUSED: ambient engine switches in the environment would reach both sides: "
                 + ", ".join(bad) + " - unset them (env -u ...) and rerun")  # names only (Codex G2 #8)
