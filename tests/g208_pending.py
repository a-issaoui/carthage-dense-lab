"""N5 G208 stage 1, tests first (research/n5/results/g208/tests_first.md): the shared marker of the tests written before
the engine change. A pending test first checks for the code it needs (a symbol, knob or mode named by the design,
research/n5/plans/2026-11-11_g208_stage1_design.md) and raises G208Pending only while that feature is absent - once
the gating symbol, knob or header exists, a missing part of the feature is a hard failure (require_feature). Every
gate's feature is a stage-1 deliverable of the design, so once the stage marker (CARTHAGE_BPTS_KV, design F.1) is in
the engine no gate is pending any more: a missing feature is then a hard failure too (round 5, the gate sweep).
`pending` makes exactly G208Pending an expected failure (strict, raises=G208Pending): any other failure is a real one,
and a pending test that passes (XPASS) fails the run, so its marker is removed in the commit that implements it."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REASON = "G208 stage 1 not implemented"
CBIN = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
BIN = ROOT / "build/carthage-bpts"
Q0A = ROOT / "research/n5/results/g208/q0a"


class G208Pending(AssertionError):
    """The stage-1 code this test needs is not there yet."""


pending = pytest.mark.xfail(strict=True, raises=G208Pending, reason=REASON)


STAGE = ("native/engine_bpts.cu", "CARTHAGE_BPTS_KV")  # the stage-wide marker: the engine reads the mode selector


def stage_in() -> bool:
    p = ROOT / STAGE[0]
    return p.exists() and STAGE[1] in p.read_text()


def absent(msg: str) -> AssertionError:
    """The error for a missing feature: G208Pending before the stage lands, a hard failure after (no stage-1 feature
    may be missing once CARTHAGE_BPTS_KV is in)."""
    if stage_in():
        return AssertionError(f"stage 1 is in ({STAGE[1]} in {STAGE[0]}) but {msg}")
    return G208Pending(f"{REASON}: {msg}")


def require(path: str, *needles: str) -> str:
    """The text of ROOT/path; absent() unless the file exists and holds every needle (whitespace-sensitive)."""
    p = ROOT / path
    if not p.exists():
        raise absent(f"{path} does not exist")
    text = p.read_text()
    missing = [n for n in needles if n not in text]
    if missing:
        raise absent(f"{path} lacks {missing}")
    return text


def require_feature(*parts: "tuple[str, str]") -> None:
    """Every part (path, needle; needle "" = the file exists) of one stage-1 feature. G208Pending only while the
    feature is absent (no part present); once any part is there, a missing part is a real failure, not a pending one."""
    def present(path: str, needle: str) -> bool:
        p = ROOT / path
        return p.exists() and (not needle or needle in p.read_text())
    missing = [f"{path}: {needle or 'the file'}" for path, needle in parts if not present(path, needle)]
    if len(missing) == len(parts):
        raise absent(f"none of {missing}")
    assert not missing, f"the feature is partly implemented, missing {missing}"


def require_kv_knob() -> None:
    """The mode selector CARTHAGE_BPTS_KV (design F.1) is read by the engine: the stage marker itself."""
    if not stage_in():
        raise G208Pending(f"{REASON}: {STAGE[0]} lacks {STAGE[1]}")
