"""Carthage as a Claude Code backend, tests first (research/n5/results/claude_backend/tests_first.md): the shared marker
of the tests written before the native POST /v1/messages endpoint (design: research/n5/results/claude_backend/
design.md). The pattern is tests/g208_pending.py's: a pending test first checks for the code it needs and
raises MessagesPending only while that feature is absent; once the stage marker ("/v1/messages" in
native/server_main.cpp) is in, a missing part of a stage feature is a hard failure. `pending` makes exactly
MessagesPending an expected failure (strict): any other failure is a real one, and a pending test that passes (XPASS)
fails the run, so its marker is removed in the commit that implements it.

The XML tool-call family (Qwen3-Coder, design 3.3) is not a stage deliverable (it needs `macro`, `|items`, `|safe` in
native/chat_template.h first): its gate (`require_later`) stays pending until its own marker exists, whatever the
stage."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REASON = "native /v1/messages not implemented"


class MessagesPending(AssertionError):
    """The /v1/messages code this test needs is not there yet."""


pending = pytest.mark.xfail(strict=True, raises=MessagesPending, reason=REASON)

STAGE = ("native/server_main.cpp", "/v1/messages")  # the stage-wide marker: the route exists
SEAM = (("native/anthropic_map.h", ""), ("native/anthropic_map_main.cpp", ""), ("Makefile", "build/anthropic_map"))
XML = ("native/anthropic_map.h", "<function=")  # the XML family's parser (design 3.3), a later deliverable


def _has(path: str, needle: str) -> bool:
    p = ROOT / path
    return p.exists() and (not needle or needle in p.read_text())


def stage_in() -> bool:
    return _has(*STAGE)


def absent(msg: str) -> AssertionError:
    """MessagesPending before the stage lands, a hard failure after (no stage feature may be missing once it is in)."""
    if stage_in():
        return AssertionError(f"the stage is in ({STAGE[1]} in {STAGE[0]}) but {msg}")
    return MessagesPending(f"{REASON}: {msg}")


def require_feature(*parts: "tuple[str, str]") -> None:
    """Every part (path, needle; needle "" = the file exists) of one stage feature. Pending only while the feature is
    absent (no part present); once any part is there, a missing part is a real failure, not a pending one."""
    missing = [f"{path}: {needle or 'the file'}" for path, needle in parts if not _has(path, needle)]
    if len(missing) == len(parts):
        raise absent(f"none of {missing}")
    assert not missing, f"the feature is partly implemented, missing {missing}"


def require_server() -> None:
    """The route in native/server_main.cpp (the stage marker itself)."""
    if not stage_in():
        raise MessagesPending(f"{REASON}: {STAGE[0]} lacks {STAGE[1]!r}")


def require_seam() -> None:
    """The host-only driver of native/anthropic_map.h (design 3.2: pure functions, host-testable like chat_template.h)."""
    require_feature(*SEAM)


def require_later() -> None:
    """The XML tool-call family: pending until its parser exists (not part of the stage)."""
    if not _has(*XML):
        raise MessagesPending(f"{REASON}: the XML tool-call family ({XML[1]!r} in {XML[0]}) is a later deliverable")
