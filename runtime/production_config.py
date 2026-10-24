"""Named runtime environments for measured Carthage artifacts.

CBIN stores weights, not launch-policy flags.  Apply a configuration before an
Engine/NativeDense constructor: the native constructor snapshots these values.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import MutableMapping


QWEN3_06B_ACCEPTED_ARTIFACT = "qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin"
QWEN3_06B_ACCEPTED_ENV = {
    "CARTHAGE_PAIR_SILUFUSE": "1",
    "CARTHAGE_O_RESFUSE": "1",
    "CARTHAGE_D_RESFUSE": "1",
    "CARTHAGE_HEAD_ARGMAX": "1",
    # The next two equal the engine defaults; they are listed so the measured configuration is explicit and an
    # inherited shell value cannot silently select a research head kernel (setdefault keeps caller values, though).
    "CARTHAGE_HEAD_NC": "2",
    "CARTHAGE_HEAD_ACTIVE_WARPS": "0",
}


def accepted_environment(model: str | Path) -> dict[str, str]:
    """Return the measured launch configuration for a known artifact."""
    if Path(model).name == QWEN3_06B_ACCEPTED_ARTIFACT:
        return dict(QWEN3_06B_ACCEPTED_ENV)
    return {}


def apply_accepted_environment(
    model: str | Path,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Set missing launch flags and return the effective known configuration.

    Explicit caller values win, allowing controlled A/B tests.  Call this before
    creating the native Engine; changing these variables afterwards has no effect.
    """
    target = os.environ if environ is None else environ
    expected = accepted_environment(model)
    for key, value in expected.items():
        target.setdefault(key, value)
    return {key: target[key] for key in expected}
