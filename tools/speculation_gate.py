#!/usr/bin/env python3
"""Calculate speculative-decoding acceptance gates from measured verifier costs.

This deliberately does not estimate verifier latency from a dense/non-dense
split.  It consumes the native ``carthage-native rowcost`` output so every gate
is tied to the actual multi-row CUDA path on the target GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


ROW_RE = re.compile(r"^rows\s+(\d+) \(verify\):\s+([0-9.]+) ms")


def parse_rowcost(text: str) -> dict[int, float]:
    rows: dict[int, float] = {}
    for line in text.splitlines():
        match = ROW_RE.match(line.strip())
        if match:
            row, latency = int(match.group(1)), float(match.group(2))
            if row in rows:
                raise ValueError(f"duplicate verifier row count {row}")
            rows[row] = latency
    if not rows:
        raise ValueError("no verifier measurements found")
    if any(row < 1 or not math.isfinite(ms) or ms <= 0 for row, ms in rows.items()):
        raise ValueError("invalid verifier measurement")
    return rows


def geometric_tokens(alpha: float, drafts: int) -> float:
    """Expected emitted tokens for a chain under constant conditional acceptance.

    One target token is always emitted; draft i is emitted only when every draft
    through i was accepted, hence 1 + alpha + ... + alpha**drafts.
    """
    if not 0.0 <= alpha <= 1.0 or drafts < 0:
        raise ValueError("alpha must be in [0,1] and drafts nonnegative")
    return sum(alpha**i for i in range(drafts + 1))


def alpha_for_tokens(tokens: float, drafts: int) -> float | None:
    if drafts < 1 or not math.isfinite(tokens) or tokens <= 0:
        raise ValueError("invalid token requirement")
    if tokens > drafts + 1:
        return None
    if tokens <= 1:  # the always-emitted target token already suffices
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) * 0.5
        if geometric_tokens(mid, drafts) < tokens:
            lo = mid
        else:
            hi = mid
    return hi


def gates(rowcost: dict[int, float], target_tok_s: float, target_step_ms: float,
          draft_fraction: float) -> list[dict]:
    if target_tok_s <= 0 or target_step_ms <= 0 or draft_fraction < 0:
        raise ValueError("invalid target or draft cost")
    result = []
    for rows, verify_ms in sorted(rowcost.items()):
        drafts = rows - 1
        if drafts < 1:
            continue
        modes = {
            "zero": 0.0,
            "autoregressive": drafts * draft_fraction * target_step_ms,
            "one_pass_block": draft_fraction * target_step_ms,
        }
        entry = {"drafts": drafts, "verifier_rows": rows, "verify_ms": verify_ms, "modes": {}}
        for name, draft_ms in modes.items():
            required = target_tok_s * (verify_ms + draft_ms) / 1000.0
            entry["modes"][name] = {
                "draft_ms": draft_ms,
                "required_tokens_per_pass": required,
                "constant_conditional_alpha": alpha_for_tokens(required, drafts),
                "possible": required <= drafts + 1,
            }
        result.append(entry)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rowcost", type=Path, help="captured carthage-native rowcost output")
    ap.add_argument("--target-tok-s", type=float, default=500.0)
    ap.add_argument("--target-step-ms", type=float, required=True,
                    help="one target step used to interpret --draft-fraction")
    ap.add_argument("--draft-fraction", type=float, default=0.056,
                    help="draft pass/step cost as a fraction of one target step")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    measured = parse_rowcost(args.rowcost.read_text())
    report = {
        "classification": "calculated from measured verifier wall latency",
        "rowcost_path": str(args.rowcost),
        "target_tok_s": args.target_tok_s,
        "target_step_ms": args.target_step_ms,
        "draft_fraction": args.draft_fraction,
        "gates": gates(measured, args.target_tok_s, args.target_step_ms, args.draft_fraction),
        "caveat": "constant_conditional_alpha is only a summary; acceptance must be measured as a prefix distribution",
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
