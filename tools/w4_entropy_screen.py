#!/usr/bin/env python3
"""Shannon-bound screen for exact/lossless compression of serialized W4 codes.

This does not propose a CUDA format.  It computes an impossible best-case byte
bound from actual code histograms so variable-rate decoding can be rejected
before implementation when even entropy coding cannot reach the speed target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np


ALIGN = 256


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def category(name: str) -> str:
    if name == "lm_head":
        return "lm_head"
    return name.rsplit(".", 1)[-1]


def entropy(hist: np.ndarray) -> float:
    p = hist[hist > 0].astype(np.float64)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--measured-tok-s", type=float, required=True)
    ap.add_argument("--target-tok-s", type=float, default=500.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.measured_tok_s <= 0 or args.target_tok_s <= 0:
        ap.error("throughputs must be positive")
    path = args.model.resolve()
    with path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if mm[:8] != b"CBIN0001":
            raise RuntimeError("not a CBIN0001 artifact")
        header_len = struct.unpack("<Q", mm[8:16])[0]
        header = json.loads(mm[16:16 + header_len])
        blob = 16 + header_len
        blob += -blob % ALIGN
        tensors, linears = header["tensors"], header["linears"]
        global_hist = np.zeros(16, np.int64)
        by_category: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(16, np.int64))
        tensor_rows = []
        w4_payload = 0
        executed_bytes = 0
        for name, linear in linears.items():
            prefix = name + "."
            stored = sum(int(t["nbytes"]) for n, t in tensors.items() if n.startswith(prefix))
            if name != "embed":
                executed_bytes += stored
            if int(linear["bits"]) != 4:
                continue
            t = tensors[name + ".qweight"]
            raw = np.frombuffer(mm, dtype=np.uint8, count=int(t["nbytes"]), offset=blob + int(t["offset"]))
            hist = np.bincount(raw & 15, minlength=16).astype(np.int64)
            hist += np.bincount(raw >> 4, minlength=16).astype(np.int64)
            weights = int(linear["n"]) * int(linear["k"])
            if int(hist.sum()) != weights or int(t["nbytes"]) * 2 != weights:
                raise RuntimeError(f"{name}: W4 payload/code count mismatch")
            h = entropy(hist)
            tensor_rows.append({"name": name, "category": category(name), "weights": weights,
                                "payload_bytes": int(t["nbytes"]), "entropy_bits_per_weight": h,
                                "histogram": hist.tolist()})
            global_hist += hist
            by_category[category(name)] += hist
            w4_payload += int(t["nbytes"])
            del raw

        global_h = entropy(global_hist)
        global_ideal = int(global_hist.sum()) * global_h / 8.0
        per_tensor_ideal = sum(row["weights"] * row["entropy_bits_per_weight"] / 8.0 for row in tensor_rows)
        fixed_bytes = executed_bytes - w4_payload
        global_total = fixed_bytes + global_ideal
        tensor_total = fixed_bytes + per_tensor_ideal
        required_total = executed_bytes * args.measured_tok_s / args.target_tok_s
        required_payload = required_total - fixed_bytes
        required_bpw = required_payload * 8.0 / int(global_hist.sum())
        report = {
            "schema": "carthage.w4_lossless_entropy_screen.v1",
            "classification": "calculated impossible Shannon bounds; no decoder cost or random-access metadata",
            "model": str(path), "model_sha256": sha256(path),
            "measured_tok_s": args.measured_tok_s, "target_tok_s": args.target_tok_s,
            "executed_serialized_bytes": executed_bytes, "w4_payload_bytes": w4_payload,
            "fixed_non_w4_payload_bytes": fixed_bytes, "w4_weights": int(global_hist.sum()),
            "global_histogram": global_hist.tolist(), "global_entropy_bpw": global_h,
            "per_category": {name: {"weights": int(hist.sum()), "entropy_bpw": entropy(hist),
                                     "histogram": hist.tolist()} for name, hist in sorted(by_category.items())},
            "global_shannon_payload_bytes": global_ideal,
            "per_tensor_shannon_payload_bytes": per_tensor_ideal,
            "global_shannon_executed_bytes": global_total,
            "per_tensor_shannon_executed_bytes": tensor_total,
            "ideal_proportional_tok_s_global": args.measured_tok_s * executed_bytes / global_total,
            "ideal_proportional_tok_s_per_tensor": args.measured_tok_s * executed_bytes / tensor_total,
            "required_executed_bytes_for_target_under_proportional_model": required_total,
            "required_w4_payload_bpw": required_bpw,
            "target_possible_at_shannon_bound": tensor_total <= required_total,
            "limitations": [
                "Shannon entropy excludes codebooks, block offsets, padding and random access",
                "proportional speed assumes every saved byte converts directly to wall-time reduction",
                "real entropy decoding consumes instructions and may reduce coalescing/occupancy",
            ],
            "tensors": tensor_rows,
        }
        mm.close()
    out = args.out.resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in (
        "executed_serialized_bytes", "w4_payload_bytes", "global_entropy_bpw",
        "per_tensor_shannon_executed_bytes", "ideal_proportional_tok_s_per_tensor",
        "required_w4_payload_bpw", "target_possible_at_shannon_bound")}, sort_keys=True))


if __name__ == "__main__":
    main()
