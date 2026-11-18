#!/usr/bin/env python3
"""N35 P11, the prediction [calc] of a whole qwen3_5_moe token (first written before the forward pass existed; the
second launch of the argmax added after the trace, README.md): launches,
syncs, bytes and device allocations of the tiny model of tests/test_native_q35_tiny.py (tests/q35_dn.py TINY), and
the launches and syncs of a KAT-shaped model (40 layers, 10 attention, every layer with a gated shared expert), from
tools/carthage_cost/moe.py alone. CPU only; the real file is not opened.

    python3 research/n5/results/n35/p11/q35_token_prediction.py   # writes q35_token_prediction.json beside itself
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests"), str(ROOT)]
from carthage_cost import moe  # noqa: E402
import q35_dn  # noqa: E402

PREFILL_ROWS = 20  # the test's prefill: one pass above GEMV_MAXM, below BATCH_MIN (two MoE sub-chunks)
KAT = {"layers": 40, "all_layers": 40, "attn_layers": 10, "dn_layers": 30, "shared": 40, "shared_gated": 40}


def counts(s: dict) -> dict:
    """Launches and syncs of the passes the test runs. A token's API syncs: the block's events (decode_token's
    syncs), the staging event stage_rows waits on, and the stream sync of the token's read-back."""
    cold, warm, pre = moe.decode_token(s), moe.decode_token(s, hit=1.0), moe.prefill_pass(s, PREFILL_ROWS)
    return {
        "per_layer_one_row": (cold["launches"] - 6) // s["all_layers"],
        "token": {"launches": cold["launches"], "event_syncs": cold["syncs"] + 1, "stream_syncs": 1},
        "token_every_block_resident": {"launches": warm["launches"], "event_syncs": warm["syncs"] + 1, "stream_syncs": 1},
        # the pass's read-back is the caller's: logits for prefill (no launch), an argmax launch for prefill_greedy
        f"prefill_pass_{PREFILL_ROWS}_rows": {"launches": pre["launches"], "event_syncs": 1,
                                             "stream_syncs": pre["syncs"] + 1},
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        h = moe.header(str(q35_dn.build(Path(d))))
        s = moe.shape(h)
        tok = moe.decode_token(s)
        alloc = moe.allocations(h, q35_dn.MAX_LEN, rows=512)
    kat = dict(s, **KAT)
    out = {
        "what": "N35 P11 [calc] of a qwen3_5_moe token through Engine::forward; the prediction written before the "
                "code had one launch fewer per token (argmax is two launches), see README.md",
        "tiny": {"geometry": "tests/q35_dn.py TINY: DeltaNet, attention, DeltaNet; 4 experts, top 2; max_len 64",
                 **counts(s),
                 "bytes_per_token": {key: tok[key] for key in ("resident", "dram", "vram", "d2h", "h2d")},
                 "device_bytes": {g: sum(v) for g, v in alloc.items()}},
        "kat_shaped": {"geometry": "40 layers (10 attention, 30 DeltaNet), a gated shared expert in every layer",
                       **counts(kat)},
    }
    path = Path(__file__).with_name("q35_token_prediction.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
