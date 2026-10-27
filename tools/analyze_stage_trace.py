#!/usr/bin/env python3
"""Validate deterministic CARTHAGE_STAGE_DEBUG JSONL traces."""

import argparse
import collections
import json
from pathlib import Path


PER_LAYER = {
    "layer_input", "q_projection", "k_projection", "v_projection", "attention",
    "attention_projection", "attention_residual", "mlp_gate", "mlp_up",
    "mlp_activation", "mlp_down", "layer_output",
}
QUANT_PER_LAYER = {
    "attention_input_quant", "attention_output_quant", "mlp_input_quant", "mlp_activation_quant",
}


def load(path: Path) -> tuple[dict, list[dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or rows[0].get("record") != "config":
        raise ValueError("first record must be config")
    if any(x.get("record") not in {"rows", "tensor", "quant"} for x in rows[1:]):
        raise ValueError("records after config must be rows, tensor, or quant")
    return rows[0], rows[1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--compare", type=Path)
    args = ap.parse_args()
    config, all_rows = load(args.trace)
    rows = [x for x in all_rows if x["record"] == "tensor"]
    quant = [x for x in all_rows if x["record"] == "quant"]
    staged = [x for x in all_rows if x["record"] == "rows"]
    layers = int(config["layers"])
    expected = 3 + layers * len(PER_LAYER)
    errors = []
    if len(rows) != expected:
        errors.append(f"tensor records {len(rows)}, expected {expected}")
    if [x.get("seq") for x in all_rows] != list(range(len(all_rows))):
        errors.append("sequence numbers are not contiguous from zero")
    bad = [x for x in rows if x.get("nan") or x.get("inf") or x.get("finite") != x.get("count")]
    if bad:
        errors.append(f"{len(bad)} tensor records contain non-finite or inconsistent counts")
    counts = collections.Counter(x["stage"] for x in rows)
    for stage in PER_LAYER:
        if counts[stage] != layers:
            errors.append(f"stage {stage}: {counts[stage]}, expected {layers}")
        got = {x["layer"] for x in rows if x["stage"] == stage}
        if got != set(range(layers)):
            errors.append(f"stage {stage}: layer coverage is not 0..{layers - 1}")
    for stage in ("embedding", "final_norm", "logits"):
        if counts[stage] != 1:
            errors.append(f"stage {stage}: {counts[stage]}, expected 1")
    quant_counts = collections.Counter(x["stage"] for x in quant)
    for stage in QUANT_PER_LAYER:
        if quant_counts[stage] != layers:
            errors.append(f"quant stage {stage}: {quant_counts[stage]}, expected {layers}")
        got = {x["layer"] for x in quant if x["stage"] == stage}
        if got != set(range(layers)):
            errors.append(f"quant stage {stage}: layer coverage is not 0..{layers - 1}")
    if quant_counts["final_norm_quant"] != 1:
        errors.append(f"quant stage final_norm_quant: {quant_counts['final_norm_quant']}, expected 1")
    bad_quant = [x for x in quant if x.get("bad_scales") or x.get("sum_mismatches")]
    if bad_quant:
        errors.append(f"{len(bad_quant)} quant records contain invalid scales or activation sums")
    if not staged:
        errors.append("no staged-row records")

    comparison = None
    if args.compare:
        other_config, other = load(args.compare)
        mismatch = [i for i, (a, b) in enumerate(zip(all_rows, other, strict=False)) if a != b]
        if config != other_config or len(all_rows) != len(other) or mismatch:
            errors.append(f"comparison differs: {len(mismatch)} aligned record mismatches")
        comparison = {"path": str(args.compare), "mismatches": len(mismatch),
                      "record_count_equal": len(all_rows) == len(other), "config_equal": config == other_config}

    report = {"trace": str(args.trace), "config": config, "records": len(all_rows),
              "row_records": len(staged), "tensor_records": len(rows), "quant_records": len(quant),
              "stage_counts": dict(sorted(counts.items())), "nonfinite_records": len(bad),
              "quant_stage_counts": dict(sorted(quant_counts.items())), "bad_quant_records": len(bad_quant),
              "comparison": comparison, "errors": errors}
    print(json.dumps(report, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
