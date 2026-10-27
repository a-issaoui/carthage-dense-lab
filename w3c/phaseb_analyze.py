#!/usr/bin/env python3
"""Measured/calculated/estimated Phase-B latency model with explicit provenance labels."""
import argparse
import json
import os
import struct

import paths


def cbin_counts(path):
    with open(path, "rb") as f:
        if f.read(8) != b"CBIN0001":  # not an assert: python -O would skip the read
            raise SystemExit("not a CBIN0001 file")
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    t = h["tensors"]
    rows = []
    for name, m in h["linears"].items():
        b = sum(x["nbytes"] for k, x in t.items() if k.startswith(name + "."))
        rows.append((name, m["bits"], m["n"] * m["k"], b))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=os.path.join(paths.RESULTS, "phaseB", "w3a_real_bench.txt"))
    ap.add_argument("--baseline-tok-s", type=float, default=274.02,
                    help="historical W4 decode baseline; estimate only, not a Phase-B paired measurement")
    a = ap.parse_args()
    records=[]
    with open(a.bench) as f:
        for line in f:
            if line.startswith("@json "): records.append(json.loads(line[6:]))
    by={}
    for r in records:by.setdefault(r["shape"],{})[r["variant"]]=r
    roles=("q","k","o","gate","up","down")
    w4=sum(by[x]["W4 shipped real"]["med_us"] for x in roles)
    w3=sum(by[x]["W3 asym RTN real"]["med_us"] for x in roles)
    rows=cbin_counts(paths.SHIPPED_CBIN)
    linear_bytes=sum(x[3] for x in rows)
    eligible=[x for x in rows if x[1]==4]
    eligible_bytes=sum(x[3] for x in eligible);eligible_weights=sum(x[2] for x in eligible)
    new_linear=linear_bytes-eligible_bytes+eligible_weights*3.5/8
    byte_ceiling=linear_bytes/new_linear
    baseline_us=1e6/a.baseline_tok_s
    eligible_w4_us=28*w4;eligible_w3_us=28*w3
    unchanged_us=baseline_us-eligible_w4_us
    pred_us=unchanged_us+eligible_w3_us
    pred_speed=baseline_us/pred_us
    out={
      "pure_weight_byte_ceiling_calculated":{"eligible_target_bpw":3.5,"linear_bytes_w4":linear_bytes,
        "linear_bytes_candidate":new_linear,"speedup":byte_ceiling,"note":"assumes identical bandwidth efficiency and ignores non-linear work"},
      "kernel_timings_measured":{"source":os.path.abspath(a.bench),"per_layer_eligible_w4_us":w4,
        "per_layer_eligible_w3a_us":w3,"summed_projection_speedup":w4/w3,"per_shape":by},
      "complete_model_estimate":{"baseline_tok_s_historical":a.baseline_tok_s,"baseline_us":baseline_us,
        "eligible_w4_us_measured_times_28":eligible_w4_us,"eligible_w3_us_measured_times_28":eligible_w3_us,
        "unchanged_us_inferred":unchanged_us,"predicted_us":pred_us,"predicted_tok_s":1e6/pred_us,
        "predicted_speedup":pred_speed,"classification":"estimated, not an integrated or paired measurement"},
      "mixed_3_75_byte_ceiling_calculated":{"speedup":linear_bytes/(linear_bytes-eligible_bytes+eligible_weights*3.75/8)}
    }
    outdir=os.path.join(paths.RESULTS,"phaseB");os.makedirs(outdir,exist_ok=True)
    jp=os.path.join(outdir,"phaseB_latency_model.json")
    with open(jp,"w") as f:json.dump(out,f,indent=2)
    mp=os.path.join(outdir,"phaseB_latency_model.md")
    with open(mp,"w") as f:
        f.write("# Phase B latency model\n\n")
        f.write("| quantity | value | provenance |\n|---|---:|---|\n")
        f.write(f"| Pure linear-weight byte ceiling, 3.50 bpw | {byte_ceiling:.4f}x | calculated from shipped cbin bytes |\n")
        f.write(f"| Eligible W4 GEMVs per layer | {w4:.3f} us | measured, real weights |\n")
        f.write(f"| Eligible asymmetric-W3 GEMVs per layer | {w3:.3f} us | measured, real weights |\n")
        f.write(f"| Summed eligible-projection speedup | {w4/w3:.4f}x | calculated from measured medians |\n")
        f.write(f"| Complete-model speedup | {pred_speed:.4f}x ({1e6/pred_us:.1f} tok/s) | estimated using historical {a.baseline_tok_s:.2f} tok/s baseline |\n")
        f.write(f"| Pure byte ceiling, 3.75-bpw mixed format | {out['mixed_3_75_byte_ceiling_calculated']['speedup']:.4f}x | calculated |\n\n")
        f.write("The complete-model value is not a paired benchmark. It treats historical baseline time minus the measured eligible W4 GEMVs as unchanged work.\n")
    print(open(mp).read())


if __name__=="__main__":main()
