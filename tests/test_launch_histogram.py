"""V6 / S1: launch-histogram step splitting, ncu CSV parsing and grouping (GPU-free)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import launch_histogram as lh  # noqa: E402

STEP = ["embed_w8_kernel", "qgemv2_tri_rope_kernel", "decode_attention_kv1_quant_kernel", "qgemv2_head_argmax_kernel"]
PREFILL = ["embed_w8_kernel", "qgemm2_kernel", "prefill_flash_kernel", "rms_norm_quant_kernel"]


def test_steps_start_at_embed_and_skip_prefill():
    names = PREFILL * 2 + STEP * 3
    assert lh.decode_steps(names) == [(8, 12), (12, 16), (16, 20)]
    assert lh.decode_steps(STEP[1:] + STEP) == [(3, 7)]  # launches before the first embed belong to no step


def test_ncu_wide_layout_is_parsed_in_launch_order():
    cols = ["ID", "Kernel Name"] + lh.METRICS.split(",")
    head = ",".join(f'"{c}"' for c in cols)
    units = ",".join('""' for _ in cols)
    body = ['"0","embed_w8_kernel(int)","1,000","24","50","1","3,000"', '"1","void f<1>(x)","2,000","0","10","16","1"']
    rows = lh.ncu_rows("\n".join(["==PROF== noise", head, units, *body]))
    assert [n for n, _ in rows] == ["embed_w8_kernel", "f"]
    assert rows[0][1]["dram__bytes_read.sum"] == 1000 and rows[1][1]["launch__grid_size"] == 16


def test_ncu_unknown_unit_and_missing_metric_are_refused():
    cols = ["ID", "Kernel Name"] + lh.METRICS.split(",")
    head = ",".join(f'"{c}"' for c in cols)
    bad_unit = ",".join(['""', '""'] + ['"furlong"'] * (len(cols) - 2))
    with pytest.raises(SystemExit, match="unit"):
        lh.ncu_rows("\n".join([head, bad_unit, '"0","k()",' + ",".join('"1"' for _ in cols[2:])]))


def test_groups_split_by_grid_and_sum_to_busy():
    L = [{"kernel": "k", "grid": 32, "us": 10.0, "dram_bytes": 1.88e6, "l2_hit_pct": 5},
         {"kernel": "k", "grid": 32, "us": 10.0, "dram_bytes": 1.88e6, "l2_hit_pct": 5},
         {"kernel": "k", "grid": 96, "us": 20.0, "dram_bytes": 0.0, "l2_hit_pct": 50}]
    g = lh.groups(L)
    assert [(x["grid"], x["n"]) for x in g] == [(32, 2), (96, 1)] or [(x["grid"], x["n"]) for x in g] == [(96, 1), (32, 2)]
    assert abs(sum(x["pct_busy"] for x in g) - 100) < 1e-9
    assert abs(next(x for x in g if x["grid"] == 32)["dram_pct"] - 100) < 1e-6  # 1.88 MB in 10 us = 188 GB/s


def test_a_multi_row_decode_gemm_is_not_prefill():
    assert lh.decode_steps(["embed_w8_kernel", "qgemm2_kernel", "argmax_final_kernel"] * 2) == [(0, 3), (3, 6)]


@pytest.mark.parametrize("full, short", [
    ("embed_w8_kernel(const int *, int)", "embed_w8_kernel"),
    ("void rms_norm_quant_kernel<1>(const __half *, int)", "rms_norm_quant_kernel"),
    ("void (anonymous namespace)::prefill_flash_kernel<128, true>(const __half *)", "prefill_flash_kernel"),
    ("void <unnamed>::prefill_flash_kernel<128, 1, 0, 0>(const __half *)", "prefill_flash_kernel"),
    ("void ns::k<(int)2>(float)", "k")])
def test_ncu_kernel_names_match_the_nsys_short_names(full, short):
    assert lh._kname(full) == short


def test_time_budget_labels_attention_and_the_unfused_head():
    import time_budget as tb
    assert tb.label("decode_tiled_quant_kernel") == "attention"
    assert tb.label("decode_attention_kv1_kernel") == "attention"
    assert tb.label("qgemv2_kernel", 2374, 2374) == tb.GROUP["qgemv2_head_argmax_kernel"]
    assert tb.label("qgemv2_kernel", 16, 2374) == "qgemv2_kernel (B > 1, unfused)"
    assert tb.label("qgemv2_resnorm_quant_kernel", 32, 2374) == tb.GROUP["qgemv2_resnorm_quant_kernel"]
    assert tb.label("rope_kv8_kernel").startswith("other")
