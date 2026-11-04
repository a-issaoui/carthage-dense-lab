"""tools/token_split.py (N5 D8): attention kernels are classified from dispatch.json, the rest is everything else, and
wall = attention + rest + gaps per token. CPU only (a fixture capture)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import token_split  # noqa: E402

CSV = """Processing [x.sqlite] with [cuda_gpu_kern_sum.py]...
Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
50.0,6000000,28,214285.7,214000,210000,220000,2142.9,"void <unnamed>::decode_tiled_quant_kernel<6, false, false, true>(const __half *, int)"
40.0,4800000,56,85714.3,85000,80000,90000,4285.7,"void qgemv2_resnorm_quant_kernel<(bool)1>(const int *)"
10.0,200000,1,200000.0,200000,200000,200000,0.0,"void qgemv2_head_argmax_kernel(const int *)"
"""


def test_split_classifies_from_the_dispatch_table(tmp_path):
    p = str(tmp_path / "cap")
    Path(p + ".kernels.csv").write_text(CSV)
    Path(p + ".log").write_text('noise\n{"context": 32000, "tokens": 1, "ms_per_token": 11.5}\n')
    s = token_split.split(p, 28)
    assert s["attention_kernels"] == ["decode_tiled_quant_kernel"]
    assert abs(s["attn_ms"] - 6.0) < 1e-9 and abs(s["rest_ms"] - 5.0) < 1e-9 and abs(s["gap_ms"] - 0.5) < 1e-9
    assert abs(s["nonattn_ms"] - 5.5) < 1e-9 and abs(s["attn_us_per_layer"] - 6000 / 28) < 1e-9
    assert abs(s["kernels"]["qgemv2_resnorm_quant_kernel"]["cv"] - 0.05) < 1e-3


def test_every_dense_attention_kernel_is_in_the_table():
    names = token_split.attention_kernels()
    for k in ("decode_tiled_quant_kernel", "decode_attention_as1_quant_kernel", "decode_attention_kv1_quant_kernel",
              "o19_part_kernel", "o19_merge_kernel", "prefill_flash_kernel"):
        assert k in names, k


def test_api_calls_per_token_and_allocations(tmp_path):
    """N5 D9 / G47: runtime calls inside the capture are counted per token; any cudaMalloc / cudaFree is reported."""
    import sqlite3
    p = str(tmp_path / "cap")
    Path(p + ".kernels.csv").write_text(CSV)
    Path(p + ".log").write_text('{"context": 512, "tokens": 2, "ms_per_token": 11.5}\n')
    db = sqlite3.connect(p + ".sqlite")
    db.execute("create table StringIds (id integer, value text)")
    db.execute("create table CUPTI_ACTIVITY_KIND_RUNTIME (start int, end int, nameId int)")
    db.executemany("insert into StringIds values (?, ?)", [(1, "cudaGraphLaunch_v10000"), (2, "cudaMalloc_v3020")])
    db.executemany("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (0, 1, ?)", [(1,), (1,), (2,)])
    db.commit()
    db.close()
    s = token_split.split(p)
    assert s["graph_launches_per_token"] == 1.0 and s["alloc_calls"] == 1 and s["api"]["cudaMalloc"] == 0.5
