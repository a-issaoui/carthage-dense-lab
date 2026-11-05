"""N5.1, GPU half of the dispatch table (research/n5/dispatch.json; the CPU half is tests/test_dispatch_table.py): run
each shipped model under nsys through a prefill that the PA2 tiler handles (512-row chunks), one-row decode past
position 1,024 (the long-row graph class), lookup-speculative and sampled decoding (the 7B: K = 0 and K = 3), and assert which attention kernels actually launch, including the ones that
must NOT (the slow fallbacks). The case that motivated it: Qwen2.5-1.5B (G = 6) prefilled with PA1 because PA2 required
64 % G == 0. The 7B row records the current dispatch (PA1 prefill: research/n5 finding F1); change it with the engine.
Runtime coverage, 100%: every kernel that launches must be named by a table entry, and every kind of memory operation
nsys records (H2D / D2H / D2D copies, memsets) must have a transfer entry. Needs the GPU and nsys; run under
tools/measuring_lock.py run --."""
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models/cbin"
PROBE = r'''
import os, sys
sys.path.insert(0, sys.argv[1])
kind, cbin, n = sys.argv[2], sys.argv[3], int(sys.argv[4])
ids = [1000 + (i * 7919) % 50000 for i in range(n)]
if kind == "dense":
    from runtime import native_dense
    from runtime.production_config import apply_accepted_environment
    apply_accepted_environment(cbin)  # the shipped launch flags (the 0.6B: CARTHAGE_KV8V=auto); none for the M0 files
    e = native_dense.NativeDense(cbin, max_len=4096)
    e.debug_generate(ids, 4)                                  # prefill chunks + one-row greedy decode
    rep = ids[:200] * 3                                       # repeats: the lookup proposer drafts, verify runs
    e.stream(rep, 24, lookup=-8)
    e.stream(ids[:300], 8, temperature=0.7, top_p=0.9, seed=1)  # sampling: host logits
else:
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
    from runtime import native_bpts
    e = native_bpts.NativeBpts(cbin, max_len=4096, lo_cache_mb=0)
    e.stream(ids, 4, K=0)                                     # prefill + plain decode
    e.stream(ids[:300], 16, K=3)                              # speculative: drafts + verify
e.close()
'''
# The FP16 decode kernels of r1's chain (AS1 from pos 1,024) and of DT1F (every 1-16-row decode pass is DT1 / DT1R)
R1_FP16 = (["prefill_flash_kernel", "decode_attention_as1_quant_kernel"],
           ["prefill_attention_kv1_kernel", "prefill_attention_kernel", "decode_tiled_quant_kernel"])
DT1F = (["prefill_flash_kernel", "decode_tiled_quant_kernel"],
        ["decode_attention_as1_quant_kernel", "decode_attention_kv1_quant_kernel", "decode_attention_kv1_kernel",
         "prefill_attention_kv1_kernel"])
# (artifact, engine, prompt tokens, kernels that must launch, kernels that must not)
CASES = {
    # N5 A1 / A2 / A14, default (auto) since r2 where native/engine_load.cu kDt1fShort lists the GPU and shape
    "qwen2.5-1.5b": ("qwen2.5-1.5b-m0.cbin", "dense", 2100, *DT1F),
    "qwen2.5-3b": ("qwen2.5-3b-m0.cbin", "dense", 2100, *DT1F),
    "qwen3-0.6b": ("qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin", "dense", 2100,
                   ["prefill_flash_kernel", "decode_tiled_quant_kernel"],  # KV8V: max_len 4,096 >= 2,048
                   ["prefill_attention_kv1_kernel", "decode_attention_kv8_kernel", "decode_attention_as1_quant_kernel"]),
    "qwen2.5-7b-bpts": ("qwen2.5-7b-bpts-gptq-had.cbin", "bpts", 1100, ["prefill_attention_kernel"],
                        ["prefill_flash_kernel"]),
    # the rollback flag: CARTHAGE_DT1F=0 restores the previous chain
    "qwen2.5-1.5b-dt1f0": ("qwen2.5-1.5b-m0.cbin", "dense", 2100, *R1_FP16),
    # Codex flip #3: an FP16 shape kDt1fShort does not list (16 / 8) resolves auto off, and =1 still forces DT1F on it
    "qwen3-0.6b-fp16": ("qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin", "dense", 2100, *R1_FP16),
    "qwen3-0.6b-fp16-dt1f1": ("qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin", "dense", 2100, *DT1F),
}
ENV = {"qwen2.5-1.5b-dt1f0": {"CARTHAGE_DT1F": "0"},  # the environment of the non-default cases
       "qwen3-0.6b-fp16": {"CARTHAGE_KV8V": "0"}, "qwen3-0.6b-fp16-dt1f1": {"CARTHAGE_KV8V": "0", "CARTHAGE_DT1F": "1"}}
AUTO = {"qwen2.5-1.5b", "qwen2.5-3b"}  # cases whose expectation follows kDt1fShort's GPU


def dt1f_table_gpu():
    """Device 0 is the GPU kDt1fShort was measured on (sm_75 with 14 SMs, the GTX 1650), where CARTHAGE_DT1F's auto
    resolves on for the Qwen2.5 shapes; elsewhere those cases expect the previous chain (Codex flip #1). The driver
    API's attribute queries create no context."""
    import ctypes
    cu = ctypes.CDLL("libcuda.so.1")
    dev, v = ctypes.c_int(), ctypes.c_int()
    assert cu.cuInit(0) == 0 and cu.cuDeviceGet(ctypes.byref(dev), 0) == 0

    def attr(a):  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75, _MINOR 76, MULTIPROCESSOR_COUNT 16
        assert cu.cuDeviceGetAttribute(ctypes.byref(v), a, dev) == 0
        return v.value
    return (attr(75), attr(76), attr(16)) == (7, 5, 14)


TABLE = json.loads((ROOT / "research/n5/dispatch.json").read_text())
NAMED = " ".join(f"{e['kernel']} {e.get('notes') or ''} {e['launcher']}" for e in TABLE["entries"])
TRANSFERS = " ".join(e["notes"] or "" for e in TABLE["entries"] if e["op"] == "transfer")


def report(nsys, rep, name):
    s = subprocess.run([nsys, "stats", "-q", "--force-export", "true", "--report", name, "--format", "csv",
                        str(rep) + ".nsys-rep"],
                       capture_output=True, text=True, timeout=600)
    assert s.returncode == 0, (name, s.returncode, s.stdout[-2000:], s.stderr[-2000:])
    assert "Time" in s.stdout, (name, "no report table: an empty trace or a changed nsys format", s.stdout[-2000:])
    return list(csv.DictReader(io.StringIO(s.stdout[s.stdout.index("Time"):])))


def kernels(tmp_path, kind, cbin, n):
    nsys = shutil.which("nsys")
    assert nsys, "nsys not found"  # fail, not skip (ROADMAP V7)
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE)
    rep = tmp_path / "rep"
    r = subprocess.run([nsys, "profile", "-o", str(rep), "--force-overwrite", "true", "-t", "cuda",
                        "--cuda-graph-trace=node", sys.executable,  # kernels inside CUDA graphs too (decode runs in graphs)
                        str(probe), str(ROOT), kind, str(cbin), str(n)], capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    mem = {r["Operation"] for r in report(nsys, rep, "cuda_gpu_mem_time_sum")}
    return {r["Name"] for r in report(nsys, rep, "cuda_gpu_kern_sum")}, mem, r.stderr


def kernel_name(demangled):
    """'void (anonymous namespace)::prefill_flash_kernel<(int)128, ...>(const __half *, ...)' -> 'prefill_flash_kernel'."""
    s = demangled.replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
    m = re.match(r"\s*(?:void\s+)?(?:[\w]+::)*([A-Za-z_]\w*)", s)
    assert m, demangled
    return m.group(1)


@pytest.mark.parametrize("model", sorted(CASES))
def test_shipped_models_launch_the_tabled_attention_kernels(tmp_path, monkeypatch, model):
    art, kind, n, want, forbid = CASES[model]
    if model in AUTO and not dt1f_table_gpu():
        want, forbid = R1_FP16
    assert (M / art).exists(), f"missing {M / art}"
    os.environ.pop("CARTHAGE_ROPE_TABLE", None)
    for k in [k for k in os.environ if k.startswith("CARTHAGE_") and k != "CARTHAGE_GPU_LOCK_HELD"]:
        monkeypatch.delenv(k)  # Codex flip #2 / round 2: an inherited knob (DT1F, DT1, ATT_QFUSE, KV8V...) is not the default
    for k, v in ENV.get(model, {}).items():
        monkeypatch.setenv(k, v)
    names, mem, err = kernels(tmp_path, kind, M / art, n)
    assert "CARTHAGE_DT1F is enabled but" not in err, (model, "a DT1F refusal notice")
    base = {kernel_name(x) for x in names}
    assert set(want) <= base, (model, sorted(set(want) - base), sorted(base))
    assert not set(forbid) & base, (model, sorted(set(forbid) & base))
    unknown = sorted(k for k in base if not re.search(rf"\b{re.escape(k)}\b", NAMED))
    assert not unknown, f"{model}: kernels that ran but have no entry in research/n5/dispatch.json: {unknown}"
    kinds = {"Host-to-Device": "H2D", "Device-to-Host": "D2H", "Device-to-Device": "D2D", "memset": "memset"}
    seen = {v for op in mem for k, v in kinds.items() if k in op}
    assert len(seen) == len(mem), f"{model}: unclassified memory operations {sorted(mem)}"
    tabled = {v for v in kinds.values() if re.search(rf"\b{v}s?\b", TRANSFERS)}  # named by a transfer entry ('memsets' too)
    assert mem and seen <= tabled, (model, sorted(seen), sorted(tabled))
