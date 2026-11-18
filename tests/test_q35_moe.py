"""N35 stage 4, package P9 (research/n5/plans/2026-11-17_kat_stage4_native_decode.md): the MoE block of a
qwen3_5_moe engine. The file stores each expert in the CPU kernel's layout, so the loader copies a layer's blob
into its pinned host block as stored (no re-lay) and the 30B path's blocks run on it unchanged: route, the CPU
experts, the per-expert GPU cache with its direct block upload, the sigmoid-gated shared expert.

The block is driven alone (the whole pass: tests/test_native_q35_tiny.py):
`build/carthage-native moeblock MODEL IN OUT MAX_LEN MAX_ROWS EXPERT_GPU_MB` (carthage_native.cpp moeblock(), under
`CARTHAGE_Q35_LAYOUT=1` like tests/test_q35_layout.py) runs Engine::debug_moe_layer on each record of IN
(layer, rows, the rows' fp16 input) and writes the routed ids, weights and the block's fp16 output.

The reference is the same kernels through the torch extensions (carthage_qlinear, carthage_cpu) on the tensors of
the same file, in the oracle's order (tests/q35_moe_ref.py, shared with the whole-model reference).

Prediction [calc], one one-row call of a layer with a gated shared expert, before the first run: 12 launches (logits,
route; the shared expert's quantiser, gate, up, SiLU * up, quantiser, down, gate sigmoid; wait_flag, f32_to_f16, the
gated add) and 1 sync (the HG1 event); with a resident block 6 more launches (carthage_ne1.cu launch_ne1_experts) and
1 more sync (ne1_ev_); 1 launch per uploaded block. The plan's "5 + 6" is the 30B's count, which has no shared
expert, and includes forward's residual add, which this entry does not run.

Fails, not skips, without the native build or the extensions. GPU: run under the measuring lock."""
import hashlib
import json
import os
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pytest
import torch

from q35_moe_ref import MoeRef, fma_f32
from q35_tiny import Cbin, Tiny

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import convert_q35 as cq  # noqa: E402
import moe_route_stats  # noqa: E402
from carthage_cost import moe  # noqa: E402

EXE = ROOT / "build/carthage-native"
MAX_LEN, MAX_ROWS = 64, 64
TINY = Tiny(hidden=256, heads=4, kv_heads=2, head_dim=64, vocab=96,
            types=("linear_attention", "full_attention", "linear_attention"), experts=8, topk=3, inter=128,
            key_heads=2, value_heads=4, key_dim=32, value_dim=64, conv=4)
LAYERS, E, K, H = len(TINY.types), TINY.experts, TINY.topk, TINY.hidden
Call = Tuple[int, np.ndarray]  # (layer, rows [S, H] fp16)


def script() -> List[Call]:
    """40 tokens (one row through every layer), passes of 5 and 16 rows (one sub-chunk, the rows path), 20 (two
    sub-chunks), 64 (the batched path), then 12 more tokens: the cache persists across the wide passes."""
    g = torch.Generator().manual_seed(9)
    out: List[Call] = []
    for rows in [1] * 40 + [5, 16, 20, 64] + [1] * 12:
        for li in range(LAYERS):
            out.append((li, torch.randn(rows, H, generator=g).half().numpy()))
    return out


CALLS = script()
TOKENS = sum(1 for li, h in CALLS if li == 0 and h.shape[0] == 1)


@pytest.fixture(scope="module")
def q35(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("q35moe")
    TINY.write_checkpoint(d / "ckpt")
    cq.convert(str(d / "ckpt"), str(d / "tiny.cbin"), max_len=MAX_LEN, threads=1)
    return d / "tiny.cbin"


def moeblock(model: Path, work: Path, mb: float = 0.0, switch: bool = True,
             env: Optional[Dict[str, str]] = None, calls: Optional[List[Call]] = None) -> subprocess.CompletedProcess:
    assert EXE.is_file(), "native build missing (make native)"
    work.mkdir(exist_ok=True)
    with open(work / "in.bin", "wb") as f:
        for li, h in (CALLS if calls is None else calls):
            f.write(struct.pack("<ii", li, h.shape[0]) + h.tobytes())
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    if switch:
        e["CARTHAGE_Q35_LAYOUT"] = "1"
    return subprocess.run([str(EXE), "moeblock", str(model), str(work / "in.bin"), str(work / "out.bin"),
                           str(MAX_LEN), str(MAX_ROWS), repr(mb)], capture_output=True, text=True, timeout=600,
                          env={**e, **(env or {})})


def run(model: Path, work: Path, mb: float = 0.0, **env: str) -> Dict[str, Any]:
    """One engine over the whole script: the report, and per call (ids [S, k] or None for 17..47 rows, weights, y)."""
    p = moeblock(model, work, mb, env=env)
    assert p.returncode == 0, p.stdout[-1000:] + p.stderr[-2000:]
    rep = json.loads(p.stdout.strip().splitlines()[-1])
    raw = (work / "out.bin").read_bytes()
    out, at = [], 0
    for _, h in CALLS:
        s = h.shape[0]
        (n,) = struct.unpack_from("<i", raw, at)
        at += 4
        assert n == (s * K if s <= moe.MOE_ROWS or s >= moe.BATCH_MIN else 0)
        ids = np.frombuffer(raw, np.int32, n, at).reshape(-1, K) if n else None
        w = np.frombuffer(raw, np.float32, n, at + 4 * n).reshape(-1, K) if n else None
        at += 8 * n
        out.append((ids, w, np.frombuffer(raw, np.float16, s * H, at).reshape(s, H)))
        at += 2 * s * H
    assert at == len(raw)
    return {**rep, "calls": out, "sha": hashlib.sha256(raw).hexdigest(), "stderr": p.stderr}


@pytest.fixture(scope="module")
def cpu_only(q35, tmp_path_factory) -> Dict[str, Any]:
    return run(q35, tmp_path_factory.mktemp("cpu"))


def blocks_mb(c: Cbin, n: int) -> float:
    return (n + 0.5) * c.config["moe"]["slot_bytes"] / 2**20


def reference(c: Cbin) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Every call through the extensions' kernels (tests/q35_moe_ref.py): (ids, weights, y) per call."""
    ref = MoeRef(c)
    out = []
    for li, rows in CALLS:
        idx, w, y = ref.block(li, torch.from_numpy(rows.copy()).cuda())
        out.append((idx.cpu().numpy(), w.float().cpu().numpy(), y.cpu().numpy()))
    return out


def test_family_still_refused_without_the_switch(q35, tmp_path):
    p = moeblock(q35, tmp_path / "w", switch=False)
    assert p.returncode != 0 and "unsupported required feature" in p.stderr, p.stderr[-1000:]


@pytest.mark.parametrize("order", [(1,), (0, 2), (0, 1, 1), (0, None, 1)],
                         ids=["later_layer_first", "a_layer_skipped", "a_layer_twice", "one_row_between"])
def test_a_batched_call_out_of_pass_order_is_refused_by_name(q35, tmp_path, order):
    """A batched pass streams every layer's experts from the first MoE layer on, so the debug entry takes batched
    calls as whole passes (engine.h): any other order is refused by the entry, by name (N5 G593 (i); before it, the
    block's own "MoE stream out of order" or nothing said so). None: a one-row call on layer 0 between two."""
    g = torch.Generator().manual_seed(593)
    calls = [(li or 0, torch.randn(1 if li is None else MAX_ROWS, H, generator=g).half().numpy()) for li in order]
    p = moeblock(q35, tmp_path / "w", calls=calls)
    assert p.returncode != 0 and "debug_moe_layer: a batched call out of pass order" in p.stderr, p.stderr[-1000:]
    whole = [(li, torch.randn(MAX_ROWS, H, generator=g).half().numpy()) for li in (0, 1, 2, 0, 1, 2)]
    assert moeblock(q35, tmp_path / "w", calls=whole).returncode == 0


def test_the_entry_refuses_any_other_family(tmp_path):
    """A shipped MoE family loads without the switch and is refused by the entry itself (its block runs in forward)."""
    for tool in (["tools/make_tiny.py", "olmoe", "--out-dir", str(tmp_path)],
                 ["tools/convert.py", str(tmp_path / "olmoe"), str(tmp_path / "m.cbin"), "--bits", "4",
                  "--max-len", str(MAX_LEN)]):
        r = subprocess.run([sys.executable, *tool], capture_output=True, text=True, cwd=ROOT, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
    p = moeblock(tmp_path / "m.cbin", tmp_path / "w", switch=False)
    assert p.returncode != 0 and "debug_moe_layer: the qwen3_5_moe test entry" in p.stderr, p.stderr[-1000:]


def test_ids_weights_and_output_equal_the_kernel_reference(q35, cpu_only):
    ref = reference(Cbin(q35))
    for i, ((li, h), (ids, w, y), (rid, rw, ry)) in enumerate(zip(CALLS, cpu_only["calls"], ref, strict=True)):
        where = f"call {i}: layer {li}, {h.shape[0]} rows"
        if ids is not None:
            assert np.array_equal(ids, rid), where
            assert w.tobytes() == rw.tobytes(), where
        assert np.isfinite(y.astype(np.float32)).all() and np.abs(y.astype(np.float32)).max() > 0, where
        assert y.tobytes() == ry.tobytes(), where


def test_the_reference_runs_a_pass_of_17_to_47_rows_in_the_engine_sub_chunks(q35, monkeypatch):
    """The engine runs the block of a pass above MOE_ROWS and below BATCH_MIN in sub-chunks of MOE_ROWS rows, so its
    shared expert takes the row-wise kernels where one 20-row call takes the GEMM. This file's shapes hide it (the
    bytes are equal either way); on the real file one 20-row call differs in 3 values of layer 0 [measured,
    research/n5/results/n35/p11/q35_real.json] and the sub-chunks give the engine's bytes. So the reference is held to
    the engine's structure: the shared expert's quantiser sees 16 rows, then 4."""
    import carthage_qlinear
    seen, real = [], carthage_qlinear.quantize_per_token
    monkeypatch.setattr(carthage_qlinear, "quantize_per_token", lambda h, *a: (seen.append(h.shape[0]), real(h, *a))[1])
    ref = MoeRef(Cbin(q35))
    h = torch.randn(20, H, generator=torch.Generator().manual_seed(3)).half().cuda()
    y = ref.block(0, h)[2]
    assert seen == [moe.MOE_ROWS, 20 - moe.MOE_ROWS]
    assert y.shape == (20, H)
    seen.clear()
    for rows in (moe.MOE_ROWS, moe.BATCH_MIN):  # one sub-chunk; the batched pass (each expert's rows, then all)
        ref.block(0, h[:1].repeat(rows, 1))
    assert seen[0] == moe.MOE_ROWS and seen[-1] == moe.BATCH_MIN and max(seen) == moe.BATCH_MIN


WEIGHT_TOL = 1e-4  # absolute, on weights in (0, 1]: the kernel's fp32 softmax against torch's, same inputs


def test_float_route_agrees_as_a_precision_tier_rate(q35, cpu_only):
    """The float router (softmax, top-k, renormalised over the k) on the same rows: the ids as a rate, not an
    equality (fp32 order), and where a row's experts are the same set, its weights within WEIGHT_TOL."""
    c = Cbin(q35)
    assert c.config["norm_topk_prob"] is True and float(c.config.get("routed_scale", 1.0)) == 1.0
    same = total = rows = 0
    worst = 0.0
    for (li, h), (ids, w, _) in zip(CALLS, cpu_only["calls"], strict=True):
        if ids is None:
            continue
        top = torch.topk(torch.softmax(torch.from_numpy(h.astype(np.float32)) @ c.get(f"layers.{li}.router").float().T,
                                       -1), K, -1)
        tw = (top.values / top.values.sum(-1, keepdim=True)).numpy()
        for a, wa, b, wb in zip(ids.tolist(), w.tolist(), top.indices.tolist(), tw.tolist(), strict=True):
            same += len(set(a) & set(b))
            if set(a) == set(b):
                rows += 1
                got, ref = dict(zip(a, wa, strict=True)), dict(zip(b, wb, strict=True))
                worst = max(worst, max(abs(got[e] - ref[e]) for e in a))
        total += ids.size
    assert same / total >= 0.99, (same, total)
    assert rows >= 0.97 * total / K and worst <= WEIGHT_TOL, (rows, total // K, worst)


def test_the_pinned_blocks_are_the_file_bytes(q35, cpu_only):
    """No re-lay: each layer's host block holds its .experts tensor as stored (FNV-1a 64 of both)."""
    c = Cbin(q35)

    def fnv(b: Union[bytes, memoryview]) -> str:
        x = 0xcbf29ce484222325
        for v in b:
            x = ((x ^ v) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
        return f"{x:016x}"
    assert cpu_only["expert_fnv64"] == [fnv(c.raw(f"layers.{li}.experts")) for li in range(LAYERS)]


def test_digests_equal_with_the_cache_at_zero_half_and_all_blocks(q35, cpu_only, tmp_path):
    """Any placement gives the same bytes (ids, weights, y of every call), static or adaptive; the engine's hits,
    picks and uploads equal the replay of its own route dump (tools/moe_route_stats.py adaptive())."""
    c = Cbin(q35)
    assert cpu_only["ne1"] == [0, 0, 0]
    static = run(q35, tmp_path / "static", blocks_mb(c, LAYERS * E // 2), CARTHAGE_NE1="1", CARTHAGE_NE1_ADAPT="0")
    assert static["sha"] == cpu_only["sha"]
    assert static["ne1"][0] > 0 and static["ne1"][1:] == [TOKENS * LAYERS * K, 0]
    uploads = 0
    for blocks, margin, half_life in ((1, 1, 4), (LAYERS * E // 2, 1, 4), (LAYERS * E // 2, 3, 128),
                                      (LAYERS * E, 1, 4)):
        dump = tmp_path / f"route_{blocks}_{margin}.bin"
        got = run(q35, tmp_path / f"a{blocks}_{margin}", blocks_mb(c, blocks), CARTHAGE_NE1="1",
                  CARTHAGE_NE1_MARGIN=str(margin), CARTHAGE_NE1_HALF_LIFE=str(half_life),
                  CARTHAGE_ROUTE_DUMP=str(dump))
        assert got["sha"] == cpu_only["sha"], (blocks, margin, half_life)
        sim = moe_route_stats.adaptive(moe_route_stats.read_calls(str(dump)), LAYERS, E,
                                       moe_route_stats.last_layers(LAYERS, E, blocks), blocks, margin, half_life)
        assert sim["tokens"] == TOKENS
        assert got["ne1"] == [sim["hits"], sim["picks"], sim["uploads"]], (blocks, margin, half_life)
        uploads += sim["uploads"]
    assert got["ne1"][0] > 0.9 * got["ne1"][1]  # every block resident: the picks are served from the cache
    assert uploads > 10  # the small budgets replace blocks through the direct upload, under use


def test_thread_counts_give_equal_bytes(q35, cpu_only, tmp_path):
    physical = len({(int(p), int(c)) for p, c in (
        ((Path(d) / "topology/physical_package_id").read_text(), (Path(d) / "topology/core_id").read_text())
        for d in map(str, Path("/sys/devices/system/cpu").glob("cpu[0-9]*")) if (Path(d) / "topology").is_dir())})
    assert physical >= 1
    for n in (1, physical):
        assert run(q35, tmp_path / f"t{n}", OMP_NUM_THREADS=str(n))["sha"] == cpu_only["sha"], n


@pytest.mark.parametrize("blocks", [0, 1, LAYERS * E // 2, LAYERS * E])
def test_cost_model_allocations_agree_byte_for_byte(q35, tmp_path, blocks):
    """tools/carthage_cost/moe.py [calc] against the sizes the engine passed to its allocators [measured]: the expert
    cache's group on the device and the pinned host blocks."""
    c = Cbin(q35)
    env = {"CARTHAGE_NE1": "1"} if blocks else {}
    got = run(q35, tmp_path / "w", blocks_mb(c, blocks) if blocks else 0.0, **env)
    assert got["expert_alloc"] == moe.allocations(c.header, MAX_LEN, ne1_blocks=blocks, rows=MAX_ROWS)["experts"]
    assert got["host_expert_bytes"] == moe.host_expert_bytes(moe.shape(c.header))
    assert got["host_expert_bytes"] >= LAYERS * E * c.config["moe"]["slot_bytes"]


def nearest_f32(r: Fraction) -> np.float32:
    """The fp32 nearest the exact value r, ties to the even significand (IEEE round to nearest), by exact compare."""
    f0 = np.float32(float(r))
    cands = [np.nextafter(f0, np.float32(-np.inf)), f0, np.nextafter(f0, np.float32(np.inf))]
    return min(cands, key=lambda f: (abs(Fraction(float(f)) - r), int(np.array(f).view(np.int32)) & 1))


def test_the_reference_fma_rounds_once():
    """fma_f32 (the batched combine's model) against the exact a * b + c rounded once to fp32 (Fraction arithmetic:
    what __fmaf_rn returns; the extensions expose no __fmaf_rn kernel), on 4,000 triples of the combine's kind
    (w fp32, y fp16-valued, acc fp32), random fp32 triples and a case the plain fp64 sum rounds twice; on the CPU and
    the GPU."""
    g = torch.Generator().manual_seed(5)
    n = 2000
    a = torch.cat([torch.rand(n, generator=g), torch.randn(n, generator=g) * 4])
    b = torch.cat([(torch.randn(n, generator=g) * 3).half().float(), torch.randn(n, generator=g)])
    c = torch.cat([torch.randn(n, generator=g) * 2, torch.randn(n, generator=g) * 2 ** 10])
    hard = torch.tensor([2.0 ** -24 * (1 + 2.0 ** -23), -(1 - 2.0 ** -23), 1 + 2.0 ** -23])  # exact: 1 + 2^-24 + 2^-70
    a, b, c = torch.cat([a, hard[:1]]), torch.cat([b, hard[1:2]]), torch.cat([c, hard[2:]])
    want = np.array([nearest_f32(Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z)))
                     for x, y, z in zip(a.tolist(), b.tolist(), c.tolist(), strict=True)], np.float32)
    for dev in ("cpu", "cuda"):
        got = fma_f32(a.to(dev), b.to(dev), c.to(dev)).cpu().numpy()
        assert got.tobytes() == want.tobytes(), dev
    twice = (a.double() * b.double() + c.double()).float().numpy()
    assert twice[-1] != want[-1] and want[-1] == np.float32(1 + 2.0 ** -23)  # the case has teeth
    split = (a * b + c).numpy()
    assert (split != want).any()  # the product and the sum rounded apart part from it
