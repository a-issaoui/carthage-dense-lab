"""Argument checks of the legacy carthage_dp4a extension (red-team 15.3-15.6, 15.11, 15.13): every launcher receives
raw pointers plus dimensions derived from one operand, so a mis-shaped / misplaced operand must be rejected first."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

carthage_dp4a = pytest.importorskip("carthage_dp4a")
dev = "cuda"


def h(*shape, dtype=torch.half, device=dev):
    return torch.zeros(*shape, dtype=dtype, device=device)


def test_gqa_matches_reference_and_rejects_bad_operands():
    torch.manual_seed(0)
    B, H, KVH, T, D = 1, 4, 2, 64, 64
    Q = torch.randn(B, H, 1, D, device=dev).half()
    K = torch.randn(B, KVH, T, D, device=dev).half()
    V = torch.randn(B, KVH, T, D, device=dev).half()
    n = 37
    out = carthage_dp4a.decode_attention_gqa(Q, K, V, n, D ** -0.5).float()
    k, v = K[:, :, :n].repeat_interleave(H // KVH, 1).float(), V[:, :, :n].repeat_interleave(H // KVH, 1).float()
    ref = torch.softmax(Q.float() @ k.transpose(-1, -2) * D ** -0.5, -1) @ v
    assert torch.allclose(out, ref, atol=2e-2)
    for bad in ((Q, K, h(1)), (Q, K, V.cpu()), (Q, K[:, :1].repeat(1, 3, 1, 1), V[:, :1].repeat(1, 3, 1, 1)),
                (Q, K.transpose(2, 3), V)):
        with pytest.raises(RuntimeError):
            carthage_dp4a.decode_attention_gqa(*bad, n, 0.125)
    with pytest.raises(RuntimeError, match="T_curr"):
        carthage_dp4a.decode_attention_gqa(Q, K, V, T + 1, 0.125)
    with pytest.raises(RuntimeError):
        carthage_dp4a.decode_attention_gqa_gpu_pos(Q, K, h(1), torch.zeros(1, dtype=torch.long, device=dev), 0.125)


def test_int4_kv_rejects_host_or_short_scales():
    Q, Kp, Ks = h(1, 2, 1, 64), h(1, 2, 16, 32, dtype=torch.uint8), h(1, 2, 16)
    carthage_dp4a.decode_attention_int4_kv(Q, Kp, Ks, Kp, Ks, 16, 0.125)
    for ks, vs in ((Ks.cpu(), Ks), (Ks, Ks.cpu()), (h(1), Ks), (Ks, h(1))):
        with pytest.raises(RuntimeError):
            carthage_dp4a.decode_attention_int4_kv(Q, Kp, ks, Kp, vs, 16, 0.125)


def test_paged_rejects_bad_pools_and_page_size():
    blocks, page, KVH, D = 4, 16, 2, 64
    Q, pool, sp = h(1, 2, 1, D), h(blocks, page, KVH, D // 2, dtype=torch.uint8), h(blocks, page, KVH)
    bt = torch.arange(blocks, dtype=torch.int32, device=dev).view(1, blocks)
    carthage_dp4a.decode_paged_attention_int4_kv(Q, pool, sp, pool, sp, bt, 20, page, 0.125, KVH)
    for args in ((Q, pool, sp, pool.cpu(), sp, bt, 20, page), (Q, pool, sp, pool, sp.cpu(), bt, 20, page),
                 (Q, pool, sp, pool, sp, bt, 20, 0), (Q, pool, sp, h(1, dtype=torch.uint8), sp, bt, 20, page),
                 (Q, pool, sp, pool, sp, bt, blocks * page + 1, page)):
        with pytest.raises(RuntimeError):
            carthage_dp4a.decode_paged_attention_int4_kv(*args, 0.125, KVH)


def test_embed_rejects_a_table_of_the_wrong_width():
    ids = torch.zeros(3, dtype=torch.long, device=dev)
    assert carthage_dp4a.dequant_embed_int4(h(10, 32, dtype=torch.uint8), h(64), ids).shape == (3, 64)
    for table in (h(10, 16, dtype=torch.uint8), h(320, dtype=torch.uint8)):
        with pytest.raises(RuntimeError, match="packed_table"):
            carthage_dp4a.dequant_embed_int4(table, h(64), ids)


def test_fast_rms_norm_rejects_empty_weight():
    """15.11: D == 0 divided by zero on the host (SIGFPE)."""
    with pytest.raises(RuntimeError):
        carthage_dp4a.fast_rms_norm(torch.ones(4, device=dev), torch.empty(0, device=dev), 1e-6)
    with pytest.raises(RuntimeError):
        carthage_dp4a.fast_rms_norm(torch.ones(2, 5, device=dev), torch.ones(4, device=dev), 1e-6)


def test_decompress_checks_its_launch_and_handles_empty_input():
    """15.13: no launch check; an empty input launched a zero-block grid whose error surfaced in a later call."""
    assert carthage_dp4a.decompress_int2_to_w4(h(0, dtype=torch.int32)).numel() == 0
    out = h(0, dtype=torch.int32)
    carthage_dp4a.decompress_int2_to_w4_out(h(0, dtype=torch.int32), out)
    torch.cuda.synchronize()
    x = torch.randint(-2**31, 2**31 - 1, (300,), dtype=torch.int32, device=dev)
    assert carthage_dp4a.decompress_int2_to_w4(x).numel() == 600


two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="device-equality checks need two CUDA devices")


def i32(*shape, device=dev):
    return torch.zeros(*shape, dtype=torch.int32, device=device)


@pytest.mark.parametrize("fn,kpw", [("linear", 4), ("w4a8_linear", 8), ("w2a8_linear", 16)])
def test_linears_reject_zero_sizes(fn, kpw):
    """V7: M == 0 / N == 0 launched a zero-block grid; K == 0 returned an all-zero product."""
    f = getattr(carthage_dp4a, fn)
    for A, B in ((i32(0, 16), i32(64 // kpw, 8)), (i32(1, 16), i32(64 // kpw, 0)), (i32(1, 0), i32(0, 8))):
        with pytest.raises(RuntimeError, match="M, K and N must be positive"):
            f(A, B, 1.0)
    assert f(i32(1, 16), i32(64 // kpw, 8), 1.0).shape == (1, 8)


def test_linear_rejects_an_output_beyond_int_indexing():
    """V7: C[row * N + col] is an int index; M * N > INT_MAX must be refused before the cast (and the allocation)."""
    with pytest.raises(RuntimeError, match="M \\* N"):
        carthage_dp4a.linear(i32(2**16, 1), i32(1, 2**16), 1.0)


def test_norms_and_swiglu_reject_empty_and_strided_inputs():
    """V7: M == 0 or D == 0 reached the launch as a zero-block grid / a zero-length row."""
    for X, W in ((h(0, 64), h(64)), (h(4, 0), h(0))):
        with pytest.raises(RuntimeError, match="M and D must be positive"):
            carthage_dp4a.fused_rms_norm_quant(X, W, 1e-6)
    with pytest.raises(RuntimeError, match="must not be empty"):
        carthage_dp4a.fast_rms_norm(h(0, 64), h(64), 1e-6)
    with pytest.raises(RuntimeError, match="M and D must be positive"):
        carthage_dp4a.fused_swiglu_quant(h(0, 64), h(0, 64))
    with pytest.raises(RuntimeError, match="contiguous"):
        carthage_dp4a.fused_rms_norm_quant(h(64, 8).t(), h(64), 1e-6)
    with pytest.raises(RuntimeError, match="contiguous"):
        carthage_dp4a.fused_swiglu_quant(h(64, 8).t(), h(64, 8).t())


def test_decode_rejects_zero_head_dim_and_zero_heads():
    """V7: head_dim 0 passed the multiple-of-32 check (zero-thread block); H == 0 passed H % KV_H == 0."""
    for Q, K in ((h(1, 2, 1, 0), h(1, 2, 4, 0)), (h(1, 0, 1, 32), h(1, 1, 4, 32))):
        with pytest.raises(RuntimeError, match="must be positive"):
            carthage_dp4a.decode_attention_gqa(Q, K, K, 1, 0.125)
    Kp, Ks = h(1, 2, 4, 0, dtype=torch.uint8), h(1, 2, 4)
    with pytest.raises(RuntimeError, match="must be positive"):
        carthage_dp4a.decode_attention_int4_kv(h(1, 2, 1, 0), Kp, Ks, Kp, Ks, 1, 0.125)
    pool, sp, bt = h(1, 16, 2, 0, dtype=torch.uint8), h(1, 16, 2), i32(1, 1)
    with pytest.raises(RuntimeError, match="must be positive"):
        carthage_dp4a.decode_paged_attention_int4_kv(h(1, 2, 1, 0), pool, sp, pool, sp, bt, 1, 16, 0.125, 2)


def test_paged_rejects_page_size_and_kv_heads_beyond_int():
    """V7: page_size / kv_heads are int64 arguments cast to int for the launcher."""
    Q, pool, sp, bt = h(1, 2, 1, 64), h(4, 16, 2, 32, dtype=torch.uint8), h(4, 16, 2), i32(1, 4)
    with pytest.raises(RuntimeError, match="page_size"):
        carthage_dp4a.decode_paged_attention_int4_kv(Q, pool, sp, pool, sp, bt, 1, 2**31, 0.125, 2)
    with pytest.raises(RuntimeError, match="kv_heads"):
        carthage_dp4a.decode_paged_attention_int4_kv(Q, pool, sp, pool, sp, bt, 1, 16, 0.125, 2**32 + 2)


def test_embed_rejects_empty_ids_and_an_output_beyond_int_indexing():
    """V7: N == 0 launched a zero-block grid; out[token_idx * D + d] is an int index (N * D > INT_MAX)."""
    with pytest.raises(RuntimeError, match="token_ids must not be empty"):
        carthage_dp4a.dequant_embed_int4(h(10, 32, dtype=torch.uint8), h(64), h(0, dtype=torch.long))
    with pytest.raises(RuntimeError, match="N \\* D"):
        carthage_dp4a.dequant_embed_int4(h(1, 2048, dtype=torch.uint8), h(4096), h(2**20, dtype=torch.long))


def test_decompress_out_rejects_an_overlapping_output():
    """V7: out_w4 is written while in_int2 is read; an overlapping view raced with its own input."""
    base = i32(300)
    for inp, out in ((base[:100], base[50:250]), (base[:100], base[:200]), (base[100:200], base[:200])):
        with pytest.raises(RuntimeError, match="out_w4 must not overlap in_int2"):
            carthage_dp4a.decompress_int2_to_w4_out(inp, out)
    carthage_dp4a.decompress_int2_to_w4_out(base[:100], base[100:300])  # adjacent, not overlapping


@two_gpus
def test_bindings_reject_operands_on_another_device():
    """V7: every operand on the device of the first (alpha, Weight and Up were never compared)."""
    other = "cuda:1"
    with pytest.raises(RuntimeError, match="alpha must be on the device of A"):
        carthage_dp4a.linear_gpu_scale(i32(1, 16), i32(16, 8), torch.ones(1, device=other))
    with pytest.raises(RuntimeError, match="same device"):
        carthage_dp4a.fused_rms_norm_quant(h(2, 64), h(64, device=other), 1e-6)
    with pytest.raises(RuntimeError, match="same device"):
        carthage_dp4a.fast_rms_norm(h(2, 64), h(64, device=other), 1e-6)
    with pytest.raises(RuntimeError, match="same device"):
        carthage_dp4a.fused_swiglu_quant(h(2, 64), h(2, 64, device=other))


INDEX_CHECKS = """
import pytest, torch, carthage_dp4a
h = lambda *s, dtype=torch.half: torch.zeros(*s, dtype=dtype, device="cuda")
with pytest.raises(RuntimeError, match="token_ids values"):
    carthage_dp4a.dequant_embed_int4(h(10, 32, dtype=torch.uint8), h(64), torch.tensor([0, 10], device="cuda"))
Q, K = h(1, 2, 1, 64), h(1, 2, 16, 64)
with pytest.raises(RuntimeError, match="cache_position values"):
    carthage_dp4a.decode_attention_gqa_gpu_pos(Q, K, K, torch.tensor([16], device="cuda"), 0.125)
carthage_dp4a.decode_attention_gqa_gpu_pos(Q, K, K, torch.tensor([15], device="cuda"), 0.125)
pool, sp = h(4, 16, 2, 32, dtype=torch.uint8), h(4, 16, 2)
bt = torch.tensor([[0, 4, -1, -1]], dtype=torch.int32, device="cuda")
with pytest.raises(RuntimeError, match="block_table values"):
    carthage_dp4a.decode_paged_attention_int4_kv(Q, pool, sp, pool, sp, bt, 20, 16, 0.125, 2)
carthage_dp4a.decode_paged_attention_int4_kv(Q, pool, sp, pool, sp, bt, 16, 16, 0.125, 2)  # unused entries ignored
with pytest.raises(RuntimeError, match="block_table values"):
    carthage_dp4a.decode_paged_attention_int4_kv_gpu_pos(Q, pool, sp, pool, sp, bt, torch.tensor([16], device="cuda"),
                                                         16, 0.125, 2)
with pytest.raises(RuntimeError, match="cache_position values"):
    carthage_dp4a.decode_paged_attention_int4_kv_gpu_pos(Q, pool, sp, pool, sp, bt, torch.tensor([64], device="cuda"),
                                                         16, 0.125, 2)
torch.cuda.synchronize()
print("INDEX_CHECKS_OK")
"""


def test_opt_in_index_checks():
    """V7: CARTHAGE_CHECK_INDICES=1 (read once per process, hence the subprocess) range-checks the device-side
    positions / block-table entries / token ids; off by default (no sync on the hot path)."""
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(INDEX_CHECKS)], cwd=Path(__file__).resolve().parents[1],
                       env=dict(os.environ, CARTHAGE_CHECK_INDICES="1"), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "INDEX_CHECKS_OK" in r.stdout, r.stdout + r.stderr


def test_zero_storage_sizes_cannot_overflow_the_shape_checks():
    """V7 Codex round 1: a [0, 2**61] tensor overflowed the int64 products A.size(1) * 4 / packed_table.size(1) * 2
    of the shape checks before any bound check."""
    with pytest.raises(RuntimeError, match="K/4 = 2305843009213693952 exceeds INT_MAX"):
        carthage_dp4a.linear(torch.empty((0, 2**61), dtype=torch.int32, device=dev), i32(16, 8), 1.0)
    with pytest.raises(RuntimeError, match="K/k_per_word"):
        carthage_dp4a.w4a8_linear(i32(1, 16), torch.empty((2**61, 0), dtype=torch.int32, device=dev), 1.0)
    with pytest.raises(RuntimeError, match="packed_table"):
        carthage_dp4a.dequant_embed_int4(torch.empty((0, 2**62), dtype=torch.uint8, device=dev), h(64),
                                         torch.zeros(1, dtype=torch.long, device=dev))


def test_empty_caches_pools_and_tables_are_refused():
    """V7 Codex round 2: T_max == 0, empty paged pools and an empty embedding table reached the launch."""
    Q, K = h(1, 2, 1, 64), h(1, 2, 0, 64)
    with pytest.raises(RuntimeError, match="T_max must be positive"):
        carthage_dp4a.decode_attention_gqa(Q, K, K, 0, 0.125)
    pool, sp = h(0, 16, 2, 32, dtype=torch.uint8), h(0, 16, 2)
    with pytest.raises(RuntimeError, match="pools must not be empty"):
        carthage_dp4a.decode_paged_attention_int4_kv(Q, pool, sp, pool, sp, i32(1, 1), 0, 16, 0.125, 2)
    with pytest.raises(RuntimeError, match="packed_table must hold at least one row"):
        carthage_dp4a.dequant_embed_int4(h(0, 32, dtype=torch.uint8), h(64), torch.zeros(1, dtype=torch.long, device=dev))
