"""Correctness tests for the group-quantized DP4A linear kernel against an exact float reference."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
import torch.nn.functional as F
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

import carthage_qlinear  # noqa: E402
from runtime.qlinear import (CarthageQLinear, dequantize_weight, pack_w4, quantize_weight,  # noqa: E402
                             unpack_w4)


def ref_quant_act(x):
    """Mirrors the kernels: one scale per 64-wide chunk, q = rn(x * (127 / amax)), scale = amax / 127.
    Returns (dequantized activations, int values, per-chunk scales)."""
    xf = x.float()
    M, K = xf.shape
    xc = xf.view(M, K // 64, 64)
    amax = xc.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    inv = (127.0 / amax.double()).float()  # correctly-rounded like the kernel's IEEE fp32 division
    q = torch.clamp(torch.round(xc * inv), -127, 127)
    return (q * (amax / 127.0)).view(M, K), q.view(M, K), (amax / 127.0).view(M, K // 64)


def reference(x, qw, scales, offsets, bias, bits, group):
    xd, _, _ = ref_quant_act(x)
    w = dequantize_weight(qw, scales, offsets, bits, group)
    y = xd @ w
    if bias is not None:
        y = y + bias.float()
    return y


def test_w4_pack_roundtrip():
    q = torch.randint(0, 16, (256, 40))
    assert torch.equal(unpack_w4(pack_w4(q)), q)


@pytest.mark.parametrize("M", [1, 130])
def test_symmetric_w4_without_offsets_matches_reference(M):
    """No-offset W4 has one meaning in decode (GEMV), prefill (GEMM), and the Python simulator.

    Codes are biased signed nibbles: stored 0..15 represents -8..7. This catches the historical split where the
    CPU path used -8*scale, the GPU used zero, and the native loader rejected the format.
    """
    torch.manual_seed(4100 + M)
    K, N, group = 1024, 256, 64
    q = torch.randint(0, 16, (K, N), dtype=torch.int32)
    qw = pack_w4(q).cuda()
    scales = (torch.rand(K // group, N) * 0.01 + 0.0005).half().cuda()
    x = torch.randn(M, K, device="cuda").half()
    got = carthage_qlinear.qlinear(x, qw, scales, None, None, 4, group).float()
    ref = reference(x, qw, scales, None, None, 4, group)
    tol = 2e-3 * ref.abs().max().item() + 1e-3
    assert (got - ref).abs().max().item() <= tol


def test_symmetric_w4_cpu_layout_matches_reference():
    import carthage_cpu
    from runtime.qlinear import to_cpu_layout
    torch.manual_seed(4200)
    M, K, N, group = 7, 1024, 128, 64
    q = torch.randint(0, 16, (K, N), dtype=torch.int32)
    qw = pack_w4(q)
    scales = (torch.rand(K // group, N) * 0.01 + 0.0005).half()
    w_c, s_c, o_c = to_cpu_layout(qw, scales, None, 4)
    assert o_c.numel() == 0
    x = torch.randn(M, K)
    a, xs = carthage_cpu.quantize_per_token(x)
    got = carthage_cpu.qlinear(a, xs, w_c, s_c, o_c, None, group)
    xd = (a.float().view(M, K // 64, 64) * xs[:, :, None]).view(M, K)
    ref = xd @ dequantize_weight(qw, scales, None, 4, group)
    assert (got - ref).abs().max().item() <= 1e-3 * ref.abs().max().item() + 1e-4


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("M", [1, 3, 8, 9, 64, 130])
@pytest.mark.parametrize("K,N,group", [(896, 896, 128), (896, 4864, 128), (4864, 896, 128), (256, 72, 64)])
@pytest.mark.parametrize("use_bias", [False, True])
def test_qlinear_matches_reference(bits, M, K, N, group, use_bias):
    torch.manual_seed(M * 7 + K + N)
    W = torch.randn(N, K, device="cuda") * 0.05
    x = (torch.randn(M, K, device="cuda") * 2).half()
    bias = (torch.randn(N, device="cuda") * 0.1).half() if use_bias else None
    qw, s, off = quantize_weight(W, bits, group)
    y = carthage_qlinear.qlinear(x, qw, s, off, bias, bits, group).float()
    y_ref = reference(x, qw, s, off, bias, bits, group)
    err = (y - y_ref).abs().max().item()
    tol = 2e-3 * y_ref.abs().max().item() + 1e-3  # fp16 output rounding + fp32 summation order
    assert err <= tol, f"max err {err} > tol {tol}"


@pytest.mark.parametrize("bits", [4, 8])
def test_qlinear_rows_are_independent_of_row_count(bits):
    """Exact speculation needs one reduction order for every row count: row i of an M-row pass must equal the
    same row computed alone, bit for bit, across every GEMV template (1, 2, 4, 8, 16 rows)."""
    torch.manual_seed(bits)
    K, N, group = 896, 4864, 128
    qw, s, off = quantize_weight(torch.randn(N, K, device="cuda") * 0.05, bits, group)
    x = (torch.randn(16, K, device="cuda") * 2).half()
    alone = torch.cat([carthage_qlinear.qlinear(x[i:i + 1], qw, s, off, None, bits, group) for i in range(16)])
    for M in range(2, 17):
        assert torch.equal(carthage_qlinear.qlinear(x[:M], qw, s, off, None, bits, group), alone[:M]), f"M={M}"


@pytest.mark.parametrize("bits,max_rel", [(8, 0.02), (4, 0.15)])
def test_quantization_error_is_bounded(bits, max_rel):
    """End-to-end vs the unquantized fp32 product: catches wrong scales/offsets, not just kernel/ref agreement."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(896, 512, bias=False).cuda()
    x = torch.randn(4, 896, device="cuda").half()
    q = CarthageQLinear.from_linear(lin, bits=bits, group=128)
    y = q(x).float()
    y_true = x.float() @ lin.weight.float().t()
    rel = ((y - y_true).norm() / y_true.norm()).item()
    assert rel < max_rel, f"relative error {rel:.4f}"


def test_rejects_bad_shapes():
    x = torch.randn(2, 100, device="cuda").half()  # K not a multiple of 64
    qw, s, off = quantize_weight(torch.randn(64, 128, device="cuda"), 4, 128)
    with pytest.raises(RuntimeError):
        carthage_qlinear.qlinear(x, qw, s, off, None, 4, 128)
    x2 = torch.randn(2, 256, device="cuda").half()  # K mismatch with weight
    with pytest.raises(RuntimeError):
        carthage_qlinear.qlinear(x2, qw, s, off, None, 4, 128)
    with pytest.raises(RuntimeError):
        carthage_qlinear.qlinear(torch.randn(2, 128, device="cuda").half(), qw.t().contiguous(), s, off, None, 4, 128)


@pytest.mark.parametrize("H,KVH,D", [(14, 2, 64), (12, 2, 128), (28, 4, 128), (16, 16, 32), (8, 1, 256)])
@pytest.mark.parametrize("T", [1, 5, 8, 9, 300])
def test_decode_attention_matches_sdpa(H, KVH, D, T):
    torch.manual_seed(T + D)
    Tmax = 512
    q = torch.randn(H, D, device="cuda").half()
    k = torch.randn(KVH, Tmax, D, device="cuda").half()
    v = torch.randn(KVH, Tmax, D, device="cuda").half()
    pos = torch.tensor([T - 1], device="cuda", dtype=torch.int64)
    slot = torch.zeros(1, device="cuda", dtype=torch.int64)
    out = carthage_qlinear.decode_attention(q, k, v, slot, pos, D ** -0.5).float()
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float()[None, :, None], k[:, :T].float()[None], v[:, :T].float()[None], enable_gqa=True)[0, :, 0]
    assert (out - ref).abs().max().item() < 5e-3


@pytest.mark.parametrize("M", [2, 5, 9])
@pytest.mark.parametrize("H,KVH,D", [(14, 2, 64), (12, 2, 128)])
def test_multi_query_attention_is_causal(M, H, KVH, D):
    torch.manual_seed(M)
    Tmax, pos = 256, 37
    q = torch.randn(M, H, D, device="cuda").half()
    k = torch.randn(KVH, Tmax, D, device="cuda").half()
    v = torch.randn(KVH, Tmax, D, device="cuda").half()
    rows = torch.arange(M, device="cuda")
    out = carthage_qlinear.decode_attention(q, k, v, rows * 0, pos + rows, D ** -0.5).float()
    for i in range(M):
        T = pos + i + 1
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[i].float()[None, :, None], k[:, :T].float()[None], v[:, :T].float()[None], enable_gqa=True)[0, :, 0]
        assert (out[i] - ref).abs().max().item() < 5e-3


@pytest.mark.parametrize("H,KVH,D", [(14, 2, 64), (12, 2, 128)])
def test_batched_attention_per_row_slot_and_position(H, KVH, D):
    """Rows from different sequences (slots) at different positions in one launch, incl. two rows of one slot."""
    torch.manual_seed(D)
    NS, Tmax = 4, 128
    k = torch.randn(NS, KVH, Tmax, D, device="cuda").half()
    v = torch.randn(NS, KVH, Tmax, D, device="cuda").half()
    slots, positions = [2, 0, 3, 3, 1], [0, 57, 99, 100, 127]
    q = torch.randn(len(slots), H, D, device="cuda").half()
    out = carthage_qlinear.decode_attention(q, k, v, torch.tensor(slots, device="cuda"),
                                            torch.tensor(positions, device="cuda"), D ** -0.5).float()
    for i, (s, p) in enumerate(zip(slots, positions, strict=True)):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[i].float()[None, :, None], k[s, :, :p + 1].float()[None], v[s, :, :p + 1].float()[None],
            enable_gqa=True)[0, :, 0]
        assert (out[i] - ref).abs().max().item() < 5e-3


def _gptq_pack_rows(q):  # q [K, N] in 0..15 -> [K/8, N] int32, row 8i+j at bits 4j
    K, N = q.shape
    v = torch.zeros(K // 8, N, dtype=torch.int64)
    for j in range(8):
        v |= q[j::8].to(torch.int64) << (4 * j)
    return (v - (v >= 2**31).to(torch.int64) * 2**32).to(torch.int32)


def _gptq_pack_cols(z):  # z [G, N] in 0..15 -> [G, N/8] int32, column 8c+j at bits 4j
    G, N = z.shape
    v = torch.zeros(G, N // 8, dtype=torch.int64)
    for j in range(8):
        v |= z[:, j::8].to(torch.int64) << (4 * j)
    return (v - (v >= 2**31).to(torch.int64) * 2**32).to(torch.int32)


def test_gptq_repack_is_exact():
    from runtime.qlinear import repack_gptq
    torch.manual_seed(0)
    K, N, g = 256, 72, 128
    q = torch.randint(0, 16, (K, N))
    zs = torch.randint(0, 15, (K // g, N))            # stored zeros (v1 format: effective zero = stored + 1)
    scales = (torch.rand(K // g, N) * 0.02 + 0.001).half()
    qw, s, off = repack_gptq(_gptq_pack_rows(q), _gptq_pack_cols(zs), scales)
    w = dequantize_weight(qw, s, off, 4, g)
    ref = scales.float().repeat_interleave(g, 0) * (q.float() - (zs.float() + 1).repeat_interleave(g, 0))
    assert (w - ref).abs().max().item() < 1e-4  # offsets are stored in fp16
    x = torch.randn(3, K).half().cuda()
    y = carthage_qlinear.qlinear(x, qw.cuda(), s.cuda(), off.cuda(), None, 4, g).float()
    assert torch.allclose(y, reference(x, qw.cuda(), s.cuda(), off.cuda(), None, 4, g), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("M", [1, 3, 7, 16])
@pytest.mark.parametrize("K,N,use_bias", [(896, 4864, False), (3584, 512, True), (256, 72, True)])
def test_cpu_qlinear_matches_reference(M, K, N, use_bias):
    import carthage_cpu
    from runtime.qlinear import to_cpu_layout
    torch.manual_seed(M + K + N)
    W = torch.randn(N, K) * 0.05
    qw, s, off = quantize_weight(W, 4, 128)
    assert off is not None  # W4 asymmetric: offsets always present
    w_c, s_c, o_c = to_cpu_layout(qw, s, off, 4)
    x = torch.randn(M, K) * 2
    bias = torch.randn(N) * 0.1 if use_bias else None
    a, xs = carthage_cpu.quantize_per_token(x)
    y = carthage_cpu.qlinear(a, xs, w_c, s_c, o_c, bias, 128)
    xd = (a.float().view(M, K // 64, 64) * xs[:, :, None]).view(M, K)
    ref = xd @ dequantize_weight(qw, s, off, 4, 128) + (bias if use_bias else 0)
    assert (y - ref).abs().max().item() <= 1e-3 * ref.abs().max().item() + 1e-4
    # and it agrees with the GPU kernel on the same weights
    y_gpu = carthage_qlinear.qlinear(x.half().cuda(), qw.cuda(), s.cuda(), off.cuda(),
                                     bias.half().cuda() if bias is not None else None, 4, 128).float().cpu()
    assert F.cosine_similarity(y.flatten(), y_gpu.flatten(), dim=0) > 0.999


@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 8, 13, 16])
@pytest.mark.parametrize("K,N,use_bias", [(2048, 768, False), (768, 2048, False), (256, 71, True)])
def test_cpu_qlinear_is_byte_exact_in_the_kernel_order(M, K, N, use_bias):
    """N5 G374: cm_qlinear's result is fixed to the bit by its fp32 order, whatever its row tiling: per output and
    row, acc += xs * (s * (float)(integer dot of the 64-chunk) + o * (integer sum of the chunk's activations)), chunks
    ascending, then + bias (or + 0)."""
    import carthage_cpu
    from runtime.qlinear import to_cpu_layout
    torch.manual_seed(7 * M + K + N)
    qw, s, off = quantize_weight(torch.randn(N, K) * 0.05, 4, 128)
    w_c, s_c, o_c = to_cpu_layout(qw, s, off, 4)
    a, xs = carthage_cpu.quantize_per_token(torch.randn(M, K) * 2)
    bias = torch.randn(N) * 0.1 if use_bias else None
    y = carthage_cpu.qlinear(a, xs, w_c, s_c, o_c, bias, 128)
    # the CPU layout: byte j of a 32-weight block holds weight j (low nibble) and weight 16 + j (high nibble)
    b = w_c.view(N, K // 32, 16).long()
    q = torch.cat([b & 15, b >> 4], dim=2).view(N, K // 64, 64)
    ai = a.long().view(M, K // 64, 64)
    dot = torch.einsum("mck,nck->mnc", ai, q).float()  # exact: below 2^24
    asum = ai.sum(-1).float()
    sf, of = s_c.float().repeat_interleave(2, 1), o_c.float().repeat_interleave(2, 1)  # [N, K/64]: 2 chunks per group
    acc = torch.zeros(M, N)
    for c in range(K // 64):
        acc = acc + xs[:, c, None] * (sf[None, :, c] * dot[:, :, c] + of[None, :, c] * asum[:, c, None])
    ref = acc + (bias if bias is not None else torch.zeros(N))
    assert y.numpy().tobytes() == ref.numpy().tobytes()
    for m in (0, M - 1):  # a row's bytes do not depend on the rows beside it
        alone = carthage_cpu.qlinear(a[m:m + 1].contiguous(), xs[m:m + 1].contiguous(), w_c, s_c, o_c, bias, 128)
        assert alone.numpy().tobytes() == y[m:m + 1].numpy().tobytes()


@pytest.mark.parametrize("M,n_exp,seed", [(1, 3, 0), (2, 13, 1), (4, 20, 2), (8, 32, 3), (16, 40, 4), (16, 1, 5)])
def test_cpu_moe_experts_rows_equals_the_per_expert_loop(M, n_exp, seed):
    """N5 G385: the experts of one layer call computed in parallel, one per thread, then combined in the given
    order, give the bytes of sequential moe_expert calls in that order (uneven row sets, 1..16 rows)."""
    import carthage_cpu
    from runtime.qlinear import to_cpu_layout
    g = torch.Generator().manual_seed(seed)
    H, inter = 256, 128

    def lin(n, k):
        return to_cpu_layout(*quantize_weight(torch.randn(n, k, generator=g) * 0.05, 4, 128), 4)

    experts = [[*lin(inter, H), *lin(inter, H), *lin(H, inter)] for _ in range(n_exp)]
    h = torch.randn(M, H, generator=g)
    rows, wts = [], []
    for e in range(n_exp):
        r = torch.nonzero(torch.rand(M, generator=g) < 0.5).flatten()
        if e == 0 or (e == 1 and M > 1):
            r = torch.arange(M)  # every row at least once, one expert on all rows
        rows.append(r.contiguous())  # may be empty: an expert no row routes to
        wts.append(torch.rand(len(r), generator=g))
    ref = torch.randn(M, H, generator=g)  # accumulates into existing values
    out = ref.clone()
    for P, r, w in zip(experts, rows, wts, strict=True):
        carthage_cpu.moe_expert(h, r, w, *P, 128, ref)
    assert carthage_cpu.moe_experts_rows(h, experts, rows, wts, 128, out)
    assert out.numpy().tobytes() == ref.numpy().tobytes()
    threads = carthage_cpu.num_threads()
    try:
        for t in (1, 3):  # the thread count does not change the bytes
            carthage_cpu.set_threads(t)
            o = out * 0
            assert carthage_cpu.moe_experts_rows(h, experts, rows, wts, 128, o)
            z = torch.zeros(M, H)
            for P, r, w in zip(experts, rows, wts, strict=True):
                carthage_cpu.moe_expert(h, r, w, *P, 128, z)
            assert o.numpy().tobytes() == z.numpy().tobytes()
    finally:
        carthage_cpu.set_threads(threads)
    with pytest.raises(RuntimeError):  # a row index outside h is refused before any work
        carthage_cpu.moe_experts_rows(h, experts[:1], [torch.tensor([M])], [torch.ones(1)], 128, out)
    with pytest.raises(RuntimeError, match="overlap"):  # sequential calls would read the updated rows
        carthage_cpu.moe_experts_rows(h, experts, rows, wts, 128, h)
    before = out.clone()
    for group in (0, -64, 96, 512):  # refused before any work or division, out untouched
        try:
            assert not carthage_cpu.moe_experts_rows(h, experts, rows, wts, group, out)
        except RuntimeError:
            pass
        assert torch.equal(out, before)


def test_cpu_to_cpu_layout_rejects_misshaped_scales():
    """Red-team 15.1: scales / offsets were read as [K/group, N] without a shape check (an out-of-bounds host read
    for an undersized tensor)."""
    import carthage_cpu
    qw = torch.zeros(1024 // 8, 256, dtype=torch.int32)
    good = torch.ones(8, 256, dtype=torch.float16)
    for s, o in ((torch.ones(1, dtype=torch.float16),) * 2, (good, torch.ones(1, dtype=torch.float16)),
                 (good.t().contiguous(),) * 2, (good, torch.empty(0, dtype=torch.float16))):
        with pytest.raises(RuntimeError, match="scales/offsets"):
            carthage_cpu.to_cpu_layout(qw, s, o, 128)
    with pytest.raises(RuntimeError, match="qweight"):
        carthage_cpu.to_cpu_layout(qw.flatten(), good, good, 128)
    carthage_cpu.to_cpu_layout(qw, good, -8 * good, 128, True)  # the valid shape still converts


def test_qlinear_bindings_reject_degenerate_shapes():
    """Red-team 15.12: K = 0 passed K % 64 == 0 and divided by zero (SIGFPE). 15.14: a 3-D asum passed the [M, K/64]
    check and the kernel's flat stride read row 0's extra value as row 1's sum."""
    with pytest.raises(RuntimeError, match="positive multiple of 64"):
        carthage_qlinear.quantize_per_token(torch.empty(1, 0, dtype=torch.half, device="cuda"), False)
    a = torch.zeros(2, 16, dtype=torch.int32, device="cuda")
    xs = torch.ones(2, 1, device="cuda")
    qw = torch.zeros(8, 8, dtype=torch.int32, device="cuda")
    sc = torch.ones(1, 8, dtype=torch.half, device="cuda")
    with pytest.raises(RuntimeError, match="xs/asum"):
        carthage_qlinear.qlinear_q(a, xs, torch.zeros(2, 1, 2, dtype=torch.int32, device="cuda"), qw, sc, None, None, 4, 64)
    carthage_qlinear.qlinear_q(a, xs, torch.zeros(2, 1, dtype=torch.int32, device="cuda"), qw, sc, None, None, 4, 64)


def test_moe_and_mla_bindings_reject_short_operands():
    """Red-team 15.2 / 15.8: moe_down did not check meta's length, moe_combine not w's; 15.7: mla_cache_write /
    mla_attention never checked sin; 15.15: moe_route allocated its [M, E] outputs before rejecting E / k."""
    i32: dict[str, Any] = dict(dtype=torch.int32, device="cuda")
    a, xs, asum = torch.zeros(1, 16, **i32), torch.ones(1, 1, device="cuda"), torch.zeros(1, 1, **i32)
    buf, offs = torch.zeros(1, 64, dtype=torch.uint8, device="cuda"), [0] * 9
    with pytest.raises(RuntimeError, match="meta size"):
        carthage_qlinear.moe_down(a, xs, asum, buf, offs, torch.zeros(0, **i32), 8, 1, 1, 64, 64, 64)
    with pytest.raises(RuntimeError, match="routing weight"):
        carthage_qlinear.moe_combine(torch.zeros(1, 8, device="cuda"), torch.zeros(0, device="cuda"),
                                     torch.zeros(5, **i32), 1, torch.zeros(1, 8, device="cuda"))
    hh = lambda *s: torch.zeros(*s, dtype=torch.half, device="cuda")  # noqa: E731
    l64 = lambda n: torch.zeros(n, dtype=torch.long, device="cuda")  # noqa: E731
    with pytest.raises(RuntimeError, match="cos/sin"):
        carthage_qlinear.mla_cache_write(hh(1, 64), hh(1, 96), hh(16, 32), hh(1), l64(1), l64(1), hh(1, 16, 96), False)
    with pytest.raises(RuntimeError, match="cos/sin"):
        carthage_qlinear.mla_attention(hh(1, 2, 96), hh(16, 32), hh(1), hh(1, 16, 96), hh(2, 64, 64), hh(2, 64, 64),
                                       l64(1), l64(1), 0.1, False)
    for E, k in ((513, 1), (4, 0), (4, 5)):
        with pytest.raises(RuntimeError, match="1 <= k <= E"):
            carthage_qlinear.moe_route(hh(2, 8), hh(E, 8), k, False, 1.0)
    assert carthage_qlinear.moe_route(torch.randn(2, 8, device="cuda").half(), hh(4, 8), 2, True, 1.0)[1].shape == (2, 2)


def test_qlinear_q_rejects_zero_k_and_n_but_keeps_empty_m():
    """V7: K == 0 passed every shape check (group divides 0); N == 0 launched a zero-block grid."""
    i32: dict[str, Any] = dict(dtype=torch.int32, device="cuda")
    hh = lambda *s: torch.zeros(*s, dtype=torch.half, device="cuda")  # noqa: E731
    with pytest.raises(RuntimeError, match="K and N must be positive"):
        carthage_qlinear.qlinear_q(torch.zeros(2, 0, **i32), torch.ones(2, 0, device="cuda"), torch.zeros(2, 0, **i32),
                                   torch.zeros(0, 8, **i32), hh(0, 8), None, None, 4, 64)
    with pytest.raises(RuntimeError, match="K and N must be positive"):
        carthage_qlinear.qlinear_q(torch.zeros(2, 16, **i32), torch.ones(2, 1, device="cuda"), torch.zeros(2, 1, **i32),
                                   torch.zeros(8, 0, **i32), hh(1, 0), None, None, 4, 64)
    y = carthage_qlinear.qlinear_q(torch.zeros(0, 16, **i32), torch.ones(0, 1, device="cuda"), torch.zeros(0, 1, **i32),
                                   torch.zeros(8, 8, **i32), hh(1, 8), None, None, 4, 64)
    assert y.shape == (0, 8)


def test_decode_attention_rejects_zero_sizes_and_sizes_beyond_int():
    """V7: head_dim 0, H == 0 (H % KVH == 0 holds) and an empty cache reached the launch; Tmax is cast to int."""
    hh = lambda *s: torch.zeros(*s, dtype=torch.half, device="cuda")  # noqa: E731
    l64 = torch.zeros(1, dtype=torch.long, device="cuda")
    for q, k in ((hh(2, 0), hh(2, 8, 0)), (hh(0, 32), hh(1, 8, 32)), (hh(2, 32), hh(2, 0, 32))):
        with pytest.raises(RuntimeError, match="must be positive"):
            carthage_qlinear.decode_attention(q, k, k, l64, l64, 0.125)
    big = hh(0, 1, 2**31, 32)  # no storage: NS == 0
    with pytest.raises(RuntimeError, match="Tmax = 2147483648 exceeds INT_MAX"):
        carthage_qlinear.decode_attention(hh(1, 32), big, big, l64, l64, 0.125)


def test_in_place_bindings_reject_overlapping_outputs():
    """V7: moe_combine accumulates into out and mla_cache_write writes cache while reading their inputs."""
    i32: dict[str, Any] = dict(dtype=torch.int32, device="cuda")
    Y = torch.zeros(1, 8, device="cuda")
    with pytest.raises(RuntimeError, match="out must not overlap Y"):
        carthage_qlinear.moe_combine(Y, torch.zeros(1, device="cuda"), torch.zeros(5, **i32), 1, Y)
    hh = lambda *s: torch.zeros(*s, dtype=torch.half, device="cuda")  # noqa: E731
    l64 = torch.zeros(1, dtype=torch.long, device="cuda")
    cache = hh(1, 16, 96)
    c = cache.view(-1)[:64].view(1, 64)  # the latent aliases the cache's first row
    with pytest.raises(RuntimeError, match="cache must not overlap"):
        carthage_qlinear.mla_cache_write(c, hh(1, 96), hh(16, 32), hh(16, 32), l64, l64, cache, False)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="device-equality checks need two CUDA devices")
def test_bindings_reject_operands_on_another_device():
    """V7: rms_norm, moe_route, gate_sigmoid and the MoE / MLA bindings never compared devices."""
    hh = lambda *s, device="cuda": torch.zeros(*s, dtype=torch.half, device=device)  # noqa: E731
    other = "cuda:1"
    with pytest.raises(RuntimeError, match="same device"):
        carthage_qlinear.rms_norm(hh(2, 64), hh(64, device=other), 1e-6)
    with pytest.raises(RuntimeError, match="same device"):
        carthage_qlinear.moe_route(hh(2, 8), hh(4, 8, device=other), 2, False, 1.0)
    with pytest.raises(RuntimeError, match="same device"):
        carthage_qlinear.gate_sigmoid(hh(2, 8), hh(8, device=other))
    i32: dict[str, Any] = dict(dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="same device"):
        carthage_qlinear.moe_down(torch.zeros(1, 16, **i32), torch.ones(1, 1, device=other), torch.zeros(1, 1, **i32),
                                  torch.zeros(1, 64, dtype=torch.uint8, device="cuda"), [0] * 9,
                                  torch.zeros(5, **i32), 1, 1, 1, 64, 64, 64)
    l64 = torch.zeros(1, dtype=torch.long, device="cuda")
    with pytest.raises(RuntimeError, match="same device"):
        carthage_qlinear.mla_cache_write(hh(1, 64), hh(1, 96), hh(16, 32), hh(16, 32), l64, l64,
                                         hh(1, 16, 96, device=other), False)


INDEX_CHECKS = """
import pytest, torch, carthage_qlinear
q, k = torch.zeros(1, 2, 64, dtype=torch.half, device="cuda"), torch.zeros(2, 2, 16, 64, dtype=torch.half, device="cuda")
t = lambda v: torch.tensor([v], device="cuda")
with pytest.raises(RuntimeError, match="slot values"):
    carthage_qlinear.decode_attention(q, k, k, t(2), t(0), 0.125)
with pytest.raises(RuntimeError, match="pos values"):
    carthage_qlinear.decode_attention(q, k, k, t(1), t(16), 0.125)
carthage_qlinear.decode_attention(q, k, k, t(1), t(15), 0.125)
torch.cuda.synchronize()
print("INDEX_CHECKS_OK")
"""


def test_opt_in_index_checks():
    """V7: CARTHAGE_CHECK_INDICES=1 (read once per process, hence the subprocess) range-checks slot / pos; off by
    default (the engine owns them, and the check would sync the hot path)."""
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(INDEX_CHECKS)], cwd=Path(__file__).resolve().parents[1],
                       env=dict(os.environ, CARTHAGE_CHECK_INDICES="1"), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "INDEX_CHECKS_OK" in r.stdout, r.stdout + r.stderr


def test_codex_round1_degenerate_and_overflowing_sizes():
    """V7 Codex round 1: K = a.size(1) * 4 overflowed for a zero-storage a; check_moe_common accepted K == 0;
    moe_combine P == N == 0 (and n_exp < 1 matching meta's length); mla_cache_write R == 0; moe_route H == 0;
    gate_sigmoid h = [1, 0] or 1-D."""
    i32: dict[str, Any] = dict(dtype=torch.int32, device="cuda")
    hh = lambda *s: torch.zeros(*s, dtype=torch.half, device="cuda")  # noqa: E731
    l64 = torch.zeros(1, dtype=torch.long, device="cuda")
    with pytest.raises(RuntimeError, match="K/4 = 4611686018427387904 exceeds INT_MAX"):
        carthage_qlinear.qlinear_q(torch.empty((0, 2**62), **i32), torch.ones(0, 1, device="cuda"),
                                   torch.zeros(0, 1, **i32), torch.zeros(8, 8, **i32), hh(1, 8), None, None, 4, 64)
    with pytest.raises(RuntimeError, match="K must be positive"):
        carthage_qlinear.moe_down(torch.zeros(1, 0, **i32), torch.ones(1, 0, device="cuda"), torch.zeros(1, 0, **i32),
                                  torch.zeros(1, 64, dtype=torch.uint8, device="cuda"), [0] * 9,
                                  torch.zeros(5, **i32), 1, 1, 1, 64, 0, 64)
    for Y, meta, n_exp, out in ((torch.zeros(0, 0, device="cuda"), torch.zeros(3, **i32), 1, torch.zeros(1, 0, device="cuda")),
                                (torch.zeros(2, 8, device="cuda"), torch.zeros(1, **i32), -1, torch.zeros(1, 8, device="cuda"))):
        with pytest.raises(RuntimeError, match="P, N and n_exp must be positive"):
            carthage_qlinear.moe_combine(Y, torch.zeros(2, device="cuda"), meta, n_exp, out)
    with pytest.raises(RuntimeError, match="M, R and DR must be positive"):
        carthage_qlinear.mla_cache_write(hh(1, 0), hh(1, 32), hh(16, 32), hh(16, 32), l64, l64, hh(1, 16, 32), False)
    with pytest.raises(RuntimeError, match="M and H must be positive"):
        carthage_qlinear.moe_route(hh(2, 0), hh(4, 0), 2, False, 1.0)
    for h in (hh(1, 0), hh(8)):
        with pytest.raises(RuntimeError, match="gate_sigmoid: h must be"):
            carthage_qlinear.gate_sigmoid(h, hh(0 if h.dim() == 2 else 8))


def test_codex_round2_empty_caches_and_pair_lists():
    """V7 Codex round 2: a 4-D cache with NS == 0, an mla cache with NS or T == 0, moe_gate_up / moe_down with
    P == 0 or N == 0 (runtime/moe.py always passes P >= n_exp >= 1)."""
    i32: dict[str, Any] = dict(dtype=torch.int32, device="cuda")
    hh = lambda *s: torch.zeros(*s, dtype=torch.half, device="cuda")  # noqa: E731
    l64 = torch.zeros(1, dtype=torch.long, device="cuda")
    k = hh(0, 2, 8, 64)
    with pytest.raises(RuntimeError, match="at least one slot"):
        carthage_qlinear.decode_attention(hh(2, 64), k, k, l64, l64, 0.125)
    for cache in (hh(0, 16, 96), hh(1, 0, 96)):
        with pytest.raises(RuntimeError, match="NS, T > 0"):
            carthage_qlinear.mla_cache_write(hh(1, 64), hh(1, 96), hh(16, 32), hh(16, 32), l64, l64, cache, False)
    a, xs, asum = torch.zeros(1, 16, **i32), torch.ones(1, 1, device="cuda"), torch.zeros(1, 1, **i32)
    buf = torch.zeros(1, 64, dtype=torch.uint8, device="cuda")
    for P, N in ((0, 64), (1, 0)):
        with pytest.raises(RuntimeError, match="P and N must be positive"):
            carthage_qlinear.moe_gate_up(a, xs, asum, buf, [0] * 9, torch.zeros(3 + 2 * P, **i32), 1, P, 1, N, 64, 64)
    with pytest.raises(RuntimeError, match="P and N must be positive"):
        carthage_qlinear.moe_down(a, xs, asum, buf, [0] * 9, torch.zeros(5, **i32), 1, 1, 1, 0, 64, 64)


def test_dequantize_weight_refuses_layouts_it_cannot_read():
    qw, s, off = quantize_weight(torch.randn(64, 128), 4, 64)
    for bits in (3, 7):
        with pytest.raises(ValueError, match="not a W4 / W5 / W6 / W8 layout"):
            dequantize_weight(qw, s, off, bits, 64)
    for bits in (5, 6):  # without their high bits W5 / W6 would read as W4 silently
        with pytest.raises(ValueError, match="needs qhigh"):
            dequantize_weight(qw, s, off, bits, 64)
    with pytest.raises(ValueError, match="needs qhigh"):
        dequantize_weight(qw, s, off, 4, 64, qw)


def test_dequantize_weight_reads_the_w5_w6_high_bit_planes():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    from make_hb_cbin import pack_high
    torch.manual_seed(0)
    for bits in (5, 6):
        q = torch.randint(0, 2 ** bits, (256, 96), dtype=torch.uint8)
        q[0, 0], q[1, 0] = 2 ** bits - 1, 0  # extremes: the top bit of a word is the sign bit of the int32
        s, o = torch.rand(4, 96).half() + 0.01, torch.randn(4, 96).half()
        w = dequantize_weight(pack_w4((q & 15).to(torch.int32)), s, o, bits, 64, pack_high(q, bits))
        assert torch.equal(w, q.float() * s.float().repeat_interleave(64, 0) + o.float().repeat_interleave(64, 0))
        if torch.cuda.is_available():  # the same on the GPU (the ranges follow qhigh's device)
            wc = dequantize_weight(pack_w4((q & 15).to(torch.int32)).cuda(), s.cuda(), o.cuda(), bits, 64,
                                   pack_high(q, bits).cuda())
            assert torch.equal(wc.cpu(), w)
