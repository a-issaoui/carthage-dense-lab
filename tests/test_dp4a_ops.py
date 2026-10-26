"""Argument checks of the legacy carthage_dp4a extension (red-team 15.3-15.6, 15.11, 15.13): every launcher receives
raw pointers plus dimensions derived from one operand, so a mis-shaped / misplaced operand must be rejected first."""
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
