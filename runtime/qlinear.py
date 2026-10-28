"""Group-quantized DP4A linear layer (W4 or W8 weights; INT8 activations with one FP32 scale per 64-element chunk).

Weight representation (see kernels/carthage_qlinear.cu):
    w[k, n] = scales[g, n] * q[k, n] + offsets[g, n],   g = k // group
W4: q unsigned 0..15, asymmetric min/max per group (offsets = group min).
    When offsets is None, q encodes signed values -8..7 as q_signed + 8 and the implicit offset is -8 * scale.
W8: q signed -127..127, symmetric per group (offsets = None).
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn

import carthage_qlinear

CLIP_SEARCH = False  # MSE-optimal per-group clipping; off: on WikiText-2 it raised 0.5B ppl 33.6 -> 34.7, 1.5B unchanged

# Nibble slot for k-offset 0..7 inside a uint32: k0,k4,k1,k5,k2,k6,k3,k7 -> slot index of each k
_W4_SLOT = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])


def pack_w4(q: torch.Tensor) -> torch.Tensor:
    """q: [K, N] integer tensor with values 0..15 -> [K/8, N] int32 in the kernel's nibble order."""
    K, N = q.shape
    assert K % 8 == 0
    q = q.to(torch.int64).view(K // 8, 8, N)
    packed = torch.zeros(K // 8, N, dtype=torch.int64, device=q.device)
    for k in range(8):
        packed |= q[:, k, :] << (4 * int(_W4_SLOT[k]))
    return (packed - (packed >= 2**31).to(torch.int64) * 2**32).to(torch.int32)  # reinterpret as signed


def unpack_w4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_w4: [K/8, N] int32 -> [K, N] int64 in 0..15."""
    p = packed.to(torch.int64) & 0xFFFFFFFF
    Kp, N = p.shape
    out = torch.empty(Kp, 8, N, dtype=torch.int64, device=p.device)
    for k in range(8):
        out[:, k, :] = (p >> (4 * int(_W4_SLOT[k]))) & 0xF
    return out.view(Kp * 8, N)


def unpack_high(qhigh: torch.Tensor, bits: int) -> torch.Tensor:
    """Inverse of tools/make_hb_cbin.py pack_high: qhigh [K/64 * HW, N] int32 -> [K, N] int64 high bits (code >> 4)."""
    HB = bits - 4
    HW, PER = (4 if HB == 2 else 2), 32 // HB // 4
    R, N = qhigh.shape
    w = (qhigh.to(torch.int64) & 0xFFFFFFFF).view(R // HW, HW, 1, 1, N)
    dev = qhigh.device
    shift = 8 * torch.arange(4, device=dev).view(1, 1, 1, 4, 1) + HB * torch.arange(PER, device=dev).view(1, 1, PER, 1, 1)
    return ((w >> shift) & (2 ** HB - 1)).reshape(R // HW * 64, N)


def pack_w8(q: torch.Tensor) -> torch.Tensor:
    """q: [K, N] int8 values -> [K/4, N] int32 with 4 consecutive k per word (little-endian bytes)."""
    K, N = q.shape
    assert K % 4 == 0
    return q.to(torch.int8).view(K // 4, 4, N).permute(0, 2, 1).contiguous().view(torch.int32).view(K // 4, N)


def hadamard_rotate(t: torch.Tensor) -> torch.Tensor:
    """t [..., K] fp32 -> every 64-wide block of the last dim times the orthonormal 64x64 Hadamard matrix (the
    rotation the activation quantizer applies with rotate=True; weights of such models are quantized as W R)."""
    h = torch.ones(1, 1, device=t.device)
    while h.shape[0] < 64:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    shp = t.shape
    return (t.reshape(*shp[:-1], shp[-1] // 64, 64) @ (h / 8.0)).reshape(shp)


def quantize_weight(W: torch.Tensor, bits: int = 4, group: int = 128
                    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """W: [N, K] (nn.Linear layout). Returns (qweight, scales [K/g, N] fp16, offsets [K/g, N] fp16 or None)."""
    N, K = W.shape
    assert K % group == 0 and group % 64 == 0, f"K={K} must be divisible by group={group} (multiple of 64)"
    Wg = W.detach().float().t().contiguous().view(K // group, group, N)  # [G, group, N]
    if bits == 4:
        wmin = Wg.amin(1, keepdim=True)
        wmax = Wg.amax(1, keepdim=True)
        if CLIP_SEARCH:  # per group, shrink the range toward its centre if that lowers the rounding error
            best_err = None
            lo_best, hi_best = wmin, wmax
            for r in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
                c, h = (wmax + wmin) / 2, (wmax - wmin) / 2 * r
                lo, hi = c - h, c + h
                sc = ((hi - lo) / 15.0).clamp(min=1e-8)
                err = ((torch.clamp(torch.round((Wg - lo) / sc), 0, 15) * sc + lo - Wg) ** 2).sum(1, keepdim=True)
                if best_err is None:
                    best_err = err
                else:
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    lo_best, hi_best = torch.where(better, lo, lo_best), torch.where(better, hi, hi_best)
            wmin, wmax = lo_best, hi_best
        scale = ((wmax - wmin) / 15.0).clamp(min=1e-8)
        # fp16 round-trip of scale/offset before computing q, so q matches what the kernel will use
        scale = scale.half().float().clamp(min=6e-8)
        off = wmin.half().float()
        q = torch.clamp(torch.round((Wg - off) / scale), 0, 15).view(K, N)
        return pack_w4(q), scale.view(K // group, N).half(), off.view(K // group, N).half()
    if bits == 8:
        scale = (Wg.abs().amax(1, keepdim=True) / 127.0).clamp(min=1e-8).half().float().clamp(min=6e-8)
        q = torch.clamp(torch.round(Wg / scale), -127, 127).view(K, N)
        return pack_w8(q), scale.view(K // group, N).half(), None
    raise ValueError(f"bits must be 4 or 8, got {bits}")


def repack_gptq(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor, zero_plus_one: bool = True,
                chunk: int = 4096) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Converts a 4-bit GPTQ linear (desc_act=False) to this kernel's format without dequantizing.

    GPTQ: qweight [K/8, N] int32, row 8i+j stored at bits 4j of qweight[i]; qzeros [K/g, N/8] int32, column 8c+j at
    bits 4j; scales [K/g, N]; w = scale * (q - z) with z = stored_zero + 1 in the original ("v1") GPTQ format.
    Returns (qweight in kernel nibble order, scales fp16, offsets fp16) with w = scale * q + offset.
    """
    Kp, N = qweight.shape
    out = torch.empty_like(qweight)
    for n0 in range(0, N, chunk):  # int64 temporaries stay small
        old = qweight[:, n0:n0 + chunk].to(torch.int64) & 0xFFFFFFFF
        new = torch.zeros_like(old)
        for k in range(8):
            new |= ((old >> (4 * k)) & 0xF) << (4 * int(_W4_SLOT[k]))
        out[:, n0:n0 + chunk] = (new - (new >= 2**31).to(torch.int64) * 2**32).to(torch.int32)
    zp = qzeros.to(torch.int64) & 0xFFFFFFFF
    z = torch.stack([(zp >> (4 * j)) & 0xF for j in range(8)], -1).view(zp.shape[0], -1)[:, :N].float()
    if zero_plus_one:
        z = z + 1
    s = scales.float()
    return out, scales.half().contiguous(), (-s * z).half().contiguous()


def dequantize_weight(qweight: torch.Tensor, scales: torch.Tensor, offsets: Optional[torch.Tensor],
                      bits: int, group: int, qhigh: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Returns the effective fp32 weight [K, N] the kernel computes with (W4 / W8, and W5 / W6 given their qhigh)."""
    if bits not in (4, 5, 6, 8):
        raise ValueError(f"dequantize_weight: W{bits} is not a W4 / W5 / W6 / W8 layout")
    if (qhigh is not None) != (bits in (5, 6)) or bits in (5, 6) and offsets is None:
        raise ValueError(f"dequantize_weight: W{bits} needs qhigh and offsets exactly for W5 / W6")
    if bits == 4:
        q = unpack_w4(qweight).float()
    elif qhigh is not None:  # W5 / W6: low nibble in the W4 qweight, the high bits in qhigh
        q = (unpack_w4(qweight) | unpack_high(qhigh, bits) << 4).float()
    else:
        Kp, N = qweight.shape
        q = qweight.contiguous().view(torch.int8).view(Kp, N, 4).permute(0, 2, 1).reshape(Kp * 4, N).float()
    K = q.shape[0]
    s = scales.float().repeat_interleave(group, 0)[:K]
    w = q * s
    if offsets is not None:
        w = w + offsets.float().repeat_interleave(group, 0)[:K]
    elif bits == 4:
        w = w - 8.0 * s
    return w


def to_cpu_layout(qweight: torch.Tensor, scales: torch.Tensor, offsets: Optional[torch.Tensor], bits: int
                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU W4 layout -> CPU kernel layout: w [N, K/2] uint8 where, per 32-k block, byte j = q[k0+j] | q[k0+16+j] << 4;
    scales/offsets transposed to [N, K/group] fp16 (the kernel's format, kernels/cpu_moe.h; an empty offsets tensor
    means symmetric W4 and the CPU kernel reconstructs offset = -8 * scale).
    W4 only."""
    assert bits == 4, "CPU path supports W4 weights"
    Kp, N = qweight.shape
    K = Kp * 8
    w = torch.empty(N, K // 2, dtype=torch.uint8)
    for n0 in range(0, N, 2048):  # column chunks on qweight's device keep temporaries small (a 7B MLP is 68M weights)
        q = unpack_w4(qweight[:, n0:n0 + 2048]).to(torch.uint8).t().contiguous()  # [n, K]
        blk = q.view(q.shape[0], K // 32, 2, 16)
        w[n0:n0 + q.shape[0]] = (blk[:, :, 0, :] | (blk[:, :, 1, :] << 4)).reshape(q.shape[0], K // 2).cpu()
        del q, blk
    s = scales.half().cpu().t().contiguous()
    o = offsets.half().cpu().t().contiguous() if offsets is not None else torch.empty((0, 0), dtype=torch.float16)
    return w, s, o


class CarthageQLinear(nn.Module):
    """Drop-in replacement for nn.Linear running the group-quantized DP4A kernel."""

    def __init__(self, in_features: int, out_features: int, bits: int, group: int, has_offsets: bool, bias: bool):
        super().__init__()
        self.in_features, self.out_features, self.bits, self.group = in_features, out_features, bits, group
        rows = in_features // (8 if bits == 4 else 4)
        self.register_buffer("qweight", torch.empty(rows, out_features, dtype=torch.int32))
        scales = torch.empty(in_features // group, out_features, dtype=torch.float16)
        self.register_buffer("scales", scales)
        self.register_buffer("offsets", torch.empty_like(scales) if has_offsets else None)
        self.register_buffer("bias", torch.empty(out_features, dtype=torch.float16) if bias else None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, bits: int = 4, group: int = 128) -> "CarthageQLinear":
        qw, s, off = quantize_weight(linear.weight.data, bits, group)
        layer = cls(linear.in_features, linear.out_features, bits, group, off is not None, linear.bias is not None)
        dev = linear.weight.device
        layer.qweight = qw.to(dev)
        layer.scales = s.to(dev)
        layer.register_buffer("offsets", off.to(dev) if off is not None else None)  # replaces the empty buffer
        if linear.bias is not None:
            layer.bias = linear.bias.data.half().to(dev)
        return layer

    @staticmethod
    def supports(linear: nn.Linear, group: int) -> bool:
        return linear.in_features % group == 0 and group % 64 == 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return carthage_qlinear.qlinear(x.half(), self.qweight, self.scales, self.offsets, self.bias,
                                        self.bits, self.group)

    def forward_q(self, a: torch.Tensor, xs: torch.Tensor, asum: torch.Tensor) -> torch.Tensor:
        """Run on already-quantized activations (lets q/k/v or gate/up share one quantization)."""
        return carthage_qlinear.qlinear_q(a, xs, asum, self.qweight, self.scales, self.offsets, self.bias,
                                          self.bits, self.group)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, W{self.bits}A8, group={self.group}"
