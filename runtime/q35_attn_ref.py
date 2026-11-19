"""The byte-level reference of a qwen3_5_moe attention layer's mixer (N35 stage 4, P7): what Engine::gated_attention
(native/engine_forward.cu) must reproduce bit for bit, built from the shared kernels through the torch extension.

    h = RMSNorm(x)                       carthage_qlinear.rms_norm, fp32 gain
    q, k, v, gate = W h                  one INT8 quantisation of h, four GEMVs
    q, k = RMSNorm per head              the same kernel over [rows x heads, head_dim]
    q, k = rotary over the first R       torch re-expression (below)
    K, V written at (slot, position)     torch re-expression
    att = attention(q, K, V)             carthage_qlinear.decode_attention; a pass of more than PA2_MIN_ROWS rows
                                         at head dim 256: carthage_qlinear.prefill_attention_pa2 (G614 a, the
                                         engine's selection, CARTHAGE_PA2 there, `pa2` here)
    att = att * sigmoid(gate)            carthage_qlinear.attn_gate
    x = x + O att                        carthage_qlinear.qlinear, then the fp16 add (torch re-expression)

The three re-expressions are exact because each is one IEEE operation per rounding (the plan's section 0, level A):
native/ops.cu is not in the extension. tests/test_q35_attention.py holds the native engine to this file."""
import dataclasses
from typing import Optional, Tuple

import carthage_qlinear
import torch

# Engine::gated_attention's PA2 selection (native/engine_forward.cu, dispatch.json attn.gate.pa2): head dim 256 and
# more rows than the launcher's own floor (kernels/carthage_prefill_flash.cu: M <= 16 is refused)
PA2_HEAD_DIM, PA2_MIN_ROWS = 256, 16

# (qweight, scales, offsets or None, bits, group) of a quantised matrix, on the device
Linear = Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int, int]


@dataclasses.dataclass(frozen=True)
class AttentionWeights:
    """One attention layer of the file, on the device: fp32 gains, quantised matrices."""
    in_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    q: Linear
    q_gate: Linear
    k: Linear
    v: Linear
    o: Linear


def rope_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [rows, heads, D] fp16, cos / sin [rows, R] fp32 (each row's position): the first R values of every head
    rotate in the half layout, half(half(x * cos) + half(rot * sin)); the rest pass through."""
    width = cos.shape[-1]
    half = width // 2
    xr = x[..., :width].float()
    rot = torch.cat([-xr[..., half:], xr[..., :half]], -1)
    y = ((xr * cos[:, None, :]).half().float() + (rot * sin[:, None, :]).half().float()).half()
    return torch.cat([y, x[..., width:]], -1)


def gated_attention(w: AttentionWeights, x: torch.Tensor, slot: int, start: int, k_cache: torch.Tensor,
                    v_cache: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor, heads: int, eps: float,
                    scale: float, pa2: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [rows, hidden] fp16 at positions start.. of `slot`; k_cache / v_cache [slots, KV heads, length, D] fp16 are
    written in place; rope_cos / rope_sin [length, R] fp32. Returns (the gated attention [rows, heads x D], O's output
    [rows, hidden], the stream after the add [rows, hidden]), all fp16."""
    rows, kv_heads, dim = x.shape[0], k_cache.shape[1], k_cache.shape[3]
    pos = torch.arange(start, start + rows, device=x.device)
    slots = torch.full((rows,), slot, dtype=torch.int64, device=x.device)
    h = carthage_qlinear.rms_norm(x.contiguous(), w.in_norm, eps)
    a, xs, asum = carthage_qlinear.quantize_per_token(h, False)

    def proj(m: Linear) -> torch.Tensor:
        return carthage_qlinear.qlinear_q(a, xs, asum, m[0], m[1], m[2], None, m[3], m[4])

    def head_norm(p: torch.Tensor, gain: torch.Tensor, n: int) -> torch.Tensor:
        return carthage_qlinear.rms_norm(p.reshape(rows * n, dim).contiguous(), gain, eps).view(rows, n, dim)

    cos, sin = rope_cos[pos], rope_sin[pos]
    q = rope_partial(head_norm(proj(w.q), w.q_norm, heads), cos, sin)
    k_cache[slot, :, pos] = rope_partial(head_norm(proj(w.k), w.k_norm, kv_heads), cos, sin).transpose(0, 1)
    v_cache[slot, :, pos] = proj(w.v).view(rows, kv_heads, dim).transpose(0, 1)
    if pa2 and dim == PA2_HEAD_DIM and rows > PA2_MIN_ROWS:
        att = carthage_qlinear.prefill_attention_pa2(q.contiguous(), k_cache, v_cache, slot, start, scale, 0, 0.0)
    else:
        att = carthage_qlinear.decode_attention(q.contiguous(), k_cache, v_cache, slots, pos, scale, 0, 0.0)
    att = carthage_qlinear.attn_gate(att.reshape(rows, heads * dim).contiguous(), proj(w.q_gate))
    y = carthage_qlinear.qlinear(att, w.o[0], w.o[1], w.o[2], None, w.o[3], w.o[4], False)
    return att, y, (x.float() + y.float()).half()
