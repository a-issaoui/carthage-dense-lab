"""Test-only helper (not a test): the kernel-backed reference of a qwen3_5_moe MoE block, shared by
tests/test_q35_moe.py (P9: the block alone) and tests/q35_model_ref.py (P11: the whole model).

The same kernels through the torch extensions (carthage_qlinear, carthage_cpu) on the tensors of the file, in the
oracle's order (runtime/engine.py's shared expert; runtime/moe.py: _cpu_forward below BATCH_MIN rows, and from
BATCH_MIN rows the batched pass, each expert once over its rows through the GPU kernels as _run does, on the stored
slot repacked to their format). Between MOE_ROWS and BATCH_MIN rows the block runs in the engine's sub-chunks of
MOE_ROWS rows: a row's routed experts are summed in ascending order either way, but the shared expert's linears take
the row-wise kernels on a sub-chunk and the GEMM on a longer call, and those differ in the last bit on the real file
(3 values of layer 0's 20 rows [measured, research/n5/results/n35/p11/q35_real.json]). The batched pass's
weighted combine is the engine's one FMA per routed expert (fma_f32), where runtime/moe.py's index_add_ rounds the
product and the sum apart: the bytes the quality gates measured (N5 G544)."""
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from q35_tiny import Cbin

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
from carthage_cost import moe  # noqa: E402
from runtime.qlinear import pack_w4  # noqa: E402


def expert_parts(c: Cbin, li: int, e: int) -> List[torch.Tensor]:
    """The nine tensors of carthage_cpu.moe_expert (gate, up, down: w u8 [N, K/2], scales, offsets fp16 [N, K/group]),
    read from the stored slot at the header's offsets: the file's bytes, nothing converted."""
    mo, hidden = c.config["moe"], c.config["hidden"]
    inter = mo["inter"]
    slot = np.frombuffer(c.raw(f"layers.{li}.experts"), np.uint8).reshape(-1, mo["slot_bytes"])[e]
    out = []
    for part in range(3):
        k, n = (hidden, inter) if part < 2 else (inter, hidden)
        o = mo["offs"][3 * part:3 * part + 3]
        out.append(torch.from_numpy(slot[o[0]:o[0] + n * k // 2].copy()).view(n, k // 2))
        out += [torch.from_numpy(slot[x:x + n * (k // mo["group"]) * 2].copy().view(np.float16)).view(n, -1)
                for x in o[1:]]
    return out


def gpu_parts(parts: List[torch.Tensor]) -> List[List[torch.Tensor]]:
    """The same expert in the GPU kernels' format (what the batched pass converts a slot to, losslessly): byte j of
    a 32-k block holds q[k0 + j] in its low nibble and q[k0 + 16 + j] in its high one -> pack_w4's [K / 8, N] words;
    scales and offsets [K / group, N]."""
    out = []
    for w, sc, off in (parts[0:3], parts[3:6], parts[6:9]):
        b = w.view(w.shape[0], -1, 16)
        q = torch.stack([b & 0xF, b >> 4], 2).reshape(w.shape[0], -1)
        out.append([pack_w4(q.T.contiguous()).cuda(), sc.T.contiguous().cuda(), off.T.contiguous().cuda()])
    return out


def fma_f32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """a * b + c on fp32 tensors with one rounding, exactly as CUDA's __fmaf_rn (finite values). a * b of two fp32 is
    exact in fp64 (48 significant bits <= 53); the sum is rounded to odd in fp64 (TwoSum's exact error decides the
    last bit), and a value rounded to odd with at least 2 more bits than the target rounds to fp32 as the exact sum
    would (Boldo and Melquiond, IEEE Trans. Computers 57(4), 2008): no double rounding."""
    p, c64 = a.double() * b.double(), c.double()
    s = p + c64
    bb = s - p
    err = (p - (s - bb)) + (c64 - bb)  # TwoSum: s + err == p + c64 exactly
    even = (s.view(torch.int64) & 1) == 0
    inf = torch.full_like(s, float("inf"))
    s = torch.where((err != 0) & even, torch.nextafter(s, torch.where(err > 0, inf, -inf)), s)
    return s.float()


class MoeRef:
    """The block of every layer of one file; the experts and the shared expert's matrices are read once (a mapped
    file's experts every time they are routed: 1.6 MB a slot on the real model, 10,240 slots)."""

    def __init__(self, c: Cbin, split_combine: bool = False):
        """split_combine: a mutant for the tests, the batched pass's weighted add with the product and the sum rounded
        apart (runtime/moe.py's index_add_) instead of the engine's one FMA."""
        assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
        self.split_combine = split_combine
        self.c, self.hidden, self.k = c, int(c.config["hidden"]), int(c.config["experts_per_tok"])
        self.parts: Dict[Tuple[int, int], List[torch.Tensor]] = {}
        self.shared: Dict[int, Dict[str, list]] = {}

    def block(self, li: int, h: torch.Tensor, gated: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """h [rows, hidden] fp16 on the device -> (routed ids [rows, k], weights [rows, k], the block's output [rows,
        hidden] fp16), on the device. gated=False drops the shared expert's sigmoid gate (a mutant for the tests)."""
        import carthage_cpu
        import carthage_qlinear
        c, cfg, group, p = self.c, self.c.config, self.c.config["moe"]["group"], f"layers.{li}."
        rows = h.shape[0]
        if moe.MOE_ROWS < rows < moe.BATCH_MIN:  # the engine's sub-chunks: the shared expert row-wise, never the GEMM
            parts = [self.block(li, h[i:i + moe.MOE_ROWS].contiguous(), gated) for i in range(0, rows, moe.MOE_ROWS)]
            return torch.cat([q[0] for q in parts]), torch.cat([q[1] for q in parts]), torch.cat([q[2] for q in parts])
        # the family renormalises its top-k weights (runtime/engine.py), whatever a header says: check_q35 requires it
        _, idx, w = carthage_qlinear.moe_route(h, c.get(p + "router").cuda(), self.k, True,
                                               float(cfg.get("routed_scale", 1.0)))
        idx_l, w_l, hc = idx.cpu().tolist(), w.float().cpu().tolist(), h.float().cpu()
        batched = rows >= moe.BATCH_MIN
        acc = torch.zeros(rows, self.hidden, device="cuda" if batched else "cpu")
        for e in sorted({e for row in idx_l for e in row}):  # ascending experts, rows ascending, fp32
            sel = [r for r in range(len(idx_l)) if e in idx_l[r]]
            wts = torch.tensor([w_l[r][idx_l[r].index(e)] for r in sel], dtype=torch.float32)
            ex = self.parts.get((li, e)) or expert_parts(c, li, e)
            if not c.mapped:  # a mapped file (the real model) is read again: its page cache holds the slot, not this
                self.parts[(li, e)] = ex
            if not batched:
                carthage_cpu.moe_expert(hc, torch.tensor(sel), wts, *ex, group, acc)
                continue
            ri = torch.tensor(sel, device="cuda")
            qa = carthage_qlinear.quantize_per_token(h.index_select(0, ri).contiguous(), False)
            g, u, d = gpu_parts(ex)
            m = F.silu(carthage_qlinear.qlinear_q(*qa, *g, None, 4, group)) * \
                carthage_qlinear.qlinear_q(*qa, *u, None, 4, group)
            part = carthage_qlinear.qlinear(m, *d, None, 4, group, False).float()
            if self.split_combine:
                acc.index_add_(0, ri, part * wts.cuda()[:, None])
                continue
            # native/ops.cu scatter_add_weighted_kernel: acc = fmaf(w, y, acc), one rounding (rows are unique per expert)
            acc.index_copy_(0, ri, fma_f32(wts.cuda()[:, None].expand_as(part), part, acc.index_select(0, ri)))
        y = acc.cuda().half()
        a = carthage_qlinear.quantize_per_token(h, False)
        if li not in self.shared:
            self.shared[li] = {n: [t.cuda() if isinstance(t, torch.Tensor) else t for t in c.linear(p + "sh_" + n)]
                               for n in ("gate", "up", "down")}
            self.shared[li]["router"] = [c.get(p + "sh_router").reshape(-1).cuda()]
        lin = self.shared[li]
        m = F.silu(carthage_qlinear.qlinear_q(*a, *lin["gate"][:3], None, *lin["gate"][3:])) * \
            carthage_qlinear.qlinear_q(*a, *lin["up"][:3], None, *lin["up"][3:])
        sh = carthage_qlinear.qlinear(m, *lin["down"][:3], None, *lin["down"][3:], False)
        gate = carthage_qlinear.gate_sigmoid(h, lin["router"][0]) if gated else torch.ones(rows, device="cuda")
        return idx, w, y + (sh.float() * gate[:, None]).half()
