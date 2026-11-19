"""Test-only helper (not a test): the kernel-backed reference of a whole qwen3_5_moe pass (N35 P11), one slot:
what Engine::forward (native/engine_forward.cu) must reproduce bit for bit on the tiny model.

    x = embedding(ids)                           torch re-expression of embed_w8_kernel (one multiply, one rounding)
    per layer:
      DeltaNet   x = x + mixer(RMSNorm(x))       tests/q35_dn.py KernelRef on the slot's state
      attention  x = x + O(att * sigmoid(gate))  runtime/q35_attn_ref.py on the slot's K / V
      x = x + MoE(RMSNorm(x))                    tests/q35_moe_ref.py, the gated shared expert included
    logits = head(RMSNorm(x))                    one quantisation, the head's GEMV

Every block is the extension's op over the kernel sources the native runtime launches, so a pass of n rows here takes
the kernels a native pass of n rows takes (the row-wise GEMV up to 16 rows, the GEMM above). The residual add is one
fp32 add rounded to fp16. `mutant` breaks the composition on purpose (the tests check they see it):
    skip_mixer:<layer>   that layer's mixer is not run (no residual, no state / K / V written)
    swap_types           layers 0 and 1 run in the other order (the type pattern attention, DeltaNet, ...)
    no_shared_gate       the shared expert is added without its sigmoid gate
    double_state:<layer> that DeltaNet layer's mixer runs twice on its rows, the second output dropped: the pass's own
                         logits are unchanged, the state is one pass ahead (a retried pass on a torn slot)
    no_residual:<layer>  that DeltaNet layer's mixer output replaces the stream instead of being added to it
    wrong_gain           layer 0's post norm takes the gain of its input norm
    stale_group          the expert block of a pass of several rows reads the post-norm rows of the pass before it when
                         that pass had as many (a group of batched pieces whose block does not switch pieces)
    drop_window          every pass after the slot's first starts its DeltaNet layers on a zeroed conv window (the
                         window not carried across a cut; the state S is)
    split_combine        the batched expert path adds each routed expert's weighted output to the fp32 accumulator
                         with the product and the sum rounded apart, instead of the engine's one FMA"""
import importlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

import q35_dn
from q35_moe_ref import MoeRef
from q35_tiny import Cbin

FNV_SEED, FNV_PRIME, MASK = 0xcbf29ce484222325, 0x100000001b3, 0xFFFFFFFFFFFFFFFF


def fnv1a64(data: bytes, h: int = FNV_SEED) -> int:
    for v in data:
        h = ((h ^ v) * FNV_PRIME) & MASK
    return h


class ModelRef:
    def __init__(self, model: Path, max_len: int, mutant: str = "", mapped: bool = False, pa2: bool = True,
                 dn_chunked: bool = True):
        """mapped: the file is mapped read-only (the real model: the experts are never held, only the routed slots).
        pa2: the engine's CARTHAGE_PA2 (G614 a: the gated attention's PA2 above 16 rows at head dim 256).
        dn_chunked: the DeltaNet step takes the engine's selection on the pass's positions (N5 G614 b: a pass's whole
        grid chunks chunk-parallel); False: every row on the serial step (the pre-G614 engine, tests'
        reassociation baseline)."""
        import carthage_qlinear as ext
        assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
        self.ext, self.c, self.max_len, self.mutant = ext, Cbin(model, mapped=mapped), max_len, mutant
        self.pa2 = pa2
        self.dn_chunked = dn_chunked
        c, g = self.c, self.c.config
        self.types: List[str] = list(g["layer_types"])
        assert set(self.types) <= {"deltanet", "attention"}, self.types
        self.eps, self.heads, self.kv_heads, self.dim = float(g["eps"]), g["heads"], g["kv_heads"], g["head_dim"]
        assert g["embed_scale"] == 1.0 and g["attn_scale"] is None and not g.get("hadamard", False)
        self.attn: Any = importlib.import_module("runtime.q35_attn_ref")
        self.dn = q35_dn.KernelRef(model, slots=1, cbin=c,
                                   layers=[i for i, t in enumerate(self.types) if t == "deltanet"])
        self.moe = MoeRef(c, split_combine=mutant == "split_combine")

        def lin(name: str) -> tuple:
            qw, sc, off, bits, group = c.linear(name)
            return qw.cuda(), sc.cuda(), None if off is None else off.cuda(), bits, group

        self.embed, self.head = c.linear("embed"), lin("lm_head")
        assert self.embed[3] == 8 and self.embed[2] is None
        self.gain = {n: c.get(n).cuda() for n in c.tensors if n.endswith(("in_norm", "post_norm")) or n == "final_norm"}
        self.aw = {li: self.attn.AttentionWeights(*(c.get(f"layers.{li}.{n}").cuda() for n in ("in_norm", "q_norm", "k_norm")),
                                                  *(lin(f"layers.{li}.{n}") for n in ("q", "q_gate", "k", "v", "o")))
                   for li, t in enumerate(self.types) if t == "attention"}
        self.cos, self.sin = c.get("rope_cos").cuda(), c.get("rope_sin").cuda()
        self.kc = {li: torch.zeros(1, self.kv_heads, max_len, self.dim, dtype=torch.float16, device="cuda")
                   for li in self.aw}
        self.vc = {li: torch.zeros_like(k) for li, k in self.kc.items()}
        self.len = 0
        self.stale: Dict[int, torch.Tensor] = {}  # the stale_group mutant: layer -> the last wide pass's post-norm rows
        self.trace: Optional[List[Tuple[str, torch.Tensor]]] = None  # (stage, rows) of every pass, when a list

    def note(self, stage: str, rows: torch.Tensor) -> None:
        if self.trace is not None:
            self.trace.append((stage, rows.cpu()))

    def reset(self) -> None:
        self.len = 0
        self.stale = {}
        self.dn.reset(0)

    def embedding(self, ids: List[int]) -> torch.Tensor:
        """runtime/engine.py QLinear.embed: int8 q of the id's column times its group's fp16 scale, rounded to fp16."""
        qw, sc, _, _, group = self.embed
        i = torch.tensor(ids)
        cols = qw.index_select(1, i)
        q = cols.contiguous().view(torch.int8).view(cols.shape[0], len(ids), 4).permute(0, 2, 1)
        q = q.reshape(cols.shape[0] * 4, len(ids)).float()
        return (q * sc.index_select(1, i).float().repeat_interleave(group, 0)).t().contiguous().half().cuda()

    def norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if self.mutant == "wrong_gain" and name == "layers.0.post_norm":
            name = "layers.0.in_norm"
        return self.ext.rms_norm(x.contiguous(), self.gain[name], self.eps)

    def forward(self, ids: List[int], last_only: bool = False) -> torch.Tensor:
        """One pass of len(ids) rows at the slot's next positions -> every row's logits [n, vocab] fp16, on the CPU.
        last_only: the head on the last row alone, [1, vocab], as the engine's prefill runs it (one row: the GEMV; the
        head over a pass above 16 rows is the GEMM, whose bytes differ on the real file)."""
        n = len(ids)
        assert n >= 1 and self.len + n <= self.max_len
        x = self.embedding(ids)
        if self.mutant == "drop_window" and self.len:
            for li in self.dn.layers:
                self.dn.win[li].zero_()
        order = list(range(len(self.types)))
        if self.mutant == "swap_types":
            order[0], order[1] = order[1], order[0]
        for li in order:
            p = f"layers.{li}."
            if self.mutant == f"skip_mixer:{li}":
                pass
            elif self.types[li] == "deltanet":
                h = self.norm(x, p + "in_norm").cpu()
                at = self.len if self.dn_chunked else None
                y = self.dn.mix(li, [0] * n, h, at)["y"].cuda()
                if self.mutant == f"double_state:{li}":
                    self.dn.mix(li, [0] * n, h, at)
                x = y if self.mutant == f"no_residual:{li}" else (x.float() + y.float()).half()
            else:
                x = self.attn.gated_attention(self.aw[li], x, 0, self.len, self.kc[li], self.vc[li], self.cos, self.sin,
                                              self.heads, self.eps, self.dim ** -0.5, self.pa2)[2]
            self.note(f"{li}.mixer", x)
            hm = self.norm(x, p + "post_norm")
            if self.mutant == "stale_group" and n > 1:
                before = self.stale.get(li)
                self.stale[li] = hm
                if before is not None and before.shape == hm.shape:
                    hm = before
            idx, _, y = self.moe.block(li, hm, gated=self.mutant != "no_shared_gate")
            x = (x.float() + y.float()).half()
            self.note(f"{li}.experts", idx.sort(1).values)
            self.note(f"{li}.moe", x)
        self.len += n
        a = self.ext.quantize_per_token(self.norm(x[-1:] if last_only else x, "final_norm"), False)
        qw, sc, off, bits, group = self.head
        return self.ext.qlinear_q(*a, qw, sc, off, None, bits, group).cpu()

    def digest(self) -> int:
        """Engine::kv_digest of a one-slot MoE engine: per attention layer K then V, each KV head's committed rows in
        the cache's stored order (KV1: dim d of a row at (d % 32) * (D / 32) + d / 32), then per DeltaNet layer the
        state and the conv's window (dn_digest)."""
        d = torch.arange(self.dim)
        at = (d % 32) * (self.dim // 32) + d // 32
        h = FNV_SEED
        for li in sorted(self.kc):
            for cache in (self.kc[li], self.vc[li]):
                rows = cache[0, :, :self.len].cpu()
                stored = torch.empty_like(rows)
                stored[..., at] = rows
                for hd in range(self.kv_heads):
                    if self.len:
                        h = fnv1a64(stored[hd].contiguous().numpy().tobytes(), h)
        for li in self.dn.layers:
            for t in (self.dn.S[li], self.dn.win[li]):
                h = fnv1a64(t.cpu().contiguous().numpy().tobytes(), h)
        return h
