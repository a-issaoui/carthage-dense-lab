#!/usr/bin/env python3
"""N35 KAT stage 4, package P3 (research/n5/plans/2026-11-17_kat_stage4_native_decode.md, Q1): which activation
convention is safe for the qwen3_5_moe family, measured on the CPU before any kernel is written.

    CUDA_VISIBLE_DEVICES="" nice -n 19 python3 -B q35_precision.py tiny            q35_precision_tiny.json
    CUDA_VISIBLE_DEVICES="" nice -n 19 python3 -B q35_precision.py growth          q35_precision_growth.json
    CUDA_VISIBLE_DEVICES="" nice -n 19 python3 -B q35_precision.py real --model DIR --scratch DIR [--last N]
    python3 -B q35_precision.py cost                                               q35_precision_cost.json [calc]

The emulation is FloatOracle's layer (runtime/engine.py) with the engine's roundings inserted. It is a second copy of
the layer's operation order, held to the oracle by tests/test_q35_precision.py: with every switch off it returns the
oracle's bytes. Rounding points, each read in the code (none invented):
  - INT8 activations: per row and 64-wide chunk, amax = max(1e-8, max |v|), q = clamp(rint(v * (127 / amax)), -127,
    127), value = (amax / 127) * q, all fp32 (kernels/carthage_qlinear.cu:86-95; the CPU experts' copy
    kernels/cpu_moe.cpp:34-40). The GEMV sums scale * q products in fp32; here the dequantised activation meets the
    dequantised weight in one matmul (equal up to fp32 summation order).
  - norm: half(half(x * r) * gain), r = rsqrt(mean(x^2) + eps) in fp32 (kernels/carthage_qlinear.cu:222-224).
  - residual add: half(x + r) (kernels/carthage_qlinear.cu:244). GEMV output: half (:446).
  - RoPE: half(half(x * cos) + half(rot * sin)) after the head norm (native/ops.cu:133-146).
  - shared expert: half(half(silu(g)) * u) (kernels/carthage_qlinear.cu:280-281), y = half(y + half(sh * gate))
    (native/ops.cu:410-411). Routed experts: fp32 inside (h INT8, gate / up fp32, SiLU * up fp32, INT8 from fp32,
    down fp32, weighted sum fp32), then half (kernels/cpu_moe.cpp:132-143, native/engine_moe.cu:174).
  - router, shared gate and the DeltaNet a / b rows: fp32 dot products over the fp16 h (float rows, no INT8).
  - the DeltaNet state S and the conv arithmetic are fp32 in every convention.
Not emulated: the kernels' summation order and CUDA's exp / rsqrt (precision floor, 1e-5 relative on this model,
tests/fixtures/q35_model/tolerance.json), and the attention kernel's reassociation (torch attention on fp16 values).

CPU only: the process is refused unless CUDA_VISIBLE_DEVICES is empty."""
import argparse
import dataclasses
import importlib
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _p in (str(ROOT / "tests"), str(ROOT / "tools"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import runtime.engine as E  # noqa: E402

QCHUNK = 64  # kernels/carthage_gemv_body.cuh: activations are quantised per 64-wide chunk


@dataclasses.dataclass(frozen=True)
class Convention:
    """Where the engine's precision differs from the float oracle. All False = the oracle itself."""
    name: str
    what: str
    stream16: bool   # fp16 at every kernel boundary outside the DeltaNet mixer (stream, norms, GEMV outputs, KV, MoE sums)
    int8: bool       # INT8 activations into the quantised linears outside the DeltaNet mixer
    dn_int8: bool    # INT8 activations into in_proj_qkv, in_proj_z and out_proj
    dn_edge16: bool  # fp16 outputs of those three GEMVs and of the gated norm (the conv window then holds fp16 values)
    dn_h16: bool     # the DeltaNet layer's input norm writes fp16 (False: the mixer reads an fp32 h)


FLOAT = Convention("float", "the float oracle (every switch off)", False, False, False, False, False)
CONVENTIONS: Dict[str, Convention] = {c.name: c for c in (
    Convention("a", "stream fp16, INT8 into every quantised linear (the existing convention)", True, True, True, True, True),
    Convention("b", "as a, DeltaNet projections take fp16 activations (no INT8)", True, True, False, True, True),
    Convention("c", "as a outside the mixer; the DeltaNet block is fp32 inside (fp32 h, fp32 activations and outputs)",
               True, True, False, False, False),
    Convention("d", "as a, but the DeltaNet GEMVs and the gated norm write fp32 (INT8 in, fp32 out)", True, True, True, False, True),
    Convention("fp16_only", "diagnostic: every fp16 rounding of a, no INT8 anywhere", True, False, False, True, True),
    Convention("int8_only", "diagnostic: every INT8 quantiser of a, no fp16 rounding anywhere", False, True, True, False, False),
)}
DECIDED = ("a", "b", "c", "d")  # the task's candidates; the other two only split a's error into its two sources

# When a list: emu_deltanet appends (layer-agnostic) the decay factors' [min, median, max] of each call [measured]
DECAY_PROBE: Optional[List[List[float]]] = None
# The prefix drill-down only: when not None, the rounding of the residual stream itself (the layer's entry and its three
# adds) follows this instead of the convention's stream16, which then covers the points inside the branches only
RESID_OVERRIDE: Optional[bool] = None


def r16(x: torch.Tensor, on: bool = True) -> torch.Tensor:
    """Round to fp16 and back (round to nearest even, as __float2half)."""
    return x.to(torch.float16).to(x.dtype) if on else x


def quant_act(x: torch.Tensor) -> torch.Tensor:
    """The dequantised INT8 activation of x [n, K] (K a multiple of 64), in x's dtype; the arithmetic is fp32."""
    n, K = x.shape
    if K % QCHUNK:
        raise ValueError(f"an activation width of {K} is not a multiple of {QCHUNK}")
    v = x.to(torch.float32).reshape(n, K // QCHUNK, QCHUNK)
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    q = torch.round(v * (127.0 / amax)).clamp_(-127.0, 127.0)
    return ((amax / 127.0) * q).reshape(n, K).to(x.dtype)


def emu_lin(x: torch.Tensor, W: torch.Tensor, int8: bool, out16: bool) -> torch.Tensor:
    return r16((quant_act(x) if int8 else x) @ W.T, out16)


def emu_norm(x: torch.Tensor, w: torch.Tensor, eps: float, on: bool) -> torch.Tensor:
    if not on:
        return E.rms_norm_ref(x, w, eps)
    return r16(r16(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)) * w)


def emu_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, on: bool) -> torch.Tensor:
    if not on:
        return E.rope_rotate(x, cos, sin)
    R = cos.shape[-1]
    xr, half = x[..., :R], R // 2
    rot = torch.cat([-xr[..., half:], xr[..., :half]], -1)
    out = r16(r16(xr * cos[:, None]) + r16(rot * sin[:, None]))
    return out if R == x.shape[-1] else torch.cat([out, x[..., R:]], -1)


def emu_deltanet(P: Dict[str, torch.Tensor], h: torch.Tensor, S: torch.Tensor, conv: torch.Tensor, cfg: E.ModelConfig,
                 cv: Convention) -> torch.Tensor:
    """runtime.engine.deltanet_mix with the convention's roundings; the gates, the conv, the recurrence and the
    gated norm are fp32 arithmetic in every convention."""
    n, KH, VH, DK, DV = h.shape[0], cfg.dn_key_heads, cfg.dn_value_heads, cfg.dn_key_dim, cfg.dn_value_dim
    kd = KH * DK
    hq = quant_act(h) if cv.dn_int8 else h
    pre = r16(hq @ P["qkv"].T, cv.dn_edge16)
    z = r16(hq @ P["z"].T, cv.dn_edge16).view(n, VH, DV)
    beta = torch.sigmoid(h @ P["b"].T)
    decay = (-P["A_log"].exp() * F.softplus(h @ P["a"].T + P["dt_bias"])).exp()
    if DECAY_PROBE is not None:
        DECAY_PROBE.append([float(decay.min()), float(decay.median()), float(decay.max())])
    win = torch.cat([conv, pre.T], 1)
    conv.copy_(win[:, n:])
    qkv = F.silu((win.unfold(1, cfg.dn_conv, 1) * P["conv"][:, None, :]).sum(-1)).T

    def l2(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + E.DELTANET_L2_EPS)
    q = l2(qkv[:, :kd].view(n, KH, DK)).repeat_interleave(VH // KH, dim=1) * DK ** -0.5
    k = l2(qkv[:, kd:2 * kd].view(n, KH, DK)).repeat_interleave(VH // KH, dim=1)
    v = qkv[:, 2 * kd:].view(n, VH, DV)
    out = []
    for t in range(n):
        S.mul_(decay[t][:, None, None])
        delta = (v[t] - torch.einsum("hkv,hk->hv", S, k[t])) * beta[t][:, None]
        S.add_(k[t][:, :, None] * delta[:, None, :])
        out.append(torch.einsum("hkv,hk->hv", S, q[t]))
    o = r16(E.rms_norm_ref(torch.stack(out), P["norm"], cfg.eps) * F.silu(z), cv.dn_edge16)
    return emu_lin(o.reshape(n, VH * DV), P["out"], cv.dn_int8, cv.dn_edge16)


def emu_layer(eng: E.FloatOracle, li: int, x: torch.Tensor, start: int, cv: Convention) -> torch.Tensor:
    """FloatOracle.layer with the convention's roundings (same operation order; equal bytes when cv is FLOAT)."""
    cfg = eng.cfg
    n, H, KVH, D = x.shape[0], cfg.heads, cfg.kv_heads, cfg.head_dim
    s16, i8 = cv.stream16, cv.int8
    rs = s16 if RESID_OVERRIDE is None else RESID_OVERRIDE
    eng._enter(li)
    x = r16(x, rs)  # the embedding rows enter as fp16; a no-op on a stream that is already fp16
    if cfg.deltanet_layers and cfg.deltanet_layers[li]:
        h = emu_norm(x, eng._t(li, "input_layernorm.weight", gain=True), cfg.eps, cv.dn_h16)
        S, conv = cast(torch.Tensor, eng.dn_S[li]), cast(torch.Tensor, eng.dn_conv[li])
        if start == 0:
            S.zero_()
            conv.zero_()
        P = {k: eng._t(li, "linear_attn." + s) for k, s in (
            ("qkv", "in_proj_qkv.weight"), ("z", "in_proj_z.weight"), ("b", "in_proj_b.weight"),
            ("a", "in_proj_a.weight"), ("dt_bias", "dt_bias"), ("A_log", "A_log"), ("out", "out_proj.weight"))}
        P["conv"] = eng._t(li, "linear_attn.conv1d.weight")[:, 0, :]
        P["norm"] = eng._t(li, "linear_attn.norm.weight")
        x = r16(x + emu_deltanet(P, h, S, conv, cfg, cv), rs)
    else:
        h = emu_norm(x, eng._t(li, "input_layernorm.weight", gain=True), cfg.eps, s16)
        qp = emu_lin(h, eng._t(li, "self_attn.q_proj.weight"), i8, s16)
        gate = None
        if cfg.attn_gate:
            qp = qp.view(n, H, 2 * D)
            qp, gate = qp[..., :D], qp[..., D:].reshape(n, H * D)
        q = emu_norm(qp.view(n, H, D), eng._t(li, "self_attn.q_norm.weight", gain=True), cfg.eps, s16)
        k = emu_norm(emu_lin(h, eng._t(li, "self_attn.k_proj.weight"), i8, s16).view(n, KVH, D),
                     eng._t(li, "self_attn.k_norm.weight", gain=True), cfg.eps, s16)
        cos, sin = eng.rope_cos[start:start + n], eng.rope_sin[start:start + n]
        q, k = emu_rope(q, cos, sin, s16), emu_rope(k, cos, sin, s16)
        v = emu_lin(h, eng._t(li, "self_attn.v_proj.weight"), i8, s16).view(n, KVH, D)
        kc, vc = cast(torch.Tensor, eng.k_cache[li]), cast(torch.Tensor, eng.v_cache[li])
        kc[:, start:start + n] = k.transpose(0, 1)
        vc[:, start:start + n] = v.transpose(0, 1)
        T = start + n
        mask = torch.ones(n, T, dtype=torch.bool, device=x.device).tril(diagonal=start)
        att = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), kc[:, :T].unsqueeze(0),
                                             vc[:, :T].unsqueeze(0), attn_mask=mask, scale=eng.scale, enable_gqa=True)
        att = r16(att[0].transpose(0, 1).reshape(n, H * D), s16)
        if gate is not None:
            att = r16(att * torch.sigmoid(gate), s16)
        x = r16(x + emu_lin(att, eng._t(li, "self_attn.o_proj.weight"), i8, s16), rs)
    h = emu_norm(x, eng._t(li, "post_attention_layernorm.weight", gain=True), cfg.eps, s16)
    idx, w = E.moe_route_ref(h, eng._t(li, "mlp.gate.weight"), cfg.experts_per_tok, cfg.norm_topk_prob, cfg.routed_scale)
    if eng._capture_layer is not None:
        eng._capture_layer.append((li, x, idx, w))

    def mlp(p: str, hh: torch.Tensor, edge16: bool) -> torch.Tensor:
        a = quant_act(hh) if i8 else hh
        g = r16(a @ eng._t(li, p + "gate_proj.weight").T, edge16)
        m = r16(r16(F.silu(g), edge16) * r16(a @ eng._t(li, p + "up_proj.weight").T, edge16), edge16)
        return r16((quant_act(m) if i8 else m) @ eng._t(li, p + "down_proj.weight").T, edge16)
    y = torch.zeros_like(h)
    for e in idx.unique().tolist():
        rows, col = (idx == e).nonzero(as_tuple=True)
        y.index_add_(0, rows, w[rows, col][:, None] * mlp(f"mlp.experts.{e}.", h[rows], False))
    y = r16(y, s16)
    gs = torch.sigmoid(h @ eng._t(li, "mlp.shared_expert_gate.weight").T)
    y = r16(y + r16(gs * mlp("mlp.shared_expert.", h, s16), s16), s16)
    return r16(x + y, rs)


def emu_head(eng: E.FloatOracle, x: torch.Tensor, cv: Convention) -> torch.Tensor:
    """The final norm and the head on x [n, hidden]: logits [n, vocab]."""
    eng._enter(-1)
    h = emu_norm(x, eng._t(-1, "model.norm.weight", gain=True), eng.cfg.eps, cv.stream16)
    return emu_lin(h, eng._t(-1, "lm_head.weight"), cv.int8, cv.stream16)


def install(eng: E.FloatOracle, cv: Optional[Convention]) -> None:
    """Makes eng run its layers under cv (None: the oracle's own layer again)."""
    if cv is None:
        if "layer" in vars(eng):
            delattr(eng, "layer")
        return
    vars(eng)["layer"] = lambda li, x, start: emu_layer(eng, li, x, start, cv)  # shadows the method on this instance


# ---------------------------------------------------------------------- the tiny-model study
SEEDS = tuple(range(3504, 3520))   # the P2 study's 16 weight seeds (tools/make_q35_fixtures.py); the first is the fixture's
LONG_LEN, LONG_CHUNK, LONG_SEEDS, LONG_ID_SEED = 2000, 16, SEEDS[:4], 2000
SLOW_SHIFT = 7.0                   # the stress variant: dt_bias - 7, decay about 0.996 to 0.9998 per token on this model
WINDOWS = ((0, 250), (250, 500), (500, 1000), (1000, 1500), (1500, 2000))
GROWTH_RULE = 1.5                  # "integrates" = the last window's error over the second window's, above this [estimate]


def _fixture_tools() -> Any:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if os.environ["CUDA_VISIBLE_DEVICES"] != "":
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES=''")
    return importlib.import_module("make_q35_fixtures"), importlib.import_module("q35_tiny"), importlib.import_module("convert_q35")


class SlowDecay:
    """A checkpoint view whose DeltaNet dt_bias is lowered by `shift`: the state forgets slowly (the stress variant)."""

    def __init__(self, inner: Any, shift: float):
        self.inner, self.shift, self.where = inner, shift, getattr(inner, "where", {})

    def get(self, name: str, rows: Optional[List[int]] = None) -> torch.Tensor:
        t = self.inner.get(name, rows)
        return t - self.shift if name.endswith("linear_attn.dt_bias") else t


class TinyModel:
    """One seeded tiny checkpoint, its .cbin through the real converter, and oracles over the file."""

    def __init__(self, seed: int, max_len: int, slow: bool = False):
        mf, qt, cq = _fixture_tools()
        self._tmp = tempfile.TemporaryDirectory(prefix="q35prec")
        d = Path(self._tmp.name)
        self.g, self.max_len, self.slow = dataclasses.replace(mf.FIXTURE, seed=seed), max_len, slow
        self.src = d / "ckpt"
        self.g.write_checkpoint(self.src)
        cq.convert(str(self.src), str(d / "tiny.cbin"), max_len=max_len, threads=1)
        self.cbin, self._qt = qt.Cbin(d / "tiny.cbin"), qt

    def oracle(self, cv: Optional[Convention] = None) -> E.FloatOracle:
        eng = self._qt.file_oracle(str(self.src), self.cbin, dtype=torch.float32, max_len=self.max_len)
        if eng.device != "cpu":
            raise RuntimeError("the study runs on the CPU")
        if self.slow:
            vars(eng)["ckpt"] = SlowDecay(eng.ckpt, SLOW_SHIFT)
        install(eng, cv)
        return eng

    def close(self) -> None:
        self._tmp.cleanup()


def run(eng: E.FloatOracle, passes: Sequence[Sequence[int]], cv: Optional[Convention], all_rows: bool = False,
        per_pass_state: bool = False) -> Dict[str, Any]:
    """A fresh sequence fed in `passes`. The P2 dumps (mix, moe, route_ids, route_w, dn_S, dn_conv) plus the logits
    under cv (None: the oracle's own head): the last row of every pass, or every row. per_pass_state: S after each
    pass, [passes, DeltaNet layers, ...]."""
    mf = _fixture_tools()[0]
    mf.start(eng)
    logits, states = [], []
    for p in passes:
        own = eng._forward(list(p), last_only=not all_rows)
        if cv is None:
            logits.append(own)
        else:
            last = cast(List[torch.Tensor], eng._capture_hidden)[-1]
            logits.append(emu_head(eng, last if all_rows else last[-1:], cv))
        if per_pass_state:
            states.append(mf.states(eng)["dn_S"])
    out: Dict[str, Any] = {**mf.collect(eng), **mf.states(eng), "logits": torch.cat(logits)}
    hid, L = cast(List[torch.Tensor], eng._capture_hidden), eng.n_layers
    out["x_in"] = torch.stack([torch.cat([hid[p * (L + 1) + li] for p in range(len(passes))]) for li in range(L)])
    if per_pass_state:
        out["S_pass"] = torch.stack(states)
    return out


def run_local(eng: E.FloatOracle, ref: Dict[str, Any], pass_lens: Sequence[int], cv: Convention) -> Dict[str, Any]:
    """Every layer under cv on the REFERENCE's input rows (ref["x_in"]), pass by pass: no error reaches a later
    layer through the stream, so what is left is the error each layer adds, and what its own recurrent state (S, the
    conv window, the KV rows) carries from earlier positions."""
    mf = _fixture_tools()[0]
    eng.reset()
    L, start = eng.n_layers, 0
    mix: List[List[torch.Tensor]] = [[] for _ in range(L)]
    moe: List[List[torch.Tensor]] = [[] for _ in range(L)]
    ids: List[List[torch.Tensor]] = [[] for _ in range(L)]
    states = []
    for n in pass_lens:
        for li in range(L):
            eng._capture_layer = []
            moe[li].append(emu_layer(eng, li, ref["x_in"][li, start:start + n], start, cv))
            mix[li].append(eng._capture_layer[0][1])
            ids[li].append(eng._capture_layer[0][2])
        start += n
        states.append(mf.states(eng)["dn_S"])
    eng._capture_layer = None
    return {"mix": torch.stack([torch.cat(v) for v in mix]), "moe": torch.stack([torch.cat(v) for v in moe]),
            "route_ids": torch.stack([torch.cat(v) for v in ids]), **mf.states(eng), "S_pass": torch.stack(states)}


def fro(a: torch.Tensor, b: torch.Tensor, base: Optional[torch.Tensor] = None) -> float:
    """|a - b|_F over |b - base|_F (base None: over |b|_F)."""
    den = b.double() if base is None else b.double() - base.double()
    return float((a.double() - b.double()).norm() / den.norm())


def compare_local(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """A run_local result against the reference: per layer the mixer branch's error over the branch, the layer
    output's error over the stream, and the routed sets."""
    same = (a["route_ids"].sort(-1).values == b["route_ids"].sort(-1).values).all(-1).double()
    return {"layers": [{"mixer_branch": fro(a["mix"][li], b["mix"][li], b["x_in"][li]), "stream": fro(a["moe"][li], b["moe"][li]),
                        "route_set_equal": float(same[li].mean())} for li in range(b["mix"].shape[0])],
            "dn_S": fro(a["dn_S"], b["dn_S"]), "dn_conv": fro(a["dn_conv"], b["dn_conv"])}


def rel(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    """a against the reference b: the P2 figure (largest difference over the largest reference element) and the
    Frobenius ratio."""
    d = a.double() - b.double()
    return {"rel_max": float(d.abs().max() / b.abs().max()), "rel_fro": float(d.norm() / b.double().norm())}


def kl_nats(ref: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    lr, lq = torch.log_softmax(ref.double(), -1), torch.log_softmax(q.double(), -1)
    return (lr.exp() * (lr - lq)).sum(-1)


def compare(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """One emulated run against the reference run on the same rows."""
    L = b["mix"].shape[0]
    same_set = (a["route_ids"].sort(-1).values == b["route_ids"].sort(-1).values).all(-1)  # [layers, rows]
    return {"layers": [{"mix": rel(a["mix"][li], b["mix"][li]), "moe": rel(a["moe"][li], b["moe"][li]),
                        "route_set_equal": float(same_set[li].double().mean()),
                        "route_top1_equal": float((a["route_ids"][li, :, 0] == b["route_ids"][li, :, 0]).double().mean())}
                       for li in range(L)],
            "dn_S": rel(a["dn_S"], b["dn_S"]), "dn_conv": rel(a["dn_conv"], b["dn_conv"]),
            "logits": rel(a["logits"], b["logits"]), "kl_nats": float(kl_nats(b["logits"], a["logits"]).mean()),
            "greedy_equal": int((a["logits"].argmax(-1) == b["logits"].argmax(-1)).sum()), "greedy_rows": int(b["logits"].shape[0]),
            "route_set_equal_rows": int(same_set.sum()), "route_rows": int(same_set.numel())}


def _spread(v: Sequence[float]) -> Dict[str, float]:
    s = sorted(v)
    return {"median": s[len(s) // 2], "max": s[-1], "min": s[0]}


def summarise(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    L = len(runs[0]["layers"])
    return {"runs": len(runs),
            "per_layer": [{"layer": li,
                           **{f"{k}_{m}": _spread([r["layers"][li][k][m] for r in runs]) for k in ("mix", "moe")
                              for m in ("rel_fro", "rel_max")},
                           "route_set_equal": float(np.mean([r["layers"][li]["route_set_equal"] for r in runs])),
                           "route_top1_equal": float(np.mean([r["layers"][li]["route_top1_equal"] for r in runs]))}
                          for li in range(L)],
            **{f"{k}_{m}": _spread([r[k][m] for r in runs]) for k in ("dn_S", "dn_conv", "logits") for m in ("rel_fro", "rel_max")},
            "kl_nats": _spread([r["kl_nats"] for r in runs]),
            "greedy_equal": sum(r["greedy_equal"] for r in runs), "greedy_rows": sum(r["greedy_rows"] for r in runs),
            "route_set_equal_rows": sum(r["route_set_equal_rows"] for r in runs), "route_rows": sum(r["route_rows"] for r in runs)}


def environment() -> Dict[str, Any]:
    return {"torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(), "cuda_initialized": torch.cuda.is_initialized()}


def peak_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def study_tiny(seeds: Sequence[int] = SEEDS) -> Dict[str, Any]:
    """Measurement 1: every convention against the float oracle, 16 weight seeds x the four P2 prompts, each run the
    prompt in one pass then 7 single-token passes fed the oracle's greedy ids (the P2 rows). Also the 40-token prompt
    one token per pass, with the state error after every token."""
    mf = _fixture_tools()[0]
    t0 = time.perf_counter()
    prompts = mf.prompts()
    types = ["deltanet" if t == "linear_attention" else "attention" for t in mf.FIXTURE.types]
    runs: Dict[str, List[Dict[str, Any]]] = {n: [] for n in CONVENTIONS}
    local: Dict[str, List[Dict[str, Any]]] = {n: [] for n in CONVENTIONS}
    by_pos: Dict[str, List[List[float]]] = {n: [] for n in CONVENTIONS}
    for seed in seeds:
        m = TinyModel(seed, mf.MAX_LEN)
        try:
            ref_eng = m.oracle()
            refs, steps = [], []
            for p in prompts:
                forced: List[int] = []
                for _ in range(mf.NEW_TOKENS - 1):  # the oracle's greedy ids, as tools/make_q35_fixtures.trace feeds them
                    forced = run(ref_eng, [p] + [[t] for t in forced], None)["logits"].argmax(-1).tolist()
                passes = [p] + [[t] for t in forced]
                steps.append(passes)
                refs.append(run(ref_eng, passes, None))
            single = [[t] for t in prompts[-1]]
            ref_single = run(ref_eng, single, None, per_pass_state=True)
            for name, cv in CONVENTIONS.items():
                eng = m.oracle(cv)
                for passes, ref in zip(steps, refs, strict=True):
                    runs[name].append(compare(run(eng, passes, cv), ref))
                    local[name].append(compare_local(run_local(eng, ref, [len(p) for p in passes], cv), ref))
                s = run_local(eng, ref_single, [1] * len(single), cv)["S_pass"].double()
                r = ref_single["S_pass"].double()
                by_pos[name].append(((s - r).flatten(1).norm(dim=1) / r.flatten(1).norm(dim=1)).tolist())
        finally:
            m.close()
    pos = np.arange(1, len(prompts[-1]) + 1)
    out: Dict[str, Any] = {
        "what": "tiny qwen3_5_moe model: each convention against the fp32 FloatOracle over the same .cbin and rows",
        "label": "measured", "seeds": list(seeds), "prompt_lens": list(mf.PROMPT_LENS), "new_tokens": mf.NEW_TOKENS,
        "reference_floor": "fp32 against fp64 on the same rows: 1.6e-6 to 1.8e-5 relative [measured, tests/fixtures/q35_model/tolerance.json]",
        "metrics": "rel_max = largest |difference| / largest |reference element| (the P2 figure); rel_fro = Frobenius "
                   "ratio; route_set_equal = share of (row, layer) whose routed expert set equals the oracle's; "
                   "greedy_equal = rows whose argmax equals the oracle's; kl_nats = mean KL(oracle || convention)",
        "conventions": {n: dataclasses.asdict(c) for n, c in CONVENTIONS.items()},
        "layer_types": types,
        "local": {
            "what": "each layer under the convention on the oracle's own input rows (no error arrives through the "
                    "stream): Frobenius error of the mixer branch over the branch, of the layer output over the stream, "
                    "the share of rows with the oracle's expert set, and the state; median and max over the runs",
            **{n: {"per_layer": [{"layer": li, "type": types[li],
                                  **{k: _spread([r["layers"][li][k] for r in v]) for k in ("mixer_branch", "stream")},
                                  "route_set_equal": float(np.mean([r["layers"][li]["route_set_equal"] for r in v]))}
                                 for li in range(len(types))],
                   **{k: _spread([r[k] for r in v]) for k in ("dn_S", "dn_conv")}} for n, v in local.items()}},
        "through_network": {
            "what": "the whole model under the convention, teacher-forced on the oracle's ids: errors travel through "
                    "the stream and through routing changes (a random router: margins of 3e-4 at the first "
                    "percentile, so this figure is dominated by routed-set changes)",
            **{n: summarise(r) for n, r in runs.items()}},
        "state_error_by_position_40": {
            "what": "the 40-token prompt, one token per pass, each layer on the oracle's input rows (local): Frobenius "
                    "error of S (all DeltaNet layers) over |S|, median over the seeds, after each token",
            "position": pos.tolist(),
            **{n: np.median(np.array(v), 0).tolist() for n, v in by_pos.items()},
            "late_over_early": {n: float(np.median(np.array(v), 0)[32:].mean() / np.median(np.array(v), 0)[8:16].mean())
                                for n, v in by_pos.items()}},
        "environment": environment(), "seconds": round(time.perf_counter() - t0, 1), "peak_rss_gib": round(peak_gib(), 3)}
    return out


def study_growth(seeds: Sequence[int] = LONG_SEEDS, length: int = LONG_LEN) -> Dict[str, Any]:
    """Measurement 1b: a synthetic sequence of `length` seeded ids in 16-row passes (the prefill cap), the model as
    converted and with slow decay. Per pass: the state error, the last layer's stream error, routing and greedy
    agreement over the pass's rows. Does the state error integrate with position?"""
    mf = _fixture_tools()[0]
    t0 = time.perf_counter()
    ids = torch.randint(0, mf.FIXTURE.vocab, (length,), generator=torch.Generator().manual_seed(LONG_ID_SEED)).tolist()
    passes = [ids[i:i + LONG_CHUNK] for i in range(0, length, LONG_CHUNK)]
    ends = np.array([min(i + LONG_CHUNK, length) for i in range(0, length, LONG_CHUNK)])
    res: Dict[str, Any] = {}
    global DECAY_PROBE
    for variant, slow in (("as_converted", False), ("slow_decay", True)):
        keys = ("S_local", "branch_local", "route_local", "S", "stream", "route", "greedy", "kl")
        series: Dict[str, Dict[str, List[np.ndarray]]] = {n: {k: [] for k in keys} for n in CONVENTIONS}
        dn = [li for li, t in enumerate(mf.FIXTURE.types) if t == "linear_attention"]
        decays: List[List[float]] = []
        for seed in seeds:
            m = TinyModel(seed, length, slow)
            try:
                DECAY_PROBE = []
                # the reference through the emulation with every switch off (the oracle's bytes): the probe sees its decay
                ref = run(m.oracle(FLOAT), passes, None, all_rows=True, per_pass_state=True)
                decays += DECAY_PROBE
                DECAY_PROBE = None
                rS = ref["S_pass"].double().flatten(1)
                for name, cv in CONVENTIONS.items():
                    eng = m.oracle(cv)
                    s = series[name]
                    lo = run_local(eng, ref, [len(p) for p in passes], cv)
                    s["S_local"].append(((lo["S_pass"].double().flatten(1) - rS).norm(dim=1) / rS.norm(dim=1)).numpy())
                    num = (lo["mix"][dn].double() - ref["mix"][dn].double()).view(len(dn), len(passes), -1)
                    den = (ref["mix"][dn].double() - ref["x_in"][dn].double()).view(len(dn), len(passes), -1)
                    s["branch_local"].append((num.transpose(0, 1).flatten(1).norm(dim=1) / den.transpose(0, 1).flatten(1).norm(dim=1)).numpy())
                    same = (lo["route_ids"].sort(-1).values == ref["route_ids"].sort(-1).values).all(-1).double()
                    s["route_local"].append(same.view(same.shape[0], len(passes), LONG_CHUNK).mean((0, 2)).numpy())
                    a = run(eng, passes, cv, all_rows=True, per_pass_state=True)
                    s["S"].append(((a["S_pass"].double().flatten(1) - rS).norm(dim=1) / rS.norm(dim=1)).numpy())
                    d = (a["moe"][-1].double() - ref["moe"][-1].double()).view(len(passes), LONG_CHUNK, -1)
                    s["stream"].append((d.flatten(1).norm(dim=1) / ref["moe"][-1].double().view(len(passes), -1).norm(dim=1)).numpy())
                    same = (a["route_ids"].sort(-1).values == ref["route_ids"].sort(-1).values).all(-1).double()
                    s["route"].append(same.view(same.shape[0], len(passes), LONG_CHUNK).mean((0, 2)).numpy())
                    s["greedy"].append((a["logits"].argmax(-1) == ref["logits"].argmax(-1)).double().view(len(passes), -1).mean(1).numpy())
                    s["kl"].append(kl_nats(ref["logits"], a["logits"]).view(len(passes), -1).mean(1).numpy())
            finally:
                m.close()
        dk = np.array(decays)
        ent: Dict[str, Any] = {"decay_per_token": {"min": float(dk[:, 0].min()), "median_of_medians": float(np.median(dk[:, 1])),
                                                    "max": float(dk[:, 2].max()), "label": "measured, the reference run's decay factors"},
                               "conventions": {}}
        for name, s in series.items():
            mean = {k: np.mean(np.array(v), 0) for k, v in s.items()}  # over the seeds, per pass
            win = [{"positions": [lo, hi], **{k: float(v[(ends > lo) & (ends <= hi)].mean()) for k, v in mean.items()}}
                   for lo, hi in WINDOWS if hi <= length]
            growth = win[-1]["S_local"] / win[1]["S_local"] if len(win) > 1 else float("nan")
            ent["conventions"][name] = {"windows": win, "state_growth_last_over_second": growth,
                                        "integrates": bool(growth > GROWTH_RULE),
                                        "series_every_8th_pass": {"position": ends[7::8].tolist(),
                                                                  **{k: v[7::8].tolist() for k, v in mean.items()}}}
        res[variant] = ent
    return {"what": f"tiny model, a synthetic {length}-token sequence in {LONG_CHUNK}-row passes, each convention against "
                    "the fp32 FloatOracle on the same rows; mean over the seeds",
            "label": "measured", "seeds": list(seeds), "length": length, "ids_seed": LONG_ID_SEED,
            "columns": "S_local / branch_local / route_local = each layer on the oracle's input rows (the state's own "
                       "error, the DeltaNet mixer branches' error over the branches, the routed sets): the integration "
                       "question without routing changes upstream. Through the network: S = Frobenius error of the state over |S| after the pass; stream = the same for the last layer's "
                       "output rows of the pass; route = share of (row, layer) with the oracle's expert set; greedy = "
                       "share of rows with the oracle's argmax; kl = mean KL(oracle || convention), nats",
            "slow_decay": f"dt_bias lowered by {SLOW_SHIFT} in both the reference and the emulation (a stress variant, not the fixture)",
            "growth_rule": f"integrates = the local state error of the last window over the second window exceeds {GROWTH_RULE} [estimate]",
            "variants": res, "environment": environment(), "seconds": round(time.perf_counter() - t0, 1),
            "peak_rss_gib": round(peak_gib(), 3)}


# ---------------------------------------------------------------------- cost per convention [calc]
KAT = {"hidden": 2048, "dn_layers": 30, "qkv_rows": 8192, "z_rows": 4096, "out_cols": 4096, "bits": 4, "group": 128,
       "source": "the plan's inventory (section 1: 8192 and 4096 from the config), 30 DeltaNet layers of 40, W4 g128 with offsets"}
LAUNCH_US = 6.0  # tools/carthage_cost/moe.py:59-63 [estimate, the plan's section 4.1]


def cost() -> Dict[str, Any]:
    """Per decode token, the three DeltaNet GEMVs of the 30 DeltaNet layers on KAT [calc]. Weight bytes are equal in
    every convention; what differs is the activation bytes, the launches and the kernels to write."""
    H, Lr = KAT["hidden"], KAT["dn_layers"]
    n_qkv, n_z, k_out = KAT["qkv_rows"], KAT["z_rows"], KAT["out_cols"]
    weights = ((n_qkv + n_z) * H + H * k_out) * KAT["bits"] // 8             # packed W4 nibbles
    scales = 2 * 2 * ((n_qkv + n_z) * (H // KAT["group"]) + H * (k_out // KAT["group"]))  # fp16 scales and offsets
    macs = (n_qkv + n_z) * H + H * k_out

    def act(in_bytes: int, out_bytes: int, quant: bool) -> int:
        """Activation bytes read and written by the three GEMVs: the two inputs (h, the gated norm) and three outputs."""
        chunks = (H + k_out) // QCHUNK
        return (H + k_out) * in_bytes + (chunks * 8 if quant else 0) + (n_qkv + n_z + H) * out_bytes
    rows = {
        "a": {"activation_bytes": act(1, 2, True), "quantiser_launches": 2, "new_kernels": 0,
              "kernels": "none: quantise + qgemv2 as they are (kernels/carthage_qlinear.cu:1460-1522)",
              "arithmetic": "integer DP4A per 64-chunk, one fmaf per chunk"},
        "b": {"activation_bytes": act(2, 2, False), "quantiser_launches": 0, "new_kernels": 1,
              "kernels": "one new GEMV family: fp16 activations x W4 weights (3 shapes; tuning entries, dispatch rows, "
                         "its byte-identity tests); no DP4A",
              "arithmetic": "one int-to-float and one fmaf per weight"},
        "c": {"activation_bytes": act(4, 4, False), "quantiser_launches": 0, "new_kernels": 3,
              "kernels": "a new GEMV family (fp32 activations x W4, fp32 out), an fp32-output hidden norm, an "
                         "fp32 + fp16 residual add; no DP4A",
              "arithmetic": "one int-to-float and one fmaf per weight"},
        "d": {"activation_bytes": act(1, 4, True), "quantiser_launches": 2, "new_kernels": 0,
              "kernels": "two template arguments on existing kernels: the GEMV's final store (fp32 instead of "
                         "__float2half, :446) and the quantiser's input (quantize_chunk_vals already takes floats, :152)",
              "arithmetic": "as a"}}
    for r in rows.values():
        r["weight_bytes"] = weights + scales
        r["bytes_per_token"] = Lr * (weights + scales + r["activation_bytes"])
        r["launches_per_token"] = Lr * (3 + r["quantiser_launches"])
        r["launch_ms"] = round(r["launches_per_token"] * LAUNCH_US / 1000, 3)
    base = rows["a"]["bytes_per_token"]
    for r in rows.values():
        r["bytes_vs_a"] = r["bytes_per_token"] / base - 1.0
    return {"label": "calc (launch_us is an estimate)", "model": KAT, "multiply_accumulates_per_token": Lr * macs,
            "state": "S and the conv window are fp32 in every convention: 2 x 65,863,680 B read + written per token [calc, the plan's 4.1]",
            "note": "the weight bytes dominate (over 99.5%) and are equal, so no convention moves the bandwidth term; "
                    "b and c replace DP4A by per-weight float work, whose rate on this GPU is not measured [open]",
            "conventions": rows}


# ---------------------------------------------------------------------- the real model, a cut-down row
REAL_TASKS = ("roman", "unique")   # two held-out tasks of the S2 / S3 split, whole
REAL_RSS_CAP_GIB = 16.0
REAL_PREDICTION = {
    "label": "estimate, written before the run",
    "delta_nll_output_each_convention": "under 0.005 nats against the fp32 oracle",
    "a_minus_b": "under 0.003 nats in magnitude: not resolved by two tasks",
    "basis": "the W4 weights' error (branch errors of 5 to 10%, S1) costs 0.022 nats on the held-out tasks (S3 set A); "
             "the activation conventions' branch errors on the tiny model are 0.5 to 2%, and delta-NLL goes with the "
             "square of a small error",
    "seconds": "1,300 [calc]: 40 layers x 3,249 tokens x (1.05 ms reference + 4 x 1.4 ms rows) + 140 cold + 200 "
               "loading + 90 scoring (per-token costs from q35_s3_results.json, the emulation at 1.33 x [estimate])",
    "peak_rss_gib": "about 10 [estimate, S2's pass was 9.98 with one set of dequantised weights; none here]"}


SLICE_ROWS = ("fp16_only", "int8_only", "a")
SLICE_PREDICTION = {
    "label": "estimate, written before the run (after the two-task row showed KL 0.35 nats on the prefix in every convention)",
    "int8_only": "carries at least 80% of a's KL", "fp16_only": "KL under 0.01 nats",
    "head_only": "the convention's head on the oracle's final hidden state: KL under 0.01 nats",
    "seconds": "280 [calc from the two-task row's per-token and per-layer costs]"}


def study_real(seqs_path: str, model_dir: str, scratch: Path, last: Optional[int] = None,
               tasks: Sequence[str] = REAL_TASKS, slice_tokens: Optional[int] = None) -> Dict[str, Any]:
    """Measurement 2: delta-NLL of each convention on the real model, fp32 weights (the activation convention alone),
    against the fp32 oracle on the same tokens. The S2 harness (sens/q35_s2.py) runs the streams layer by layer and
    resumes from its scratch state; this adds the convention switch (a row's `conv`) and a head that takes it.
    last: stop after that layer (the timing preflight; a later call resumes)."""
    global DECAY_PROBE
    sys.path.insert(0, str(HERE.parent / "sens"))
    S2 = importlib.import_module("q35_s2")
    t0 = time.perf_counter()
    seqs = json.loads(Path(seqs_path).read_text())["sequences"]
    pre = seqs[tasks[0]]["prefix_tokens"]
    sample = {"prefix": seqs[tasks[0]]["ids"][:pre],
              "tasks": {n: {"ids": seqs[n]["ids"][pre:], "part": seqs[n]["part"][pre:]} for n in tasks}}
    if slice_tokens:  # the diagnostic: the first tokens of the shared prefix only (the harness wants one task segment)
        ids, pre = seqs[tasks[0]]["ids"][:slice_tokens], slice_tokens - 64
        sample = {"prefix": ids[:pre], "tasks": {tasks[0]: {"ids": ids[pre:], "part": [1] * 64}}}

    class ConvStudy(S2.Study):  # type: ignore[name-defined, misc]
        def touches(self, row: Dict[str, Any], li: int) -> bool:
            return "conv" in row or super().touches(row, li)

        def run_layer(self, li: int, xs: List[torch.Tensor]) -> List[torch.Tensor]:
            row, eng = self.row, self.eng
            if row is None or "conv" not in row:
                return super().run_layer(li, xs)
            cv, self.row = CONVENTIONS[row["conv"]], None   # fp32 weights: the oracle's own tensors
            try:
                out = [emu_layer(eng, li, xs[0], 0, cv)]
                snap = (eng.dn_S[li].clone(), eng.dn_conv[li].clone()) if self.dn[li] else None
                for x in xs[1:]:
                    if snap is not None:
                        eng.dn_S[li].copy_(snap[0])
                        eng.dn_conv[li].copy_(snap[1])
                    out.append(emu_layer(eng, li, x, self.P, cv))
            finally:
                self.row = row
            assert all(bool(torch.isfinite(o).all()) for o in out), f"layer {li}: a non-finite hidden state"
            return out

    st = ConvStudy(seqs_path, model_dir, scratch, sample)
    rows = {n: {"conv": n} for n in (SLICE_ROWS if slice_tokens else DECIDED)}
    DECAY_PROBE = []
    out = st.run_pass("conv", rows, ref_final=True, last=last)
    decays, DECAY_PROBE = np.array(DECAY_PROBE), None
    log = [json.loads(ln) for ln in (scratch / "pass_conv.jsonl").read_text().splitlines()] if (scratch / "pass_conv.jsonl").exists() else []
    res: Dict[str, Any] = {
        "what": "KAT-Coder-V2.5-Dev, fp32 weights: each activation convention against the fp32 FloatOracle on the same "
                "tokens (teacher-forced), delta-NLL of the next token",
        "label": "measured", "tasks": list(tasks), "prefix_tokens": pre, "tokens_run_per_row": pre + sum(st.keep.values()),
        "prediction": REAL_PREDICTION, "threads": torch.get_num_threads(),
        "pass_seconds_this_invocation": round(time.perf_counter() - t0, 1),
        "layer_seconds_logged": round(sum(r["seconds"] for r in log), 1), "layers_logged": len(log),
        "load1_max": max((r["load1"] for r in log), default=None),
        "decay_per_token": None if not len(decays) else {
            "label": "measured, the decay factors of the emulated rows' DeltaNet calls in this invocation",
            "min": float(decays[:, 0].min()), "median_of_medians": float(np.median(decays[:, 1])),
            "max": float(decays[:, 2].max()), "calls_with_median_over_0.99": float((decays[:, 1] > 0.99).mean())}}
    if last is not None and last < st.cfg.layers - 1:
        res.update(preflight_last_layer=last, peak_rss_gib=round(peak_gib(), 3))
        return res
    t1 = time.perf_counter()
    idx, gold, cat, task = st.selection()
    eng = st.eng
    eng._kept.clear()
    st.f32.clear()
    hid = {n: torch.cat(x)[idx] for n, x in out.items()}
    names = list(rows)
    heads = {n: CONVENTIONS[n] for n in names}
    if slice_tokens:
        hid["head_only"], heads["head_only"] = hid["__ref__"], CONVENTIONS["a"]
        names.append("head_only")
    n_tok = len(idx)
    nll_ref = np.zeros(n_tok)
    nll = {n: np.zeros(n_tok) for n in names}
    kl = {n: np.zeros(n_tok) for n in names}
    chg = {n: np.zeros(n_tok, dtype=bool) for n in names}
    for c0 in range(0, n_tok, S2.SCORE_CHUNK):
        sl = slice(c0, min(c0 + S2.SCORE_CHUNK, n_tok))
        ref_l = emu_head(eng, hid["__ref__"][sl], FLOAT)
        for n in names:
            nr, nq, k, ch = S2.score_logits(ref_l, emu_head(eng, hid[n][sl], heads[n]), gold[sl])
            nll_ref[sl], nll[n][sl], kl[n][sl], chg[n][sl] = nr.numpy(), nq.numpy(), k.numpy(), ch.numpy()
        if peak_gib() > REAL_RSS_CAP_GIB:
            raise SystemExit(f"peak RSS {peak_gib():.2f} GiB is over the cap {REAL_RSS_CAP_GIB}")
    if slice_tokens:
        res.update(what=f"KAT-Coder-V2.5-Dev, fp32 weights, the first {slice_tokens} tokens of the shared prefix: which part of "
                        "the convention carries the distribution change (diagnostic rows against the fp32 FloatOracle)",
                   prediction=SLICE_PREDICTION, scored=int(n_tok),
                   rows={n: {"delta_nll": float((nll[n] - nll_ref).mean()), "kl": float(kl[n].mean()),
                             "top1_agreement": float(1.0 - chg[n].mean()), "final_hidden_rel_fro": fro(hid[n], hid["__ref__"])}
                         for n in names},
                   ref_nll=float(nll_ref.mean()), seconds=round(time.perf_counter() - t0, 1), peak_rss_gib=round(peak_gib(), 3))
        return res
    outm, tn = cat == 2, list(tasks)

    def stats(d: np.ndarray, k: np.ndarray) -> Dict[str, Any]:
        return {"output": S2.cluster_stats(d[outm], k[outm], task[outm], tn),
                "prompt": S2.cluster_stats(d[cat == 1], k[cat == 1], task[cat == 1], tn),
                "prefix_delta_nll": float(d[cat == 0].mean()), "prefix_kl": float(k[cat == 0].mean()),
                "all_positions_delta_nll": float(d.mean())}
    res["conventions"] = {}
    for n in names:
        d = nll[n] - nll_ref
        ent = stats(d, kl[n])
        ent["top1_agreement"] = float(1.0 - chg[n].mean())
        ent["final_hidden_rel_fro"] = fro(hid[n], hid["__ref__"])
        # does the cost grow along the sequence? each task's scored positions in halves (the stream restarts at the prefix)
        halves = {}
        for t, name in enumerate(tn):
            pos = np.flatnonzero(task == t)
            h = len(pos) // 2
            halves[name] = {"first_half": {"delta_nll": float(d[pos[:h]].mean()), "kl": float(kl[n][pos[:h]].mean())},
                            "second_half": {"delta_nll": float(d[pos[h:]].mean()), "kl": float(kl[n][pos[h:]].mean())}}
        ent["by_half"] = halves
        res["conventions"][n] = ent
    res["paired"] = {f"{x}_minus_{y}": stats(nll[x] - nll[y], kl[x] - kl[y])["output"]
                     for x, y in (("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"))}
    res["ref_nll_output"] = float(nll_ref[outm].mean())
    res["scored"] = {"positions": int(n_tok), "output": int(outm.sum()), "prompt": int((cat == 1).sum()), "prefix": int((cat == 0).sum())}
    res["gate"] = ("docs/GATES.md G1: the upper 95% bound of delta mean NLL at most +0.05 nats. Two tasks give a "
                   "t-interval with one degree of freedom (12.7 x the standard error): indicative, not a gate verdict")
    res.update(scoring_seconds=round(time.perf_counter() - t1, 1), seconds=round(time.perf_counter() - t0, 1),
               peak_rss_gib=round(peak_gib(), 3))
    return res


# ---------------------------------------------------------------------- the prefix drill-down (fp16 alone, real model)
PREFIX_TASK = "unique"             # the shortest held-out task: 1,238 prefix + 494 tokens
PREFIX_SEED = 35
# name -> (convention, RESID_OVERRIDE, relative noise on the embedding rows)
PREFIX_ROWS: Dict[str, Tuple[Convention, Optional[bool], float]] = {
    "fp16_only": (CONVENTIONS["fp16_only"], None, 0.0),
    "resid_only": (FLOAT, True, 0.0),                       # fp16 on the residual stream only (entry and adds)
    "inner_only": (CONVENTIONS["fp16_only"], False, 0.0),   # fp16 inside the branches only, the stream fp32
    "noise_3e-4": (FLOAT, None, 3e-4),                      # the fp32 oracle on embeddings x (1 + 3e-4 N(0,1))
    "noise_1e-6": (FLOAT, None, 1e-6),
}
PREFIX_PREDICTION = {
    "label": "estimate, written before the run",
    "H1": "no element of the fp32 stream above 65,504 and no non-finite value after any fp16 rounding (the earlier rows' "
          "finite assert held); the largest |stream| under 20,000",
    "H2": "spread, not concentrated: the 20 worst positions carry under 30% of the summed KL; rank correlation of KL "
          "with the reference's entropy above 0.4",
    "H3": "no single rounding point: resid_only and inner_only each give at least 30% of fp16_only's KL",
    "H4": "the model amplifies any perturbation: relative noise of 3e-4 on the embedding alone (fp32 everywhere after) "
          "gives a final hidden error within 3 times fp16_only's, and noise of 1e-6 a final error over 1e-3",
    "seconds": 960, "peak_rss_gib": 7.5,
    "basis": "1.34 ms per token, layer and row at 8 threads (the two-task row), 7 streams x 1,732 tokens x 40 layers "
             "= 650 s, + up to 230 s cold + 80 s of head products",
}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def study_prefix(seqs_path: str, model_dir: str, scratch: Path, task: str = PREFIX_TASK,
                 last: Optional[int] = None) -> Dict[str, Any]:
    """Where the fp16 stream's distribution change on the prompt prefix starts: per layer, the reference stream's range
    (H1), the error each fp16 layer adds on the oracle's input (local) and the error carried (through the network), the
    routed sets; per position, KL against the reference's entropy (H2, H4); the rounding points split in two (H3); and
    the control: the fp32 oracle on slightly noisy embeddings (the model's own amplification)."""
    sys.path.insert(0, str(HERE.parent / "sens"))
    S2 = importlib.import_module("q35_s2")
    t0 = time.perf_counter()
    seq = json.loads(Path(seqs_path).read_text())["sequences"][task]
    ids, part, pre = list(seq["ids"]), list(seq["part"]), int(seq["prefix_tokens"])
    st = S2.Study(seqs_path, model_dir, scratch, {"prefix": ids[:pre], "tasks": {task: {"ids": ids[pre:], "part": part[pre:]}}})
    eng, cfg, dn = st.eng, st.cfg, st.dn
    n = len(ids)
    parts = np.array(part)
    x0 = st.embed(ids, None)
    gen = torch.Generator().manual_seed(PREFIX_SEED)
    xs = {name: (x0 * (1.0 + eps * torch.randn(x0.shape, generator=gen)) if eps else x0.clone())
          for name, (_, _, eps) in PREFIX_ROWS.items()}
    ref = x0

    def two(li: int, x: torch.Tensor, cv: Convention, resid: Optional[bool]) -> Tuple[torch.Tensor, torch.Tensor, Any, Any]:
        """The prefix from position 0, then the rest: (stream out, routed ids, state after the prefix, state at the end)."""
        global RESID_OVERRIDE
        RESID_OVERRIDE, eng._capture_layer = resid, []
        try:
            a = emu_layer(eng, li, x[:pre], 0, cv)
            s_pre = eng.dn_S[li].clone() if dn[li] else None
            b = emu_layer(eng, li, x[pre:], pre, cv)
            idx = torch.cat([c[2] for c in eng._capture_layer]).sort(-1).values
        finally:
            RESID_OVERRIDE, eng._capture_layer = None, None
        return torch.cat([a, b]), idx, s_pre, (eng.dn_S[li].clone() if dn[li] else None)

    def per_pos(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
        return ((a - b).double().norm(dim=-1) / b.double().norm(dim=-1)).numpy()

    def err(out: torch.Tensor, idx: torch.Tensor, sp: Any, se: Any, r: Tuple[torch.Tensor, torch.Tensor, Any, Any]) -> Dict[str, Any]:
        e = per_pos(out, r[0])
        d: Dict[str, Any] = {
            "rel_fro": fro(out, r[0]), "pos_median": float(np.median(e)), "pos_p90": float(np.quantile(e, 0.9)),
            "pos_max": float(e.max()), "pos_max_at": int(e.argmax()),
            "pos_median_by_part": [float(np.median(e[parts == c])) for c in (0, 1, 2)],
            "routed_set_equal": float((idx == r[1]).all(-1).float().mean()), "nonfinite": int((~torch.isfinite(out)).sum())}
        if sp is not None:
            d.update(S_rel_after_prefix=fro(sp, r[2]), S_rel_end=fro(se, r[3]))
        return d

    layers: List[Dict[str, Any]] = []
    for li in range(cfg.layers if last is None else last + 1):  # last: the dry run (the numbers after it mean nothing)
        st.guard()
        t1 = time.perf_counter()
        st.f32.clear()
        st.qc.clear()
        S2.S.trim()
        r = two(li, ref, FLOAT, None)
        an = ref.abs().amax(-1) if li == 0 else None
        o = r[0]
        am, nrm = o.abs().amax(-1), o.double().norm(dim=-1)
        rec: Dict[str, Any] = {
            "layer": li, "type": "deltanet" if dn[li] else "attention",
            "ref": {"absmax": float(am.max()), "absmax_pos": int(am.argmax()), "over_fp16_max": int((o.abs() > 65504.0).sum()),
                    "positions_absmax_over_1000": int((am > 1000.0).sum()), "absmax_median_over_positions": float(am.median()),
                    "row_norm_median": float(nrm.median()), "row_norm_max": float(nrm.max()), "row_norm_max_pos": int(nrm.argmax())},
            "local_fp16_only": err(*two(li, ref, CONVENTIONS["fp16_only"], None), r), "rows": {}}
        if an is not None:
            rec["embedding_absmax"] = float(an.max())
        for name, (cv, resid, _) in PREFIX_ROWS.items():
            out = two(li, xs[name], cv, resid)
            xs[name] = out[0]
            rec["rows"][name] = err(*out, r)
        ref = o
        rec.update(seconds=round(time.perf_counter() - t1, 2), load1=os.getloadavg()[0], peak_rss_gib=round(peak_gib(), 3))
        layers.append(rec)
        print(f"prefix layer {li} {rec['type']}: {rec['seconds']} s, ref absmax {rec['ref']['absmax']:.4g}, local "
              f"{rec['local_fp16_only']['pos_median']:.2e}, fp16_only {rec['rows']['fp16_only']['pos_median']:.2e}, "
              f"peak {rec['peak_rss_gib']} GiB", flush=True)
        if peak_gib() > REAL_RSS_CAP_GIB:
            raise SystemExit(f"peak RSS {peak_gib():.2f} GiB is over the cap {REAL_RSS_CAP_GIB}")
    t2 = time.perf_counter()
    eng._kept.clear()
    st.f32.clear()
    m = n - 1
    gold, cat = torch.tensor(ids[1:]), parts[1:]
    if last is not None:
        keep = np.r_[0:200, pre - 100:pre + 100, m - 100:m]
        ref, xs, gold, cat, m = ref[keep], {k: x[keep] for k, x in xs.items()}, gold[keep], cat[keep], len(keep)
        ids = [ids[i] for i in keep] + [0]
    ent, top = np.zeros(m), np.zeros(m)
    nll_ref = np.zeros(m)
    nll = {k: np.zeros(m) for k in PREFIX_ROWS}
    kl = {k: np.zeros(m) for k in PREFIX_ROWS}
    chg = {k: np.zeros(m, dtype=bool) for k in PREFIX_ROWS}
    for c0 in range(0, m, S2.SCORE_CHUNK):
        sl = slice(c0, min(c0 + S2.SCORE_CHUNK, m))
        ref_l = emu_head(eng, ref[sl], FLOAT)
        lp = torch.log_softmax(ref_l, -1)
        ent[sl], top[sl] = (-(lp.exp() * lp).sum(-1, dtype=torch.float64)).numpy(), lp.amax(-1).exp().numpy()
        for k, (cv, _, _) in PREFIX_ROWS.items():
            nr, nq, kk, ch = S2.score_logits(ref_l, emu_head(eng, xs[k][sl], cv), gold[sl])
            nll_ref[sl], nll[k][sl], kl[k][sl], chg[k][sl] = nr.numpy(), nq.numpy(), kk.numpy(), ch.numpy()
    herr = {k: per_pos(xs[k], ref)[:m] for k in PREFIX_ROWS}
    cats = {"prefix": cat == 0, "prompt": cat == 1, "output": cat == 2}

    def summary(k: str) -> Dict[str, Any]:
        d: Dict[str, Any] = {"final_hidden_rel_fro": fro(xs[k], ref), "kl_rank_corr_ref_entropy": _spearman(kl[k], ent),
                             "kl_rank_corr_hidden_error": _spearman(kl[k], herr[k])}
        for c, sel in cats.items():
            d[c] = {"n": int(sel.sum()), "kl_mean": float(kl[k][sel].mean()), "kl_median": float(np.median(kl[k][sel])),
                    "delta_nll": float((nll[k] - nll_ref)[sel].mean()), "top1_agreement": float(1.0 - chg[k][sel].mean()),
                    "hidden_error_median": float(np.median(herr[k][sel])), "ref_entropy_mean": float(ent[sel].mean()),
                    "ref_nll": float(nll_ref[sel].mean())}
        return d

    tok = importlib.import_module("tokenizers").Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))  # data, parsed

    def text(i: int) -> str:
        return repr(tok.decode([i], skip_special_tokens=False))[:26]
    k0 = kl["fp16_only"]
    pk = k0[cat == 0]
    order = np.argsort(-np.where(cat == 0, k0, -1.0))[:20]
    edges = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, float("inf")]
    dec = np.array_split(np.nonzero(cat == 0)[0], 10)
    hi = ent > np.median(ent[cat == 0])
    res: Dict[str, Any] = {
        "what": f"KAT-Coder-V2.5-Dev, fp32 weights, task {task} whole ({n} tokens, prefix {pre}): where the fp16 stream's "
                "distribution change on the prompt prefix starts. Reference: the fp32 FloatOracle on the same tokens",
        "label": "measured", "task": task, "tokens": n, "prefix_tokens": pre, "prediction": PREFIX_PREDICTION,
        "rows": {k: {"what": f"{cv.name} rounding, residual override {r}, embedding noise {eps}"} for k, (cv, r, eps) in PREFIX_ROWS.items()},
        "threads": torch.get_num_threads(), "layers": layers,
        "H1": {"over_fp16_max_total": sum(r["ref"]["over_fp16_max"] for r in layers),
               "nonfinite_total": sum(v["nonfinite"] for r in layers for v in list(r["rows"].values()) + [r["local_fp16_only"]]),
               "ref_absmax": max(r["ref"]["absmax"] for r in layers),
               "ref_absmax_layer": max(layers, key=lambda r: r["ref"]["absmax"])["layer"],
               "ref_absmax_positions": sorted({r["ref"]["absmax_pos"] for r in layers})},
        "summary": {k: summary(k) for k in PREFIX_ROWS},
        "H2_fp16_only_prefix": {
            "kl_sum": float(pk.sum()), "share_top20": float(np.sort(pk)[-20:].sum() / pk.sum()),
            "share_top_1pct": float(np.sort(pk)[-max(1, len(pk) // 100):].sum() / pk.sum()),
            "histogram": [{"kl_from": edges[i], "kl_to": edges[i + 1] if i < 5 else None,
                           "positions": int(((pk >= edges[i]) & (pk < edges[i + 1])).sum()),
                           "share_of_kl": float(pk[(pk >= edges[i]) & (pk < edges[i + 1])].sum() / pk.sum())} for i in range(6)],
            "top20": [{"position": int(i), "token": ids[i], "text": text(ids[i]), "next": ids[i + 1], "next_text": text(ids[i + 1]),
                       "kl": float(k0[i]), "ref_entropy": float(ent[i]), "ref_top_prob": float(top[i]),
                       "hidden_error": float(herr["fp16_only"][i])} for i in order],
            "by_ref_entropy_half": {h: {"n": int(s.sum()), "kl_mean": float(k0[s].mean()), "hidden_error_median": float(np.median(herr["fp16_only"][s])),
                                        "ref_entropy_mean": float(ent[s].mean())}
                                    for h, s in (("high", hi & (cat == 0)), ("low", ~hi & (cat == 0)))},
            "by_position_decile": [{"from": int(d[0]), "to": int(d[-1]), "kl_mean": float(k0[d].mean()),
                                    "hidden_error_median": float(np.median(herr["fp16_only"][d])),
                                    "ref_entropy_mean": float(ent[d].mean())} for d in dec]},
        "per_position_fp16_only": {"kl": [float(f"{v:.4g}") for v in k0], "ref_entropy": [float(f"{v:.4g}") for v in ent],
                                   "hidden_error": [float(f"{v:.4g}") for v in herr["fp16_only"]], "part": [int(c) for c in cat]},
        "scoring_seconds": round(time.perf_counter() - t2, 1), "seconds": round(time.perf_counter() - t0, 1),
        "load1_max": max(r["load1"] for r in layers), "peak_rss_gib": round(peak_gib(), 3)}
    if last is not None:
        res["preflight_last_layer"] = last
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("cmd", choices=("tiny", "growth", "cost", "real", "prefix"))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--seqs", default=str(HERE.parent / "route/seqs10.json"))
    ap.add_argument("--model", help="real: the checkpoint directory (read through runtime.engine.FloatOracle only)")
    ap.add_argument("--scratch", help="real: a directory for the pass's resumable state")
    ap.add_argument("--last", type=int, help="real: stop after this layer (the timing preflight)")
    ap.add_argument("--tasks", default=",".join(REAL_TASKS), help="real: the held-out tasks, comma-separated")
    ap.add_argument("--slice", type=int, help="real: the diagnostic rows on the first N tokens of the shared prefix")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES=''")
    with torch.no_grad():
        if a.cmd == "prefix":
            if not a.model or not a.scratch:
                raise SystemExit("prefix needs --model and --scratch")
            res = study_prefix(a.seqs, a.model, Path(a.scratch), last=a.last)
        elif a.cmd == "real":
            if not a.model or not a.scratch:
                raise SystemExit("real needs --model and --scratch")
            res = study_real(a.seqs, a.model, Path(a.scratch), a.last, tuple(a.tasks.split(",")), a.slice)  # threads: Q35_THREADS (default 8), as S2
        else:
            torch.set_num_threads(1)  # as the P2 study: a BLAS result may depend on the thread count
            res = {"tiny": study_tiny, "growth": study_growth, "cost": cost}[a.cmd]()
    name = f"q35_precision_{a.cmd}" + ("_slice" if a.cmd == "real" and a.slice else "")
    name += "_full" if a.cmd == "real" and a.tasks != ",".join(REAL_TASKS) else ""
    name += "_preflight" if "preflight_last_layer" in res else ""
    path = Path(a.out) / f"{name}.json"
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {path.name}: {res.get('seconds', 0)} s, peak RSS {peak_gib():.2f} GiB")


if __name__ == "__main__":
    main()
