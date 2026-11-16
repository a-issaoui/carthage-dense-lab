#!/usr/bin/env python3
"""N35 G484 drill-down: where layer 10's fp32 parity miss enters (q35_layer_parity.json: |mine32 - ref64| 9.71e-06
against |ref32 - ref64| 1.91e-06, ratio 5.09, rule <= 4). CPU only; writes q35_layer10.json beside this file.

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 <python with transformers >= 5.2> -P research/n5/results/n35/q35_layer10.py
  Q35_MODEL_DIR overrides the checkpoint directory (default: the one tests/test_q35_block_parity.py names).

For each seed (80 seeded token ids, the residual stream entering the layer = the fp32 output of q35_blocks_ref's
layers before it, as q35_layer_parity.py), three views of the layer:
  chain   every sub-block's output with each side running its own chain from the same layer input: mine fp32,
          reference fp32, mine fp64, reference fp64 (true fp64, tests/test_q35_block_parity.ref_true_fp64).
  local   each sub-block of mine fed the REFERENCE's fp32 input of that sub-block, in fp32 and in fp64; the fp64 result
          is the exact value of that sub-block on that input, so |mine32 - exact| and |ref32 - exact| are the two
          implementations' own rounding errors there, with nothing inherited.
  order   variants of mine on the same inputs: the routed experts summed in ascending expert index (the reference's
          order) instead of q35_blocks_ref's descending-probability order, and the reference's own per-token kernel
          (torch_recurrent_gated_delta_rule) beside its chunked one.
"mine" here is a staged copy of q35_blocks_ref.deltanet_step / moe_block (same statements, cut at the tap points);
every pass asserts the staged result is bit-equal to q35_blocks_ref's own functions.

The second part checks the 40 layers of q35_layer_parity.json against a rule stated relative to the activation scale
(RULE_C below, derivation in the JSON's "rule" entry).
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tests"))
sys.path.insert(0, str(HERE))
import q35_blocks_ref as qb
import q35_layer_parity as lp
import test_q35_block_parity as tp

LAYER, N, SEEDS = 10, 80, (1, 2, 3)
U32 = qb.U32              # fp32 unit roundoff
DOT_TERMS, LANES, SIGMAS = 4096, qb.RULE_LANES, qb.RULE_SIGMAS   # the rule now lives in tests/q35_blocks_ref.py (fp32_rule_c)
RULE_C = SIGMAS * (DOT_TERMS / (3 * LANES)) ** 0.5 + 2    # 29.7; |mine32 - ref64| <= RULE_C * U32 * S, see RULE
POINTS = ("norm1", "in_proj_qkv", "conv_act", "o", "gated_norm", "out_proj", "h", "post_norm", "route_probs",
          "route_w", "experts", "shared", "moe", "layer")
tp.MODEL_DIR = os.environ.get("Q35_MODEL_DIR", tp.MODEL_DIR)


def md(a, b):
    return float((a.double() - b.double()).abs().max())


# ---- mine, staged: q35_blocks_ref's statements cut at the tap points ----------------------------------------------
def st_inproj(W, cfg, i, u):
    p = qb.LAYER.format(i) + "linear_attn."
    return {k: torch.stack([W[p + f"in_proj_{k}.weight"] @ u[t] for t in range(u.shape[0])]) for k in ("qkv", "z", "b", "a")}


def st_conv(W, cfg, i, pre):
    p = qb.LAYER.format(i) + "linear_attn."
    conv, out = qb.deltanet_init_state(cfg, pre.dtype)[1], []
    for t in range(pre.shape[0]):
        window = torch.cat([conv, pre[t][:, None]], dim=1)
        out.append(F.silu((window * W[p + "conv1d.weight"][:, 0, :]).sum(-1)))
        conv = window[:, 1:]
    return torch.stack(out)


def st_recur(W, cfg, i, act, b_lin, a_lin):
    p = qb.LAYER.format(i) + "linear_attn."
    kh, vh, dk, dv, key_dim, _, _ = qb.deltanet_dims(cfg)
    S, out = qb.deltanet_init_state(cfg, act.dtype)[0], []
    for t in range(act.shape[0]):
        beta = torch.sigmoid(b_lin[t])
        g = -W[p + "A_log"].exp() * F.softplus(a_lin[t] + W[p + "dt_bias"])
        qkv = act[t]
        q, k, v = qkv[:key_dim].view(kh, dk), qkv[key_dim:2 * key_dim].view(kh, dk), qkv[2 * key_dim:].view(vh, dv)
        q = qb.l2norm(q).repeat_interleave(vh // kh, dim=0) * dk ** -0.5
        k = qb.l2norm(k).repeat_interleave(vh // kh, dim=0)
        S = S * g.exp()[:, None, None]
        delta = (v - torch.einsum("hkv,hk->hv", S, k)) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        out.append(torch.einsum("hkv,hk->hv", S, q))
    return torch.stack(out)


def st_gnorm(W, cfg, i, o, z):
    p = qb.LAYER.format(i) + "linear_attn."
    vh, dv = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
    return torch.stack([qb.rms_norm_gated(o[t], z[t].view(vh, dv), W[p + "norm.weight"], cfg["rms_norm_eps"])
                        for t in range(o.shape[0])])


def st_out(W, cfg, i, gn):
    w = W[qb.LAYER.format(i) + "linear_attn.out_proj.weight"]
    return torch.stack([w @ gn[t].reshape(-1) for t in range(gn.shape[0])])


def st_moe(W, cfg, i, u2, idx, w, ascending=False):
    """(routed sum, gated shared expert). ascending: each token's experts added in ascending expert index."""
    p = qb.LAYER.format(i) + "mlp."
    ex, sh = [], []
    for t in range(u2.shape[0]):
        y = torch.zeros_like(u2[t])
        pairs = list(zip(idx[t].tolist(), w[t], strict=True))
        for e, we in (sorted(pairs, key=lambda r: r[0]) if ascending else pairs):
            y = y + we * qb._mlp(W, f"{p}experts.{e}.", u2[t])
        ex.append(y)
        sh.append(torch.sigmoid(W[p + "shared_expert_gate.weight"] @ u2[t]) * qb._mlp(W, p + "shared_expert.", u2[t]))
    return torch.stack(ex), torch.stack(sh)


def mine_chain(W, cfg, i, x):
    p, eps, m = qb.LAYER.format(i), cfg["rms_norm_eps"], {}
    m["norm1"] = u = qb.rms_norm(x, W[p + "input_layernorm.weight"], eps)
    pr = st_inproj(W, cfg, i, u)
    m["in_proj_qkv"] = pr["qkv"]
    m["conv_act"] = st_conv(W, cfg, i, pr["qkv"])
    m["o"] = st_recur(W, cfg, i, m["conv_act"], pr["b"], pr["a"])
    m["gated_norm"] = st_gnorm(W, cfg, i, m["o"], pr["z"])
    m["out_proj"] = st_out(W, cfg, i, m["gated_norm"])
    assert torch.equal(m["out_proj"], qb.deltanet_forward(W, cfg, i, u)[0]), "staged mixer != q35_blocks_ref"
    m["h"] = h = x + m["out_proj"]
    m["post_norm"] = u2 = qb.rms_norm(h, W[p + "post_attention_layernorm.weight"], eps)
    m["idx"], m["route_w"], m["route_probs"] = qb.moe_route(W, cfg, i, u2)
    m["experts"], m["shared"] = st_moe(W, cfg, i, u2, m["idx"], m["route_w"])
    m["moe"] = m["experts"] + m["shared"]
    assert torch.equal(m["moe"], qb.moe_block(W, cfg, i, u2)), "staged MoE != q35_blocks_ref"
    m["layer"] = h + m["moe"]
    assert torch.equal(m["layer"], qb.layer_forward(W, cfg, i, x)[0]), "staged layer != q35_blocks_ref"
    return m


# ---- the reference, tapped ----------------------------------------------------------------------------------------
def ref_chain(W, cfg, i, x, hit, f64):
    """transformers' layer i on x with every sub-block's output captured. Returns (taps, layer): the layer is kept
    because W's expert entries point into its stacked storage."""
    mq, r = tp._mq(), {}
    vh, dv = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
    with tp.ref_true_fp64(f64):
        rc = tp.ref_config(cfg)
        layer, rot = tp.build_ref_layer(rc, W, i, hit), mq.Qwen3_5MoeTextRotaryEmbedding(rc)
        la, mlp = layer.linear_attn, layer.mlp
        orig = {k: vars(mq)[k] for k in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule")}

        def conv_w(*a, **k):
            out = orig["causal_conv1d_fn"](*a, **k)
            r["conv_act"] = out[0].transpose(0, 1).clone()
            return out

        def chunk_w(*a, **k):
            out = orig["torch_chunk_gated_delta_rule"](*a, **k)
            r["o"] = out[0][0].clone()
            return out

        def keep(name, f=lambda o: o):
            def hook(_m, _inp, out):
                r[name] = f(out).clone()
            return hook
        hooks = [mod.register_forward_hook(keep(name, f)) for mod, name, f in (
            (layer.input_layernorm, "norm1", lambda o: o[0]), (la.in_proj_qkv, "in_proj_qkv", lambda o: o[0]),
            (la.in_proj_z, "z", lambda o: o[0]), (la.in_proj_b, "b", lambda o: o[0]), (la.in_proj_a, "a", lambda o: o[0]),
            (la.norm, "gated_norm", lambda o: o.view(-1, vh, dv)), (la.out_proj, "out_proj", lambda o: o[0]),
            (layer.post_attention_layernorm, "post_norm", lambda o: o[0]), (mlp.gate, "logits", lambda o: o[0]),
            (mlp.gate, "route_w", lambda o: o[1]), (mlp.gate, "idx", lambda o: o[2]), (mlp.experts, "experts", lambda o: o),
            (mlp.shared_expert, "shared_raw", lambda o: o), (mlp.shared_expert_gate, "shared_gate", lambda o: o),
            (mlp, "moe", lambda o: o[0]))]
        vars(mq).update(causal_conv1d_fn=conv_w, torch_chunk_gated_delta_rule=chunk_w)
        try:
            pe = tp.ref_positions(rot, 0, x.shape[0], x[None])
            r["layer"] = layer(x[None], position_embeddings=pe, attention_mask=None, past_key_values=None)[0].clone()
        finally:
            vars(mq).update(orig)
            for h in hooks:
                h.remove()
    r["h"] = x + r["out_proj"]                                    # the reference's own statement: residual + mixer
    r["route_probs"] = torch.softmax(r["logits"], dim=-1)          # as the router: softmax in the working dtype
    r["shared"] = torch.sigmoid(r["shared_gate"]) * r["shared_raw"]
    return r, layer


def ref_recurrent_kernel(cfg, W, i, r32):
    """The reference's per-token kernel on the reference's own fp32 q | k | v, g, beta (what its cache path runs)."""
    mq, p = tp._mq(), qb.LAYER.format(i) + "linear_attn."
    kh, vh, dk, dv, key_dim, _, _ = qb.deltanet_dims(cfg)
    act, n = r32["conv_act"], r32["conv_act"].shape[0]
    q, k, v = act[:, :key_dim].reshape(1, n, kh, dk), act[:, key_dim:2 * key_dim].reshape(1, n, kh, dk), act[:, 2 * key_dim:].reshape(1, n, vh, dv)
    g = -W[p + "A_log"].float().exp() * F.softplus(r32["a"][None].float() + W[p + "dt_bias"])
    return mq.torch_recurrent_gated_delta_rule(q, k, v, g=g, beta=r32["b"][None].sigmoid(), initial_state=None,
                                               output_final_state=False, use_qk_l2norm_in_kernel=True)[0][0]


def local(cfg, i, W, x, r32, idx):
    """mine's sub-blocks on the reference's fp32 inputs, in W.dtype."""
    d, p, eps = W.dtype, qb.LAYER.format(i), cfg["rms_norm_eps"]
    c = {k: v.to(d) for k, v in r32.items() if v.is_floating_point()}
    o = {"norm1": qb.rms_norm(x.to(d), W[p + "input_layernorm.weight"], eps)}
    o["in_proj_qkv"] = st_inproj(W, cfg, i, c["norm1"])["qkv"]
    o["conv_act"] = st_conv(W, cfg, i, c["in_proj_qkv"])
    o["o"] = st_recur(W, cfg, i, c["conv_act"], c["b"], c["a"])
    o["gated_norm"] = st_gnorm(W, cfg, i, c["o"], c["z"])
    o["out_proj"] = st_out(W, cfg, i, c["gated_norm"])
    o["post_norm"] = qb.rms_norm(c["h"], W[p + "post_attention_layernorm.weight"], eps)
    idx2, o["route_w"], o["route_probs"] = qb.moe_route(W, cfg, i, c["post_norm"])
    o["route_same"] = bool(torch.equal(idx2, idx))
    w = o["route_w"] if o["route_same"] else torch.gather(o["route_probs"], 1, idx) / torch.gather(o["route_probs"], 1, idx).sum(-1, keepdim=True)
    o["experts"], o["shared"] = st_moe(W, cfg, i, c["post_norm"], idx, w)
    if d == torch.float32:
        o["experts_ascending"] = st_moe(W, cfg, i, c["post_norm"], idx, w, ascending=True)[0]
    return o


def one_seed(cfg, seed):
    i, t0 = LAYER, time.time()
    lp.reset_peak()
    W = lp.PreadWeights(tp.MODEL_DIR, torch.float32)
    x = qb.seeded_inputs(W, lambda ids: W.rows(qb.EMBED, ids), cfg, N, seed, (i,))[i]
    W.close()
    gc.collect()
    lp.LIBC.malloc_trim(0)
    W32, W64 = lp.PreadWeights(tp.MODEL_DIR, torch.float32), lp.PreadWeights(tp.MODEL_DIR, torch.float64)
    m32 = mine_chain(W32, cfg, i, x)
    hit = set(m32["idx"].flatten().tolist())
    r32, keep32 = ref_chain(W32, cfg, i, x, hit, False)
    m64 = mine_chain(W64, cfg, i, x.double())
    hit64 = set(m64["idx"].flatten().tolist())
    r64, keep64 = ref_chain(W64, cfg, i, x.double(), hit64, True)
    row = {"seed": seed, "layer": i, "tokens": N, "max_abs_input": float(x.abs().max()),
           "route_equal": {"mine32_ref32": bool(torch.equal(m32["idx"], r32["idx"])), "mine64_ref64": bool(torch.equal(m64["idx"], r64["idx"])),
                           "fp32_is_fp64": bool(torch.equal(m32["idx"], m64["idx"]))}, "experts_hit": len(hit)}
    row["chain"] = {k: {"max_abs": float(r64[k].abs().max()), "mine32_vs_ref32": md(m32[k], r32[k]),
                        "ref32_vs_ref64": md(r32[k], r64[k]), "mine32_vs_ref64": md(m32[k], r64[k]),
                        "mine64_vs_ref64": md(m64[k], r64[k])} for k in POINTS}
    for c in row["chain"].values():
        c["ratio"] = c["mine32_vs_ref64"] / c["ref32_vs_ref64"] if c["ref32_vs_ref64"] else None
        c["mine32_over_u_scale"], c["ref32_over_u_scale"] = c["mine32_vs_ref64"] / (U32 * c["max_abs"]), c["ref32_vs_ref64"] / (U32 * c["max_abs"])
    # where the layer-output error sits
    e_m, e_r = (m32["layer"].double() - r64["layer"]).abs(), (r32["layer"].double() - r64["layer"]).abs()
    row["layer_output_error_at"] = {}
    for name, e in (("mine32", e_m), ("ref32", e_r)):
        t, dch = divmod(int(e.argmax()), e.shape[1])
        v = float(r64["layer"][t, dch])
        ulp = float(torch.nextafter(torch.tensor(abs(v), dtype=torch.float32), torch.tensor(float("inf"))) - abs(torch.tensor(v, dtype=torch.float32)))
        row["layer_output_error_at"][name] = {
            "token": t, "channel": dch, "error": float(e[t, dch]), "ref64_value": v, "ulp32_of_value": ulp,
            "error_in_ulps": float(e[t, dch]) / ulp, "input": float(x[t, dch]), "mixer_out": float(r64["out_proj"][t, dch]),
            "moe_out": float(r64["moe"][t, dch]), "experts": float(r64["experts"][t, dch]), "shared": float(r64["shared"][t, dch]),
            "mine32_mixer_err_here": abs(float(m32["out_proj"][t, dch]) - float(r64["out_proj"][t, dch])),
            "mine32_moe_err_here": abs(float(m32["moe"][t, dch]) - float(r64["moe"][t, dch])),
            "ref32_mixer_err_here": abs(float(r32["out_proj"][t, dch]) - float(r64["out_proj"][t, dch])),
            "ref32_moe_err_here": abs(float(r32["moe"][t, dch]) - float(r64["moe"][t, dch]))}
    row["channel_of_max_abs_output"] = int(r64["layer"].abs().max(0).values.argmax())
    row["max_abs_by_part"] = {k: float(r64[k].abs().max()) for k in ("out_proj", "h", "experts", "shared", "moe", "layer")}
    # local: both implementations on the reference's fp32 inputs, against the exact (fp64) value on those inputs
    l32, l64 = local(cfg, i, W32, x, r32, r32["idx"]), local(cfg, i, W64, x, r32, r32["idx"])
    row["local_route_same"] = {"fp32": l32["route_same"], "fp64": l64["route_same"]}
    row["local"] = {}
    for k in ("norm1", "in_proj_qkv", "conv_act", "o", "gated_norm", "out_proj", "post_norm", "route_probs", "route_w", "experts", "shared"):
        s = float(l64[k].abs().max())
        row["local"][k] = {"max_abs": s, "mine32_err": md(l32[k], l64[k]), "ref32_err": md(r32[k], l64[k]),
                           "mine32_vs_ref32": md(l32[k], r32[k])}
        row["local"][k]["mine32_over_u_scale"], row["local"][k]["ref32_over_u_scale"] = row["local"][k]["mine32_err"] / (U32 * s), row["local"][k]["ref32_err"] / (U32 * s)
    rk = ref_recurrent_kernel(cfg, W32, i, r32)
    row["order"] = {"experts_ascending_err": md(l32["experts_ascending"], l64["experts"]),
                    "experts_ascending_vs_ref32": md(l32["experts_ascending"], r32["experts"]),
                    "experts_probability_order_err": row["local"]["experts"]["mine32_err"],
                    "ref_recurrent_kernel_err": md(rk, l64["o"]), "ref_recurrent_kernel_vs_mine32": md(rk, l32["o"]),
                    "ref_chunk_kernel_err": row["local"]["o"]["ref32_err"], "mine_recurrence_err": row["local"]["o"]["mine32_err"]}
    # out_proj, where the miss enters: one row of 4096 products per output. q35_blocks_ref runs it per token (a
    # matrix-vector product), the reference over all tokens at once (F.linear, a matrix-matrix product).
    wo32, wo64 = W32[qb.LAYER.format(i) + "linear_attn.out_proj.weight"], W64[qb.LAYER.format(i) + "linear_attn.out_proj.weight"]
    gn = r32["gated_norm"].reshape(N, -1)
    row["order"].update({"out_proj_batched_err": md(gn @ wo32.T, l64["out_proj"]),
                         "out_proj_batched_vs_ref32": md(gn @ wo32.T, r32["out_proj"]),
                         "out_proj_F_linear_3d_vs_ref32": md(F.linear(gn[None], wo32)[0], r32["out_proj"]),
                         "out_proj_per_token_err": row["local"]["out_proj"]["mine32_err"],
                         # mine's own chain with only out_proj batched: is the layer then inside the old rule?
                         "chain_out_proj_batched_vs_ref64": md(m32["gated_norm"].reshape(N, -1) @ wo32.T, r64["out_proj"]),
                         "chain_out_proj_per_token_vs_ref64": row["chain"]["out_proj"]["mine32_vs_ref64"],
                         "chain_out_proj_ref32_vs_ref64": row["chain"]["out_proj"]["ref32_vs_ref64"]})
    # mine's whole layer with only that line batched, against the old rule
    hb = x + m32["gated_norm"].reshape(N, -1) @ wo32.T
    yb = hb + qb.moe_block(W32, cfg, i, qb.rms_norm(hb, W32[qb.LAYER.format(i) + "post_attention_layernorm.weight"], cfg["rms_norm_eps"]))
    row["layer_with_out_proj_batched"] = {"mine32_vs_ref64": md(yb, r64["layer"]), "mine32_vs_ref32": md(yb, r32["layer"]),
                                          "ref32_vs_ref64": row["chain"]["layer"]["ref32_vs_ref64"],
                                          "ratio": md(yb, r64["layer"]) / row["chain"]["layer"]["ref32_vs_ref64"],
                                          "ratio_per_token": row["chain"]["layer"]["ratio"]}
    row["out_proj_dot"] = {}
    for name, e in (("mine32", (l32["out_proj"].double() - l64["out_proj"]).abs()), ("ref32", (r32["out_proj"].double() - l64["out_proj"]).abs())):
        t, dch = divmod(int(e.argmax()), e.shape[1])
        A, y = float((wo64[dch].abs() * gn[t].double().abs()).sum()), float(l64["out_proj"][t, dch])
        row["out_proj_dot"][name] = {"token": t, "channel": dch, "error": float(e[t, dch]), "value": y, "terms": wo64.shape[1],
                                     "sum_abs_products": A, "sum_abs_over_value": A / abs(y), "error_over_u_sum_abs": float(e[t, dch]) / (U32 * A),
                                     "error_over_u_value": float(e[t, dch]) / (U32 * abs(y))}
    # the layer output with one of mine's parts replaced by the reference's fp32 value: which part carries the miss
    swap = {"mine_mixer+ref_moe_on_mine_h": md(m32["h"] + r32["moe"], r64["layer"]),
            "ref_mixer+mine_moe_local": md(r32["h"] + (l32["experts"] + l32["shared"]), r64["layer"]),
            "ref_h+ref_moe": md(r32["h"] + r32["moe"], r64["layer"]), "mine_h+mine_moe": md(m32["h"] + m32["moe"], r64["layer"])}
    row["swap_layer_output_vs_ref64"] = swap
    row["seconds"], row["peak_rss_gib"] = round(time.time() - t0, 1), round(lp.rss_gib("VmHWM"), 2)
    W32.close()
    W64.close()
    del keep32, keep64
    gc.collect()
    lp.LIBC.malloc_trim(0)
    return row


def rule_check():
    """The 40 layers of q35_layer_parity.json against |mine32 - ref64| <= RULE_C * U32 * S, S = the larger of the
    layer's input and output max |activation| (the input's is the previous layer's output's; layer 0: its own output)."""
    rows = json.loads((HERE / "q35_layer_parity.json").read_text())["runs"][0]["layers"]  # seed 1, the first run
    out, prev = [], None
    for r in rows:
        s = max(r["max_abs_ref"], prev if prev is not None else r["max_abs_ref"])
        prev = r["max_abs_ref"]
        out.append({"layer": r["layer"], "kind": r["kind"], "scale": s, "mine32_vs_ref64": r["mine32_vs_ref64"],
                    "ref32_vs_ref64": r["ref32_vs_ref64"], "mine32_over_u_scale": r["mine32_vs_ref64"] / (U32 * s),
                    "ref32_over_u_scale": r["ref32_vs_ref64"] / (U32 * s), "bound": RULE_C * U32 * s,
                    "old_ratio": r["ratio_mine32_over_ref32_error"], "old_pass": r["pass"],
                    "pass": bool(r["mine32_vs_ref64"] <= RULE_C * U32 * s and r["rel_mine64_vs_ref64"] <= tp.FP64_REL
                                 and r["route_equal_fp32"] and r["route_equal_fp64"])})
    return out


DECISION = (
    "(2) fp32 rounding at the activation scale. The miss enters at linear_attn.out_proj (tests/q35_blocks_ref.py "
    "deltanet_step, its return line `T[p + 'out_proj.weight'] @ o.reshape(value_dim)`): at token 0 this 4096-term dot "
    "product writes the layer's massive activation (26 to 29 into channel 1108, from a layer input of 2.5 to 3.9), "
    "its products all of one sign (sum|w x| / |value| = 1.01), and each implementation rounds it by 3.5 to 15 units "
    "of u32 x |value| (seeds[].out_proj_dot). Everything before out_proj is below 7e-06 only because of its scale and "
    "does not grow; the gated norm and both RMS norms are bit-equal to the reference's on the same input "
    "(seeds[].local.*.mine32_vs_ref32 = 0), and the MoE half contributes under 4e-07. The recurrence (per token "
    "against the reference's chunked kernel) and the experts' summation order (descending probability against "
    "ascending index) change nothing visible (seeds[].order). "
    "Decision: (1), with (2)'s rule as the lasting fix. The operation-order difference is at that line: "
    "q35_blocks_ref multiplies per token (a matrix-vector product), the reference calls F.linear over all tokens (a "
    "matrix-matrix product). On the same input the batched form `gn.reshape(n, -1) @ W.T` reproduces the reference's "
    "bits (seeds[].order.out_proj_batched_vs_ref32 = 0), and with mine's own chain it brings the layer inside the old "
    "rule on every seed (seeds[].layer_with_out_proj_batched.ratio). The change: deltanet_step returns the gated-norm "
    "output and deltanet_forward applies out_proj once to the stacked rows. It copies a BLAS routine's summation "
    "order, though, so it holds for this torch build only, and the old rule stays fragile: its denominator, the "
    "reference's own maximum error, drew 1.1 u32 x scale on seed 1 against 4.1 and 5.6 on seeds 2 and 3, while mine "
    "drew 5.7, 4.3 and 7.3. The rule below does not depend on that draw.")
RULE = {
    "statement": "|mine32 - ref64|_max <= C * u32 * S per layer; u32 = 2^-24; S = max(max|layer input|, max|layer "
                 "output|); C = SIGMAS * sqrt(n / (3 * L)) + 2 with n = the longest dot product written into the "
                 "residual stream (out_proj / o_proj in-features, 4096 here, from the config), L = 16 accumulators "
                 "[estimate], SIGMAS = 3. The fp64 clause (1e-10 relative) and the routing clauses are kept unchanged.",
    "C": RULE_C,
    "derivation": [
        "Layer output = x + m + e. Each of the two fp32 additions rounds by at most u32 * S: the '+ 2'.",
        "m ends in a dot product of n terms summed in L SIMD accumulators, n / L additions each. When one product "
        "carries the value (the massive activation: sum|w x| / |value| = 1.01 measured), every later addition in "
        "its accumulator rounds a partial sum of magnitude |value|: an error uniform in +-u32 * |value|, variance "
        "(u32 |value|)^2 / 3. Up to n / L of them add as a random walk: sigma <= u32 * |value| * sqrt(n / (3 L)) = "
        "9.2 u32 |value| for n = 4096, L = 16; three sigma = 27.7.",
        "Measured against it: the out_proj element with the largest error has 3.5 to 15.1 u32 x |value| over three "
        "seeds and both implementations (seeds[].out_proj_dot.error_over_u_value); at the layer output the largest "
        "|error| / (u32 S) is 7.3 (mine) and 5.6 (the reference) over the three seeds, and 8.5 (mine) and 10.1 (the "
        "reference) over the 40 layers of q35_layer_parity.json (rule_check_40_layers).",
        "The worst-case bound, gamma_n * sum|w x| = 4096 u32 * sum|w x| (Higham 2002, section 3.1), is 140 times "
        "looser than C and would hide an fp32 defect; the random-walk bound is the one that fits.",
        "S takes the input as well as the output: a layer that removes a large activation (layer 31: 27.9 in, 3.7 "
        "out) still rounds at the scale it read. L is the BLAS kernel's accumulator count, not read from the build: "
        "an estimate; L = 8 gives C = 41.2, L = 32 gives 21.6, all above every measured value."],
    "why_not_the_old_rule": "4 x |ref32 - ref64| compares two draws of a maximum over 163,840 elements; the reference's "
                            "draw alone moves by a factor of 5 between seeds on the same layer (seeds[].chain.layer)."}


def main():
    cfg = tp.text_config()
    assert cfg["layer_types"][LAYER] == "linear_attention"
    out = {"what": f"layer {LAYER} (Gated DeltaNet) of KAT-Coder-V2.5-Dev: where the fp32 difference between "
                   "tests/q35_blocks_ref.py and transformers enters", "label": "measured", "tokens": N,
           "torch": torch.__version__, "transformers": __import__("transformers").__version__,
           "threads": torch.get_num_threads(), "u32": U32, "points": list(POINTS), "seeds": []}
    with torch.no_grad():
        for seed in SEEDS:
            row = one_seed(cfg, seed)
            out["seeds"].append(row)
            print(json.dumps({"seed": seed, "layer_chain": row["chain"]["layer"], "seconds": row["seconds"],
                              "peak_rss_gib": row["peak_rss_gib"]}), flush=True)
            (HERE / "q35_layer10.json").write_text(json.dumps(out, indent=1) + "\n")
    out["decision"] = DECISION
    out["rule"] = RULE
    out["rule_check_40_layers"] = rule_check()
    out["rule_check_failing"] = [r["layer"] for r in out["rule_check_40_layers"] if not r["pass"]]
    out["peak_rss_gib"] = max(r["peak_rss_gib"] for r in out["seeds"])
    (HERE / "q35_layer10.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
