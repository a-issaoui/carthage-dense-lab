"""Test-only reference (not a test): qwen3_5_moe (Qwen3.6-35B-A3B / KAT-Coder-V2.5-Dev), the family's three blocks,
written independently of runtime/engine.py. tests/test_q35_block_parity.py checks it against transformers' own
modules; tests/test_q35_oracle.py checks the engine's FloatOracle against it.

Plain functions over a mapping T of tensors under the checkpoint's own names (model.language_model.layers.{i}. ...),
already converted to the working dtype (fp32 or fp64); cfg is config.json's text_config dict, unmodified. Batch is
implicit: x is [n, hidden]. No transformers import. Written against transformers 5.23.0
(models/qwen3_5_moe/modeling_qwen3_5_moe.py); the comments name the reference function each block mirrors.

Every function computes in x.dtype. The reference forces fp32 inside the delta rule, the gated norm, the RMS norms and
the two softmaxes whatever the model dtype is; with fp32 inputs that is the same thing.

State per layer, so decode continues from a prefill:
  linear_attention layer: (S, conv)  S [value_heads, key_head_dim, value_head_dim], conv [conv_dim, kernel - 1]
  full_attention layer:   (K, V)     each [kv_heads, tokens so far, head_dim]; K after k_norm and RoPE
"""
import torch
import torch.nn.functional as F

LAYER = "model.language_model.layers.{}."
EMBED = "model.language_model.embed_tokens.weight"
FINAL_NORM = "model.language_model.norm.weight"
HEAD = "lm_head.weight"
L2_EPS = 1e-6  # the reference's l2norm default; not a config field

# ---- the parity rule (shared by tests/test_q35_block_parity.py, tests/test_q35_oracle.py and
# research/n5/results/n35/q35_layer_parity.py) ---------------------------------------------------------------------
# fp64: |a64 - ref64| <= FP64_REL x max|ref64|.
# fp32: |a32 - ref64| <= C x U32 x S, with U32 = 2^-24 (fp32 unit roundoff), S = max(max|layer input|,
# max|layer output|) and C = SIGMAS x sqrt(n / (3 x LANES)) + 2 (29.7 for this family). Derivation (N5 G488,
# research/n5/results/n35/q35_layer10.json "rule"):
#   - layer output = x + m + e: each of the two fp32 additions rounds by at most U32 x S, the "+ 2";
#   - m ends in a dot product of n terms (out_proj / o_proj in-features: 4096, from the config) summed in LANES SIMD
#     accumulators, n / LANES additions each. When one product carries the value (the massive activation of layer
#     10: sum|w x| / |value| = 1.01 [measured]), each later addition in its accumulator rounds a partial sum of that
#     magnitude: an error uniform in +-U32 x |value|, variance (U32 |value|)^2 / 3; n / LANES of them add as a random
#     walk, sigma <= U32 x |value| x sqrt(n / (3 x LANES)) = 9.2 U32 |value|; SIGMAS = 3 of them is 27.7;
#   - S takes the input as well as the output: a layer that removes a large activation (layer 31: 27.9 in, 3.7 out)
#     still rounds at the scale it read;
#   - LANES is the BLAS kernel's accumulator count, not read from the build [estimate]: 8 gives C = 41.2, 32 gives
#     21.6, all above every measured value (largest over 40 layers: 8.5 mine, 10.1 the reference);
#   - the worst-case bound (gamma_n x sum|w x|, Higham 2002 section 3.1) is 140 times looser and would hide a defect.
# It replaces "|a32 - ref64| <= 4 x |ref32 - ref64|", whose denominator is one draw of a maximum over 163,840
# elements and moved by a factor of 5 between seeds on one layer (G484).
U32, FP64_REL = 2.0 ** -24, 1e-10
RULE_SIGMAS, RULE_LANES = 3.0, 16


def fp32_rule_c(cfg):
    """C of the fp32 rule above; n is the longer of the two projections that write the mixer into the stream."""
    n = max(cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"], cfg["num_attention_heads"] * cfg["head_dim"])
    return RULE_SIGMAS * (n / (3 * RULE_LANES)) ** 0.5 + 2


def fp32_bound(cfg, *tensors):
    """C x U32 x S, S = the largest |element| of `tensors` (a layer's input and its fp64 reference output)."""
    return fp32_rule_c(cfg) * U32 * max(float(t.abs().max()) for t in tensors)


# ---- norms -------------------------------------------------------------------------------------------------------
def rms_norm(x, w, eps):
    """Qwen3_5MoeRMSNorm ('zero-centred'): the stored weight is w and the applied gain is 1 + w.
    Used for input_layernorm, post_attention_layernorm, self_attn.q_norm / k_norm and the final norm."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w)


def rms_norm_gated(x, gate, w, eps):
    """Qwen3_5MoeRMSNormGated (linear_attn.norm): the stored weight is the gain itself (no 1 +), the norm comes
    before the gate, and the gate is SiLU(z), not a sigmoid."""
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)) * F.silu(gate)


def l2norm(x):
    """The reference's l2norm: x * rsqrt(sum(x^2) + 1e-6), eps inside the root."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + L2_EPS)


# ---- Gated DeltaNet mixer ----------------------------------------------------------------------------------------
def deltanet_dims(cfg):
    kh, vh = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    return kh, vh, dk, dv, kh * dk, vh * dv, 2 * kh * dk + vh * dv  # ..., key_dim, value_dim, conv_dim


def deltanet_init_state(cfg, dtype=torch.float32):
    kh, vh, dk, dv, _, _, conv_dim = deltanet_dims(cfg)
    return (torch.zeros(vh, dk, dv, dtype=dtype), torch.zeros(conv_dim, cfg["linear_conv_kernel_dim"] - 1, dtype=dtype))


def deltanet_read(T, cfg, i, x, state):
    """One token through layer i's mixer up to out_proj. x [hidden] is the input_layernorm output; returns
    (o [value_dim], state): the gated-norm output, out_proj's input.
    The recurrence is torch_recurrent_gated_delta_rule; the conv is causal_conv1d_update."""
    p = LAYER.format(i) + "linear_attn."
    kh, vh, dk, dv, key_dim, value_dim, _ = deltanet_dims(cfg)
    S, conv = state
    qkv = T[p + "in_proj_qkv.weight"] @ x                                   # [conv_dim], order q | k | v
    z = (T[p + "in_proj_z.weight"] @ x).view(vh, dv)                        # the output gate's input
    beta = torch.sigmoid(T[p + "in_proj_b.weight"] @ x)                     # [vh] write strength
    g = -T[p + "A_log"].exp() * F.softplus(T[p + "in_proj_a.weight"] @ x + T[p + "dt_bias"])  # [vh] log decay <= 0
    # Depthwise causal conv, no bias, then SiLU. conv1d.weight is [conv_dim, 1, kernel]; tap kernel-1 is this token.
    window = torch.cat([conv, qkv[:, None]], dim=1)                         # [conv_dim, kernel], oldest first
    qkv = F.silu((window * T[p + "conv1d.weight"][:, 0, :]).sum(-1))
    conv = window[:, 1:]
    q, k, v = qkv[:key_dim].view(kh, dk), qkv[key_dim:2 * key_dim].view(kh, dk), qkv[2 * key_dim:].view(vh, dv)
    # Each key head serves vh // kh consecutive value heads; q and k are L2-normalised per head, q then scaled.
    q = l2norm(q).repeat_interleave(vh // kh, dim=0) * dk ** -0.5
    k = l2norm(k).repeat_interleave(vh // kh, dim=0)
    S = S * g.exp()[:, None, None]                                          # decay
    delta = (v - torch.einsum("hkv,hk->hv", S, k)) * beta[:, None]          # what the decayed state misses
    S = S + k[:, :, None] * delta[:, None, :]                               # rank-1 write
    o = torch.einsum("hkv,hk->hv", S, q)                                    # read with the updated state
    o = rms_norm_gated(o, z, T[p + "norm.weight"], cfg["rms_norm_eps"])     # per value head, over dv
    return o.reshape(value_dim), (S, conv)


def deltanet_forward(T, cfg, i, x, state=None):
    """x [n, hidden] token by token from state (None: zeros). Returns (y [n, hidden], state). Only out_proj is
    batched: one F.linear over the n rows, as the reference does, which is bit-equal to it in fp32 on this torch
    build (a per-token matrix-vector product sums in another order: N5 G484, G488)."""
    state = deltanet_init_state(cfg, x.dtype) if state is None else state
    os_ = []
    for t in range(x.shape[0]):
        o, state = deltanet_read(T, cfg, i, x[t], state)
        os_.append(o)
    return F.linear(torch.stack(os_), T[LAYER.format(i) + "linear_attn.out_proj.weight"]), state


def deltanet_step(T, cfg, i, x, state):
    """One token (decode continuation): x [hidden] -> (y [hidden], state); deltanet_forward on one row."""
    y, state = deltanet_forward(T, cfg, i, x[None], state)
    return y[0], state


# ---- gated full attention ----------------------------------------------------------------------------------------
def rope_cos_sin(cfg, positions, dtype):
    """Text-only positions: the reference expands the same 1-D position to the three mrope axes, so mrope_section and
    mrope_interleaved select among equal values and this is plain 1-D RoPE over the first
    rot = int(head_dim * partial_rotary_factor) dims of each head. inv_freq[j] = theta^(-2j / rot), j < rot / 2;
    pairing is rotate_half within the rotated slice: dim j with dim j + rot / 2. Returns cos, sin [n, rot / 2]."""
    rp = cfg["rope_parameters"]
    rot = int(cfg["head_dim"] * rp["partial_rotary_factor"])
    inv_freq = 1.0 / (rp["rope_theta"] ** (torch.arange(0, rot, 2, dtype=dtype) / rot))
    ang = positions.to(dtype)[:, None] * inv_freq
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x [n, heads, head_dim]; rotates dims [0, rot) and passes the rest through."""
    h = cos.shape[-1]
    a, b, rest = x[..., :h], x[..., h:2 * h], x[..., 2 * h:]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([a * c - b * s, b * c + a * s, rest], dim=-1)


def gated_attention(T, cfg, i, x, pos=0, kv=None):
    """x [n, hidden] (input_layernorm output) at positions pos .. pos + n - 1; kv = (K, V) of the earlier tokens or
    None. Returns (y [n, hidden], (K, V)) with the n new rows appended. Causal: token t sees the cache and rows <= t."""
    p = LAYER.format(i) + "self_attn."
    n, H, KV, D, eps = x.shape[0], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["rms_norm_eps"]
    # q_proj has 2 * H * D rows laid out per head: head h owns rows [2hD, 2hD + D) = query, [2hD + D, 2hD + 2D) = gate.
    qg = (x @ T[p + "q_proj.weight"].T).view(n, H, 2 * D)
    q, gate = qg[..., :D], qg[..., D:].reshape(n, H * D)
    q = rms_norm(q, T[p + "q_norm.weight"], eps)                             # per head, over head_dim
    k = rms_norm((x @ T[p + "k_proj.weight"].T).view(n, KV, D), T[p + "k_norm.weight"], eps)
    v = (x @ T[p + "v_proj.weight"].T).view(n, KV, D)                        # no norm, no RoPE
    cos, sin = rope_cos_sin(cfg, torch.arange(pos, pos + n), x.dtype)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    k, v = k.transpose(0, 1), v.transpose(0, 1)                              # [KV, n, D]
    if kv is not None:
        k, v = torch.cat([kv[0], k], dim=1), torch.cat([kv[1], v], dim=1)
    past = k.shape[1] - n
    rep = H // KV                                                            # kv head j serves query heads j*rep ..
    scores = torch.einsum("nhd,hmd->hnm", q, k.repeat_interleave(rep, dim=0)) * D ** -0.5
    future = torch.arange(k.shape[1])[None, :] > (past + torch.arange(n))[:, None]
    scores = scores.masked_fill(future[None], float("-inf"))
    out = torch.einsum("hnm,hmd->nhd", torch.softmax(scores, dim=-1), v.repeat_interleave(rep, dim=0))
    out = out.reshape(n, H * D) * torch.sigmoid(gate)                        # the output gate, before o_proj
    return out @ T[p + "o_proj.weight"].T, (k, v)


# ---- MoE block ---------------------------------------------------------------------------------------------------
def moe_route(T, cfg, i, x):
    """Softmax over all num_experts logits first, then top-k of the probabilities, then the k kept probabilities are
    divided by their sum. Returns (indices [n, k], weights [n, k], probabilities [n, num_experts]).
    Ties: the reference calls torch.topk, which documents no tie order; none occur on real activations (the test
    reports the smallest gap between the 8th and 9th probability)."""
    probs = torch.softmax(x @ T[LAYER.format(i) + "mlp.gate.weight"].T, dim=-1)
    top, idx = torch.topk(probs, cfg["num_experts_per_tok"], dim=-1)
    return idx, top / top.sum(-1, keepdim=True), probs


def _mlp(T, p, x):
    return T[p + "down_proj.weight"] @ (F.silu(T[p + "gate_proj.weight"] @ x) * (T[p + "up_proj.weight"] @ x))


def moe_block(T, cfg, i, x):
    """x [n, hidden] (post_attention_layernorm output). Routed experts plus the shared expert, which every token
    takes, scaled by sigmoid(shared_expert_gate . x) (one scalar per token). Only the routed experts' tensors are
    read from T, so T may load them lazily."""
    p = LAYER.format(i) + "mlp."
    idx, w, _ = moe_route(T, cfg, i, x)
    ys = []
    for t in range(x.shape[0]):
        y = torch.zeros_like(x[t])
        for e, we in zip(idx[t].tolist(), w[t], strict=True):
            y = y + we * _mlp(T, f"{p}experts.{e}.", x[t])
        ys.append(y + torch.sigmoid(T[p + "shared_expert_gate.weight"] @ x[t]) * _mlp(T, p + "shared_expert.", x[t]))
    return torch.stack(ys)


# ---- layer, final norm, head -------------------------------------------------------------------------------------
def layer_forward(T, cfg, i, x, state=None, pos=0):
    """Pre-norm residual layer: h = x + mixer(norm(x)); y = h + moe(norm(h)). x [n, hidden] at positions pos ..;
    state as in the module docstring (None: empty). Returns (y, state)."""
    p, eps = LAYER.format(i), cfg["rms_norm_eps"]
    u = rms_norm(x, T[p + "input_layernorm.weight"], eps)
    if cfg["layer_types"][i] == "linear_attention":
        m, state = deltanet_forward(T, cfg, i, u, state)
    elif cfg["layer_types"][i] == "full_attention":
        m, state = gated_attention(T, cfg, i, u, pos, state)
    else:
        raise ValueError(f"layer {i}: unknown layer type {cfg['layer_types'][i]!r}")
    h = x + m
    return h + moe_block(T, cfg, i, rms_norm(h, T[p + "post_attention_layernorm.weight"], eps)), state


def final_norm(T, cfg, x):
    return rms_norm(x, T[FINAL_NORM], cfg["rms_norm_eps"])


def logits(T, cfg, x):
    """Untied head (tie_word_embeddings false): lm_head.weight is its own tensor, no bias."""
    return final_norm(T, cfg, x) @ T[HEAD].T


def state_bytes(cfg, itemsize=4):
    """Bytes of recurrent state: per linear_attention layer (S, conv), and per token per full_attention layer (K, V)."""
    kh, vh, dk, dv, _, _, conv_dim = deltanet_dims(cfg)
    s, c = vh * dk * dv * itemsize, conv_dim * (cfg["linear_conv_kernel_dim"] - 1) * itemsize
    n_lin = sum(t == "linear_attention" for t in cfg["layer_types"])
    n_att = len(cfg["layer_types"]) - n_lin
    return {"S": s, "conv": c, "per_linear_layer": s + c, "linear_layers": n_lin, "total_fixed": n_lin * (s + c),
            "kv_per_token_per_attention_layer": 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * itemsize,
            "attention_layers": n_att}


def seeded_inputs(T, embed_rows, cfg, n, seed, layers):
    """Real activations for single-layer tests: {"ids": n seeded token ids, layer i: the fp32 residual stream entering
    layer i} for each i in `layers`, computed with this module (embedding rows, then layers 0 .. max(layers) - 1).
    T: fp32 tensors by checkpoint name, emptied of a layer's tensors once it has run; embed_rows(ids) -> [n, hidden]."""
    ids = torch.randint(0, cfg["vocab_size"], (n,), generator=torch.Generator().manual_seed(seed)).tolist()
    out: dict = {"ids": torch.tensor(ids)}
    x = embed_rows(ids)
    for i in range(max(layers) + 1):
        if i in layers:
            out[i] = x.clone()
        if i < max(layers):
            x, _ = layer_forward(T, cfg, i, x)
            for k in [k for k in T if k.startswith(LAYER.format(i))]:
                del T[k]
    return out
