"""N35 stage 1b: tests/q35_blocks_ref.py against transformers' own qwen3_5_moe modules on real weights (KAT plan stage
1, gate a). CPU only, and no engine import, so any Python with torch, safetensors and transformers >= 5.2 (the first
release with the family) can run it:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 <python> -m pytest -q tests/test_q35_block_parity.py
Skipped when transformers has no qwen3_5_moe (the repository's pin, 4.56.2, has none) or the checkpoint
(KAT-Coder-V2.5-Dev in the model archive, ARCHIVE below) is absent.

The checkpoint is read as data only (json + safetensors, tensors by key). For each tested layer and dtype only that
layer's tensors are loaded, and of its 256 experts only the ones the router selects.

Four runs per layer: mine fp32, reference fp32, mine fp64, reference fp64. The reference casts to float32 inside the
delta rule, the norms and the softmaxes whatever the module dtype; ref_true_fp64 redirects those casts to float64, so
the fp64 reference is fp64 end to end and |ref32 - ref64| is the reference's own rounding error: the tolerance.
Peak RSS about 6.9 GiB [measured 2026-11-16, transformers 5.23.0].
"""
import contextlib
import gc
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open

import q35_blocks_ref as qb

ARCHIVE = Path("/models/carthage-archive/models")
MODEL_DIR = str(ARCHIVE / "KAT-Coder-V2.5-Dev")
N, SPLIT, SEED = 48, 20, 0  # tokens; prefill SPLIT of them, then single steps
LIN, ATT = 0, 3             # a DeltaNet layer and an attention layer
TOL_MULT = 4.0      # mine-fp32 may sit this many reference rounding errors from the fp64 reference
FP64_REL = 1e-10    # mine-fp64 against reference-fp64, relative to the block's largest output
DT = {"fp32": torch.float32, "fp64": torch.float64}


def _has_family():
    try:
        return importlib.util.find_spec("transformers.models.qwen3_5_moe") is not None
    except ImportError:  # no transformers at all
        return False


pytestmark = [
    pytest.mark.skipif(not _has_family(), reason="transformers has no qwen3_5_moe (needs >= 5.2)"),
    pytest.mark.skipif(not all((Path(MODEL_DIR) / f).is_file() for f in ("config.json", "model.safetensors.index.json")),
                       reason=f"{MODEL_DIR} absent"),
]


@pytest.fixture(scope="module", autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


class Weights(dict):
    """Tensors by checkpoint name, loaded on first use from the shard the index names, converted to one dtype."""

    def __init__(self, model_dir, dtype):
        super().__init__()
        self.dir, self.dtype, self.handles = model_dir, dtype, {}
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.where = json.load(f)["weight_map"]

    def handle(self, name):
        shard = self.where[name]
        if shard not in self.handles:
            self.handles[shard] = safe_open(os.path.join(self.dir, shard), "pt", device="cpu")
        return self.handles[shard]

    def __missing__(self, name):
        self[name] = t = self.handle(name).get_tensor(name).to(self.dtype)
        return t

    def rows(self, name, ids):
        s = self.handle(name).get_slice(name)
        return torch.cat([s[j:j + 1] for j in ids]).to(self.dtype)


def text_config():
    return json.loads((Path(MODEL_DIR) / "config.json").read_text())["text_config"]


# ---- the reference ------------------------------------------------------------------------------------------------
def _mq():
    return importlib.import_module("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")


class _Torch64:
    def __getattr__(self, name):
        return torch.float64 if name in ("float32", "float") else getattr(torch, name)


@contextlib.contextmanager
def ref_true_fp64(on):
    """Inside: the reference module's `torch.float32` / `torch.float` and Tensor.float() mean float64."""
    if not on:
        yield
        return
    mq = _mq()
    orig = mq.torch
    vars(mq)["torch"] = _Torch64()
    torch.Tensor.float = lambda self, *a, **k: self.double()
    try:
        yield
    finally:
        vars(mq)["torch"] = orig
        del torch.Tensor.float


def ref_config(cfg):
    c = importlib.import_module("transformers.models.qwen3_5_moe.configuration_qwen3_5_moe").Qwen3_5MoeTextConfig(**cfg)
    c._attn_implementation = "eager"       # the module's own eager_attention_forward
    c._experts_implementation = "eager"    # Qwen3_5MoeExperts.forward as written
    return c


def build_ref_layer(rc, W, i, hit):
    """Qwen3_5MoeDecoderLayer i with the checkpoint's tensors. The reference stores the experts stacked
    (gate_up_proj [E, 2I, H] = gate rows then up rows; down_proj [E, H, I]); only the experts in `hit` are filled, the
    others stay zero and unread (the test asserts the reference routes to the same experts). W's expert entries are
    re-pointed at the stacked storage so the experts exist once in memory."""
    mq, p = _mq(), qb.LAYER.format(i)
    layer = mq.Qwen3_5MoeDecoderLayer(rc, i).eval()
    E, I, H = rc.num_experts, rc.moe_intermediate_size, rc.hidden_size
    # numpy's zeros are calloc'ed: the unrouted experts' pages are never touched, so they cost no RAM
    npd = np.float32 if W.dtype == torch.float32 else np.float64
    gu, dn = torch.from_numpy(np.zeros((E, 2 * I, H), npd)), torch.from_numpy(np.zeros((E, H, I), npd))
    for e in sorted(hit):
        gu[e, :I], gu[e, I:], dn[e] = W[f"{p}mlp.experts.{e}.gate_proj.weight"], W[f"{p}mlp.experts.{e}.up_proj.weight"], W[f"{p}mlp.experts.{e}.down_proj.weight"]
        W[f"{p}mlp.experts.{e}.gate_proj.weight"], W[f"{p}mlp.experts.{e}.up_proj.weight"], W[f"{p}mlp.experts.{e}.down_proj.weight"] = gu[e, :I], gu[e, I:], dn[e]
    layer.mlp.experts.gate_up_proj = torch.nn.Parameter(gu, requires_grad=False)
    layer.mlp.experts.down_proj = torch.nn.Parameter(dn, requires_grad=False)
    own = {n: W[p + n] for n in layer.state_dict() if not n.startswith("mlp.experts.")}
    for n, par in layer.named_parameters():
        if n in own:
            assert par.shape == own[n].shape, (n, par.shape, own[n].shape)
            par.data = own[n]  # shares W's tensor: one copy
    unused = sorted(k[len(p):] for k in W.where if k.startswith(p) and ".experts." not in k and k[len(p):] not in own)
    assert not unused, f"layer {i}: checkpoint tensors the reference layer has no parameter for: {unused}"
    assert {n for n, _ in layer.named_parameters()} == set(own) | {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    return layer.to(W.dtype)


def ref_positions(rot, a, b, like):
    return rot(like, torch.arange(a, b).view(1, 1, -1).expand(3, 1, -1))


def causal_mask(n, total, dtype):
    m = torch.zeros(n, total, dtype=dtype)
    m.masked_fill_(torch.arange(total)[None, :] > (total - n + torch.arange(n))[:, None], float("-inf"))
    return m[None, None]


def run_case(cfg, i, name, x32):
    """Everything for one (layer, dtype): returns small tensors only."""
    dtype, f64 = DT[name], name == "fp64"
    kind, p, eps = cfg["layer_types"][i], qb.LAYER.format(i), cfg["rms_norm_eps"]
    W, x, out = Weights(MODEL_DIR, dtype), x32.to(dtype), {}
    n = x.shape[0]
    # mine: the whole layer in one pass, and its pieces
    u = qb.rms_norm(x, W[p + "input_layernorm.weight"], eps)
    if kind == "linear_attention":
        mix, st = qb.deltanet_forward(W, cfg, i, u)
    else:
        mix, st = qb.gated_attention(W, cfg, i, u, 0)
    h = x + mix
    u2 = qb.rms_norm(h, W[p + "post_attention_layernorm.weight"], eps)
    idx, wts, probs = qb.moe_route(W, cfg, i, u2)
    out.update({"mine_norm1": u, "mine_mixer": mix, "mine_norm2": u2, "mine_moe": qb.moe_block(W, cfg, i, u2),
                "mine_route_idx": idx, "mine_route_w": wts})
    out["mine_layer"], st_full = qb.layer_forward(W, cfg, i, x)
    srt = probs.sort(dim=-1, descending=True).values
    k = cfg["num_experts_per_tok"]
    out["route_min_gap_8_9"] = float((srt[:, k - 1] - srt[:, k]).min())
    out["route_exact_ties"] = int((srt[:, :-1] == srt[:, 1:])[:, :k].sum())
    # mine: prefill SPLIT tokens, then one token at a time from the returned state
    ya, st2 = qb.layer_forward(W, cfg, i, x[:SPLIT])
    ys = [ya]
    for t in range(SPLIT, n):
        y, st2 = qb.layer_forward(W, cfg, i, x[t:t + 1], st2, pos=t)
        ys.append(y)
    out["mine_layer_split"] = torch.cat(ys)
    hit = set(idx.flatten().tolist()) | set(qb.moe_route(W, cfg, i, qb.rms_norm(
        x[:SPLIT] + (qb.deltanet_forward(W, cfg, i, u[:SPLIT])[0] if kind == "linear_attention" else qb.gated_attention(W, cfg, i, u[:SPLIT], 0)[0]),
        W[p + "post_attention_layernorm.weight"], eps))[0].flatten().tolist())
    out["experts_hit"] = len(hit)
    if kind == "linear_attention":
        out["mine_S"], out["mine_conv"] = st_full
        out["split_state_equal"] = bool(torch.equal(st2[0], st_full[0]) and torch.equal(st2[1], st_full[1]))
    else:
        out["mine_K"], out["mine_V"] = st_full
        out["mine_K_split"], out["mine_V_split"] = st2
    # the reference
    from transformers.cache_utils import DynamicCache
    mq = _mq()
    with ref_true_fp64(f64):
        rc = ref_config(cfg)
        layer, rot = build_ref_layer(rc, W, i, hit), mq.Qwen3_5MoeTextRotaryEmbedding(rc)
        out["ref_norm1"] = layer.input_layernorm(x[None])[0]
        pe = ref_positions(rot, 0, n, x[None])
        if kind == "linear_attention":
            out["ref_mixer"] = layer.linear_attn(hidden_states=u[None], cache_params=None, attention_mask=None)[0]
            amask = None
        else:
            amask = causal_mask(n, n, dtype)
            out["ref_mixer"] = layer.self_attn(hidden_states=u[None], position_embeddings=pe, attention_mask=amask, past_key_values=None)[0][0]
            out["ref_rope_cos"], out["mine_rope_cos"] = pe[0][0], torch.cat(2 * [qb.rope_cos_sin(cfg, torch.arange(n), dtype)[0]], -1)
        out["ref_norm2"] = layer.post_attention_layernorm(h[None])[0]
        _, rw, ri = layer.mlp.gate(u2)
        out["ref_route_idx"], out["ref_route_w"] = ri, rw
        out["ref_moe"] = layer.mlp(u2[None])[0]
        out["ref_layer"] = layer(x[None], position_embeddings=pe, attention_mask=amask, past_key_values=None)[0]
        # the reference's own cache path: prefill SPLIT, then single tokens (its per-token recurrent kernel)
        cache = DynamicCache(config=rc)
        ys = [layer(x[None, :SPLIT], position_embeddings=ref_positions(rot, 0, SPLIT, x[None]),
                    attention_mask=None if amask is None else causal_mask(SPLIT, SPLIT, dtype), past_key_values=cache)[0]]
        for t in range(SPLIT, n):
            ys.append(layer(x[None, t:t + 1], position_embeddings=ref_positions(rot, t, t + 1, x[None]), attention_mask=None, past_key_values=cache)[0])
        out["ref_layer_split"] = torch.cat(ys)
        if kind == "linear_attention":
            cl = cache.layers[i]
            out["ref_S"], out["ref_conv"] = cl.recurrent_states[0][0].clone(), cl.conv_states[0][0].clone()
            out["ref_conv_cols"] = cl.conv_states[0].shape[-1]
        else:
            out["ref_K"], out["ref_V"] = cache.layers[i].keys[0].clone(), cache.layers[i].values[0].clone()
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in out.items()}
    W.handles.clear()
    W.clear()
    del layer, W
    gc.collect()
    return out


def build_inputs(cfg):
    """Real activations of the residual stream entering layers LIN and ATT for N seeded token ids (q35_blocks_ref
    itself, fp32): not text."""
    W = Weights(MODEL_DIR, torch.float32)
    r = qb.seeded_inputs(W, lambda ids: W.rows(qb.EMBED, ids), cfg, N, SEED, (LIN, ATT))
    W.handles.clear()
    gc.collect()
    return {"ids": r["ids"], "lin": r[LIN], "att": r[ATT]}


@pytest.fixture(scope="module")
def cfg():
    return text_config()


@pytest.fixture(scope="module")
def runs(cfg):
    assert cfg["layer_types"][LIN] == "linear_attention" and cfg["layer_types"][ATT] == "full_attention"
    inp = build_inputs(cfg)
    r = {}
    for which, i in (("lin", LIN), ("att", ATT)):
        for name in ("fp32", "fp64"):
            r[which, name] = run_case(cfg, i, name, inp[which])
    return r


def md(a, b):
    return float((a.double() - b.double()).abs().max())


NUMBERS = {}


def check(runs, which, block, mine=None, ref=None):
    """mine-fp64 == ref-fp64 to rounding of fp64; mine-fp32 within TOL_MULT reference rounding errors of ref-fp64."""
    mine, ref = mine or "mine_" + block, ref or "ref_" + block
    a32, a64 = runs[which, "fp32"], runs[which, "fp64"]
    scale = float(a64[ref].abs().max())
    row = {"max_abs_ref": scale,
           "fp32_mine_vs_ref32": md(a32[mine], a32[ref]), "fp64_mine_vs_ref64": md(a64[mine], a64[ref]),
           "ref32_vs_ref64": md(a32[ref], a64[ref]), "mine32_vs_ref64": md(a32[mine], a64[ref])}
    row["rel_fp32_mine_vs_ref32"] = row["fp32_mine_vs_ref32"] / scale
    row["rel_fp64_mine_vs_ref64"] = row["fp64_mine_vs_ref64"] / scale
    row["rel_ref32_vs_ref64"] = row["ref32_vs_ref64"] / scale
    row["tolerance_abs"] = TOL_MULT * row["ref32_vs_ref64"]
    NUMBERS[f"{which}/{block if mine == 'mine_' + block else mine + '~' + ref}"] = row
    assert row["rel_fp64_mine_vs_ref64"] <= FP64_REL, row
    assert row["mine32_vs_ref64"] <= row["tolerance_abs"], row
    assert row["fp32_mine_vs_ref32"] <= (TOL_MULT + 1) * row["ref32_vs_ref64"], row
    return row


@pytest.mark.parametrize("which", ["lin", "att"])
@pytest.mark.parametrize("block", ["norm1", "norm2", "mixer", "moe", "layer"])
def test_block(runs, which, block):
    check(runs, which, block)


@pytest.mark.parametrize("which", ["lin", "att"])
@pytest.mark.parametrize("name", ["fp32", "fp64"])
def test_routing_identical(runs, which, name):
    """Same experts in the same order as the reference's router, no exact ties, and fp32 picks what fp64 picks."""
    r = runs[which, name]
    assert torch.equal(r["mine_route_idx"], r["ref_route_idx"])
    assert r["route_exact_ties"] == 0
    assert torch.equal(r["mine_route_idx"].sort(-1).values, runs[which, "fp64"]["mine_route_idx"].sort(-1).values)
    NUMBERS[f"{which}/route_{name}"] = {"weights_max_abs_diff": md(r["mine_route_w"], r["ref_route_w"]),
                                         "min_gap_prob_8th_9th": r["route_min_gap_8_9"], "experts_hit": r["experts_hit"]}
    assert md(r["mine_route_w"], r["ref_route_w"]) <= (1e-6 if name == "fp32" else 1e-14)


def test_recurrence_equals_full_sequence(runs):
    """(i) token by token (mine) against the reference's chunked full-sequence kernel: the mixer rows of test_block,
    plus the reference's own per-token kernel (cache path) against its chunked pass."""
    check(runs, "lin", "mixer")
    for name in ("fp32", "fp64"):
        r = runs["lin", name]
        NUMBERS[f"lin/ref_chunked_vs_ref_per_token_{name}"] = {"max_abs": md(r["ref_layer"], r["ref_layer_split"]),
                                                               "max_abs_ref": float(r["ref_layer"].abs().max())}
    assert md(runs["lin", "fp64"]["ref_layer"], runs["lin", "fp64"]["ref_layer_split"]) <= FP64_REL * float(runs["lin", "fp64"]["ref_layer"].abs().max())


@pytest.mark.parametrize("which", ["lin", "att"])
def test_prefill_then_step(runs, which):
    """(ii) prefill SPLIT tokens then step the rest from the returned state == one pass over all N: mine against
    itself, mine against the reference's cache path, and the final states against the reference's cache."""
    check(runs, which, "layer_split")
    check(runs, which, "layer", mine="mine_layer_split", ref="ref_layer")
    for name in ("fp32", "fp64"):
        r = runs[which, name]
        NUMBERS[f"{which}/mine_split_vs_mine_one_pass_{name}"] = {"max_abs": md(r["mine_layer_split"], r["mine_layer"])}
    if which == "lin":
        r32, r64 = runs[which, "fp32"], runs[which, "fp64"]
        # The mixer is the same per-token code either way, so its state is bit-equal. The layer output is not:
        # the norms and the MoE router run on [1, hidden] or [n, hidden] and torch rounds the two differently.
        assert r32["split_state_equal"] and r64["split_state_equal"]
        assert md(r32["mine_layer_split"], r32["mine_layer"]) <= TOL_MULT * NUMBERS[f"{which}/layer"]["ref32_vs_ref64"]
        assert r32["ref_conv_cols"] == 4                                          # the reference keeps `kernel` columns
        for k, mine, ref in (("state_S", "mine_S", "ref_S"),):
            check(runs, which, k, mine=mine, ref=ref)
        for name in ("fp32", "fp64"):                                             # conv buffer: pre-activation qkv rows
            r = runs[which, name]
            d = md(r["mine_conv"], r["ref_conv"][:, 1:])
            NUMBERS[f"{which}/state_conv_{name}"] = {"max_abs": d, "max_abs_ref": float(r["ref_conv"].abs().max())}
            assert d <= (1e-4 if name == "fp32" else 1e-12) * float(r["ref_conv"].abs().max())
    else:
        for k in ("K", "V"):
            check(runs, which, "state_" + k, mine="mine_" + k, ref="ref_" + k)
            check(runs, which, "state_" + k + "_split", mine=f"mine_{k}_split", ref="ref_" + k)
        assert md(runs[which, "fp32"]["mine_layer_split"], runs[which, "fp32"]["mine_layer"]) <= TOL_MULT * NUMBERS[f"{which}/layer"]["ref32_vs_ref64"]


def test_rope_is_plain_1d(runs, cfg):
    """Text-only: the reference's cos table is cat(c, c) with c = cos(pos * theta^(-2j/64)), j < 32, bit-equal in fp32."""
    r = runs["att", "fp32"]
    assert r["ref_rope_cos"].shape[-1] == int(cfg["head_dim"] * cfg["rope_parameters"]["partial_rotary_factor"]) == 64
    assert torch.equal(r["ref_rope_cos"], r["mine_rope_cos"])
    assert md(runs["att", "fp64"]["ref_rope_cos"], runs["att", "fp64"]["mine_rope_cos"]) == 0.0


def test_final_norm(cfg):
    W, mq = Weights(MODEL_DIR, torch.float32), _mq()
    x = torch.randn(N, cfg["hidden_size"], generator=torch.Generator().manual_seed(SEED)) * 3.0
    ref = mq.Qwen3_5MoeRMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
    ref.weight.data = W[qb.FINAL_NORM]
    assert md(qb.final_norm(W, cfg, x), ref(x)) <= 4e-6 * float(ref(x).abs().max())


def test_state_bytes(cfg):
    b = qb.state_bytes(cfg)
    S, conv = qb.deltanet_init_state(cfg)
    assert (b["S"], b["conv"]) == (S.numel() * 4, conv.numel() * 4) == (2097152, 98304)
    assert b["linear_layers"] == 30 and b["attention_layers"] == 10 and b["total_fixed"] == 65863680
    NUMBERS["state_bytes_fp32"] = b
