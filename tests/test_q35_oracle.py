"""N35 stage 1c: the qwen3_5_moe float oracle (runtime.engine.FloatOracle and the shared blocks it runs on) against the
independent reference tests/q35_blocks_ref.py, which tests/test_q35_block_parity.py checks against transformers.
CPU math only (the module import still loads the engine's CUDA extension: run under tools/measuring_lock.py); no
transformers. Reads the checkpoint's json and safetensors, nothing else.

The checkpoint is KAT-Coder-V2.5-Dev in the model archive (ARCHIVE below, as the tokenizer tests); the tests that
need it skip when it is absent, the config and guard tests run on synthetic configs.

Tolerance (q35_blocks_ref's parity rule, derived there): fp64 against fp64 to 1e-10 of the block's largest output; the
fp32 result within C x 2^-24 x S of the fp64 reference, S = max(layer input, the fp64 reference output). The head's
logits have no fp64 reference (it does not fit the RAM limit) and keep the earlier relative check, said at that
line. Bit equality where the code path is the same (norm, RoPE, routing). Peak RSS about 6.6 GiB [measured 2026-11-16]."""
import copy
import dataclasses
import gc
import json
import os
from pathlib import Path

import pytest
import torch

import q35_blocks_ref as qb
import runtime.engine as E

ARCHIVE = Path("/models/carthage-archive/models")
MODEL_DIR = str(ARCHIVE / "KAT-Coder-V2.5-Dev")
FP64_REL = qb.FP64_REL
DT = {"fp32": torch.float32, "fp64": torch.float64}
N_TOKENS, SEED, LIN, ATT = 48, 0, 0, 3  # 48 seeded tokens; layer 0 is a DeltaNet layer, layer 3 the first attention
N_STACK, N_PRE, N_STEP = 4, 8, 5  # layers 0-3 (three DeltaNet + one attention); prefill 8 tokens, then 5 steps
NUMBERS = {}  # the measured rows, shown in an assertion's message

needs_model = pytest.mark.skipif(not all((Path(MODEL_DIR) / f).is_file() for f in ("config.json", "model.safetensors.index.json")),
                                 reason=f"{MODEL_DIR} absent")


@pytest.fixture(scope="module", autouse=True)
def _no_grad():
    with torch.no_grad():
        yield
    if os.environ.get("Q35_NUMBERS"):  # the measured rows, for a report
        Path(os.environ["Q35_NUMBERS"]).write_text(json.dumps(NUMBERS, indent=1) + "\n")


def md(a, b):
    return float((a.double() - b.double()).abs().max())


class LazyT(dict):
    """The reference's tensor mapping (the checkpoint's own names, working dtype) over the oracle's reader."""

    def __init__(self, ckpt, dtype):
        super().__init__()
        self.ckpt, self.dtype = ckpt, dtype

    def __missing__(self, name):
        self[name] = t = self.ckpt.get(E.canonical_name(name)).to(self.dtype)
        return t


class RefT(LazyT):
    """LazyT whose experts stay in the stored dtype (shared by both precisions) and are cast at each use, so both
    precisions fit in RAM."""

    def __init__(self, ckpt, dtype, stored):
        super().__init__(ckpt, dtype)
        self.stored = stored

    def __getitem__(self, name):
        if ".experts." in name:
            if name not in self.stored:
                self.stored[name] = self.ckpt.get(E.canonical_name(name))
            return self.stored[name].to(self.dtype)
        return super().__getitem__(name)


@pytest.fixture(scope="module")
def raw():
    return json.loads((Path(MODEL_DIR) / "config.json").read_text())["text_config"]


@pytest.fixture(scope="module")
def inputs(raw):
    """Real activations: the residual stream entering layers LIN and ATT for N_TOKENS seeded token ids (the reference,
    fp32)."""
    ckpt = E.FloatCheckpoint(MODEL_DIR)
    r = qb.seeded_inputs(LazyT(ckpt, torch.float32),
                         lambda ids: ckpt.get("model.embed_tokens.weight", rows=ids).float(), raw, N_TOKENS, SEED, (LIN, ATT))
    gc.collect()
    return {"ids": r["ids"], "lin": r[LIN], "att": r[ATT]}


@pytest.fixture(scope="module")
def layer_runs(raw, inputs):
    """Layers 0 (DeltaNet) and 3 (gated attention): the oracle's layer and the reference's layer_forward on the same input,
    in fp32 and fp64; plus the pieces whose code path is the same."""
    r = {}
    for which, i in (("lin", LIN), ("att", ATT)):
        stored = {}
        for name, dt in DT.items():
            eng = E.FloatOracle(MODEL_DIR, dtype=dt, max_len=64)
            x = inputs[which].to(dt)
            T = RefT(eng.ckpt, dt, stored)
            mine = eng.layer(i, x, 0)
            ref, state = qb.layer_forward(T, raw, i, x)
            d = {"mine": mine, "ref": ref, "eng": eng if name == "fp32" else None, "T": T if name == "fp32" else None}
            a, b = (eng.dn_S[i], eng.dn_conv[i]) if which == "lin" else (eng.k_cache[i], eng.v_cache[i])
            assert a is not None and b is not None
            if which == "lin":
                d.update(mine_S=a.clone(), ref_S=state[0], mine_conv=b.clone(), ref_conv=state[1])
            else:
                n = x.shape[0]
                d.update(mine_K=a[:, :n].clone(), ref_K=state[0], mine_V=b[:, :n].clone(), ref_V=state[1])
            r[which, name] = d
            del eng, T
            gc.collect()
    return r


def check(runs, raw, x, which, key):
    """The shared rule; S = max(the layer's input x, this row's fp64 reference)."""
    a32, a64 = runs[which, "fp32"], runs[which, "fp64"]
    mine, ref = "mine" + key, "ref" + key
    scale = float(a64[ref].abs().max())
    row = {"max_abs_ref": scale, "mine64_vs_ref64": md(a64[mine], a64[ref]), "ref32_vs_ref64": md(a32[ref], a64[ref]),
           "mine32_vs_ref64": md(a32[mine], a64[ref]), "mine32_vs_ref32": md(a32[mine], a32[ref])}
    row["tolerance_abs"] = qb.fp32_bound(raw, x, a64[ref])
    row["mine32_over_bound"] = row["mine32_vs_ref64"] / row["tolerance_abs"]
    NUMBERS[f"{which}/layer{key}"] = row
    assert row["mine64_vs_ref64"] <= FP64_REL * scale, row
    assert row["mine32_vs_ref64"] <= row["tolerance_abs"], row
    return row


# ---- config detection (no weights) -------------------------------------------------------------------------------
@needs_model
def test_config_accepts_kat(raw):
    cfg = E.ModelConfig.from_dir(MODEL_DIR)
    types_ = raw["layer_types"]
    assert cfg.model_type == "qwen3_5_moe" and cfg.layers == 40 and cfg.hidden == 2048 and cfg.vocab == 248320
    assert cfg.deltanet_layers == tuple(t == "linear_attention" for t in types_) and sum(cfg.deltanet_layers) == 30
    assert [i for i, d in enumerate(cfg.deltanet_layers) if not d] == list(range(3, 40, 4))
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim) == (16, 2, 256, 64)
    assert cfg.rope_theta == 1e7 and cfg.eps == 1e-6                      # nested: the top-level default would be 1e4
    assert cfg.norm_offset and cfg.qk_head_norm and cfg.attn_gate and not cfg.tie_embeddings
    assert (cfg.num_experts, cfg.experts_per_tok, cfg.intermediate) == (256, 8, 512)
    assert cfg.norm_topk_prob and cfg.shared_expert and all(cfg.moe_layers) and not any(cfg.mamba_layers)
    assert (cfg.dn_key_heads, cfg.dn_value_heads, cfg.dn_key_dim, cfg.dn_value_dim, cfg.dn_conv) == (16, 32, 128, 128, 4)
    assert cfg.eos_token_ids == (248046, 248044)                          # generation_config.json; config.json has one
    assert not cfg.standard and not any(cfg.windows)


# a small config.json of the family's shape (KAT-Coder-V2.5-Dev's keys, reduced sizes): 3 DeltaNet layers + 1 attention
Q35_CONFIG = {
    "model_type": "qwen3_5_moe", "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen3_5_moe_text", "hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "attn_output_gate": True, "eos_token_id": 5, "bos_token_id": 5, "partial_rotary_factor": 0.25,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_value_head_dim": 8, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
        "mtp_num_hidden_layers": 0, "num_experts": 8, "num_experts_per_tok": 2,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25,
                            "rope_theta": 10000000, "rope_type": "default"}}}


def _write(tmp_path, cfg, gen=None):
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    if gen is not None:
        (tmp_path / "generation_config.json").write_text(json.dumps(gen))
    return str(tmp_path)


def test_config_rejects_an_unknown_family(tmp_path):
    with pytest.raises(ValueError, match="unsupported architecture"):
        E.ModelConfig.from_dir(_write(tmp_path, {"model_type": "qwen9_delta", "hidden_size": 8}))
    assert "qwen3_5_moe" in E.SUPPORTED_ARCHS and "qwen3_5_moe" in E.DEFAULT_RMS_EPS


def test_config_accepts_the_family_shape(tmp_path):
    """The nested keys are the ones read (the top-level defaults would be rope_theta 1e4 and all of a head rotated);
    eos comes from generation_config.json when it has one."""
    cfg = E.ModelConfig.from_dir(_write(tmp_path, Q35_CONFIG, {"eos_token_id": [7, 5]}))
    assert cfg.deltanet_layers == (True, True, True, False) and cfg.eos_token_ids == (7, 5)
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim, cfg.rope_theta) == (4, 2, 16, 4, 1e7)
    assert (cfg.num_experts, cfg.experts_per_tok, cfg.intermediate) == (8, 2, 32)
    assert (cfg.dn_key_heads, cfg.dn_value_heads, cfg.dn_key_dim, cfg.dn_value_dim, cfg.dn_conv) == (2, 4, 8, 8, 4)
    assert cfg.norm_offset and cfg.qk_head_norm and cfg.attn_gate and cfg.norm_topk_prob and cfg.shared_expert
    assert all(cfg.moe_layers) and not cfg.tie_embeddings and not cfg.standard and not any(cfg.windows)
    with pytest.raises(ValueError, match="text_config"):
        E.ModelConfig.from_dir(_write(tmp_path, {"model_type": "qwen3_5_moe"}))


@pytest.mark.parametrize("edit,msg", [
    (lambda t: t["rope_parameters"].update(rope_type="yarn"), "rope_type"),
    (lambda t: t.pop("rope_parameters"), "rope_theta"),
    (lambda t: t["rope_parameters"].update(partial_rotary_factor=0.5), "differs"),
    (lambda t: t["layer_types"].__setitem__(1, "sliding_attention"), "layer_types"),
    (lambda t: t["layer_types"].pop(), "layer_types"),
    (lambda t: t.update(mtp_num_hidden_layers=1), "multi-token"),
    (lambda t: t.update(head_dim=18), "even integer"),
    (lambda t: t.update(linear_num_value_heads=3), "multiple of key heads"),
    (lambda t: t.update(hidden_act="gelu"), "hidden_act"),
    (lambda t: t.update(num_experts_per_tok=9), r"num_experts_per_tok 9 is outside 1 \.\. num_experts 8"),
    (lambda t: t.update(num_experts_per_tok=0), "num_experts_per_tok 0"),
    (lambda t: t.update(num_key_value_heads=3), "num_attention_heads 4 is not a multiple of num_key_value_heads 3"),
    (lambda t: t.update(linear_conv_kernel_dim=1), "linear_conv_kernel_dim 1 is below 2"),
])
def test_config_refuses_what_is_not_implemented(tmp_path, edit, msg):
    c = copy.deepcopy(Q35_CONFIG)
    edit(c["text_config"])
    with pytest.raises(ValueError, match=msg):
        E.ModelConfig.from_dir(_write(tmp_path, c))


@pytest.mark.parametrize("key", ["hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads", "head_dim",
                                 "num_experts", "num_experts_per_tok", "moe_intermediate_size", "linear_num_key_heads",
                                 "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                                 "linear_conv_kernel_dim"])
def test_config_names_a_missing_key(tmp_path, key):
    c = copy.deepcopy(Q35_CONFIG)
    del c["text_config"][key]
    with pytest.raises(ValueError, match=f"text_config lacks .*'{key}'"):
        E.ModelConfig.from_dir(_write(tmp_path, c))


def test_the_quantised_engine_refuses_deltanet_layers(tmp_path, monkeypatch):
    """No quantised DeltaNet mixer yet: CarthageEngine stops before loading anything rather than run it as attention."""
    cfg = E.ModelConfig.from_dir(_write(tmp_path, Q35_CONFIG))
    monkeypatch.setattr(E.ModelConfig, "resolve", classmethod(lambda cls, path: cfg))
    with pytest.raises(NotImplementedError, match="FloatOracle only"):
        E.CarthageEngine(str(tmp_path), device="cpu")


def test_canonical_names():
    assert E.canonical_name("model.language_model.layers.3.self_attn.q_proj.weight") == "model.layers.3.self_attn.q_proj.weight"
    assert E.canonical_name("lm_head.weight") == "lm_head.weight"
    assert E.canonical_name("model.layers.0.mlp.gate.weight") == "model.layers.0.mlp.gate.weight"


# ---- the ported layer against q35_blocks ---------------------------------------------------------------------------
@needs_model
@pytest.mark.parametrize("which", ["lin", "att"])
def test_layer_equals_q35_blocks(layer_runs, raw, inputs, which):
    check(layer_runs, raw, inputs[which], which, "")


@needs_model
def test_layer_state_equals_q35_blocks(layer_runs, raw, inputs):
    check(layer_runs, raw, inputs["lin"], "lin", "_S")
    check(layer_runs, raw, inputs["att"], "att", "_K")
    check(layer_runs, raw, inputs["att"], "att", "_V")
    for name in DT:
        r = layer_runs["lin", name]
        d = md(r["mine_conv"], r["ref_conv"])
        NUMBERS[f"lin/conv_{name}"] = {"max_abs": d, "max_abs_ref": float(r["ref_conv"].abs().max())}
        assert d <= (1e-4 if name == "fp32" else 1e-12) * float(r["ref_conv"].abs().max())  # stage1b's bound
    eng = layer_runs["lin", "fp32"]["eng"]
    per_layer = sum(t.numel() * t.element_size() for t in (eng.dn_S[0], eng.dn_conv[0]))
    assert per_layer == qb.state_bytes(eng.cfg.raw)["per_linear_layer"] == 2_195_456
    assert [k is None for k in eng.k_cache] == list(eng.cfg.deltanet_layers)  # KV only where there is attention


@needs_model
def test_shared_blocks_are_bit_equal_where_the_path_is_the_same(layer_runs, raw, inputs):
    """fp32: the block norm (1 + w folded), the partial RoPE tables and rotation, the router's choice and weights."""
    eng, T = layer_runs["att", "fp32"]["eng"], layer_runs["att", "fp32"]["T"]
    x, cfg, p = inputs["att"], eng.cfg, qb.LAYER.format(3)
    h = E.rms_norm_ref(x, eng._t(3, "input_layernorm.weight", gain=True), cfg.eps)
    assert torch.equal(h, qb.rms_norm(x, T[p + "input_layernorm.weight"], raw["rms_norm_eps"]))
    n = x.shape[0]
    cos, sin = qb.rope_cos_sin(raw, torch.arange(5, 5 + n), torch.float32)
    assert eng.rope_cos.shape == (eng.max_len, 64)
    assert torch.equal(eng.rope_cos[5:5 + n, :32], cos) and torch.equal(eng.rope_sin[5:5 + n, 32:], sin)
    q = x.view(n, 8, 256)
    assert torch.equal(E.rope_rotate(q, eng.rope_cos[5:5 + n], eng.rope_sin[5:5 + n]), qb.apply_rope(q, cos, sin))
    idx, w = E.moe_route_ref(h, eng._t(3, "mlp.gate.weight"), cfg.experts_per_tok, cfg.norm_topk_prob)
    ridx, rw, probs = qb.moe_route(T, raw, 3, h)
    assert torch.equal(idx, ridx) and torch.equal(w, rw)
    top9 = probs.topk(9, -1).values
    NUMBERS["att/route"] = {"min_gap_prob_8th_9th": float((top9[:, 7] - top9[:, 8]).min()), "experts_hit": int(idx.unique().numel())}
    assert NUMBERS["att/route"]["min_gap_prob_8th_9th"] > 0  # no tie: torch.topk and the kernel's first-index rule agree


@needs_model
@pytest.mark.parametrize("field,value", [("norm_offset", False), ("norm_topk_prob", False), ("attn_gate", False), ("rotary_dim", 0)])
def test_a_wrong_attribute_is_caught(layer_runs, raw, inputs, field, value):
    """The silent failure modes of reusing the existing defaults: each one moves layer 3 beyond the tolerance."""
    good = layer_runs["att", "fp32"]["eng"]
    eng = E.FloatOracle(MODEL_DIR, max_len=64)
    eng.cfg = dataclasses.replace(eng.cfg, **{field: value})
    eng._kept = good._kept  # the same stored weights (read only)
    if field == "rotary_dim":
        eng.rope_cos, eng.rope_sin = E.rope_tables(eng.cfg, eng.cfg.rope_theta, None, 64, "cpu", torch.float32)
    if field == "attn_gate":  # without the split, q_proj's rows would be read as 32 heads
        with pytest.raises(RuntimeError):
            eng.layer(3, inputs["att"], 0)
        return
    bad = md(eng.layer(3, inputs["att"], 0), layer_runs["att", "fp64"]["ref"])
    ref = layer_runs["att", "fp64"]["ref"]
    assert bad > 10 * qb.fp32_bound(raw, inputs["att"], ref), bad  # ten times what the rule accepts


# ---- prefill / step / snapshot on layers 0-3 + the head ------------------------------------------------------------
@pytest.fixture(scope="module")
def stack(layer_runs, inputs):
    """fp32 and fp64 one pass over N_PRE + N_STEP tokens through layers 0-3, final norm and head (fp32 only: the fp64
    head does not fit the RAM limit, so the fp64 reference is the residual stream after layer 3)."""
    for k in list(layer_runs):
        layer_runs[k]["eng"] = layer_runs[k]["T"] = None
    gc.collect()
    ids = inputs["ids"][:N_PRE + N_STEP].tolist()
    e64 = E.FloatOracle(MODEL_DIR, dtype=torch.float64, max_len=32, n_layers=N_STACK, ram_budget_mb=600)
    x = e64.ckpt.get("model.embed_tokens.weight", rows=ids).to(torch.float64)
    scale = float(x.abs().max())
    for li in range(N_STACK):
        x = e64.layer(li, x, 0)
        scale = max(scale, float(x.abs().max()))  # S of the rule, over every layer boundary of the stack
    kept64 = len(e64._kept)
    del e64
    gc.collect()
    eng = E.FloatOracle(MODEL_DIR, max_len=32, n_layers=N_STACK)
    eng._capture_hidden = cap = []
    full = eng.forward(ids)
    one = cap[-1]
    del cap[:]
    last = eng.prefill(ids[:N_PRE])
    hid, steps = [cap[-1]], [last]
    for t in ids[N_PRE:]:
        del cap[:]
        steps.append(eng.decode(t))
        hid.append(cap[-1])
    eng._capture_hidden = None
    return {"eng": eng, "ids": ids, "full": full, "one32": one, "one64": x, "split32": torch.cat(hid), "steps": torch.stack(steps),
            "kept64": kept64, "scale64": scale}


@needs_model
def test_prefill_then_step_equals_one_pass(stack, raw):
    s = stack
    assert s["eng"].seq_len == N_PRE + N_STEP and s["eng"].tokens == s["ids"]
    row = {"max_abs_ref": float(s["one64"].abs().max()), "one32_vs_one64": md(s["one32"], s["one64"]),
           "split32_vs_one64": md(s["split32"], s["one64"]), "split32_vs_one32": md(s["split32"], s["one32"])}
    # The shared rule once per layer: N_STACK layers each add at most C x 2^-24 x S, S the largest |element| at any
    # layer boundary of the fp64 pass (a later layer amplifying an earlier one's rounding is not modelled).
    row["tolerance_abs"] = N_STACK * qb.fp32_rule_c(raw) * qb.U32 * s["scale64"]
    row["split32_over_bound"], row["one32_over_bound"] = row["split32_vs_one64"] / row["tolerance_abs"], row["one32_vs_one64"] / row["tolerance_abs"]
    logits_one = s["full"][N_PRE - 1:]
    row["logits_max_abs"], row["logits_split_vs_one"] = float(logits_one.abs().max()), md(s["steps"], logits_one)
    NUMBERS["stack/prefill_then_step"] = row
    assert row["split32_vs_one64"] <= row["tolerance_abs"], row                 # the residual stream after layer 3
    assert torch.equal(s["steps"].argmax(-1), logits_one.argmax(-1))
    assert row["one32_vs_one64"] <= row["tolerance_abs"], row
    # The logits have no fp64 reference (the fp64 head does not fit the RAM limit), so the scale-relative rule has
    # nothing to measure against: this line keeps what it had, 10 x the stream's fp32 error (4 x |one32 - one64|,
    # relative) at the logits' scale.
    assert row["logits_split_vs_one"] <= 4.0 * row["one32_vs_one64"] / row["max_abs_ref"] * row["logits_max_abs"] * 10, row
    assert s["kept64"] < N_STACK + 1  # the RAM budget dropped earlier layers; the result above did not move


@needs_model
def test_snapshot_restore_repeats_the_same_tokens(stack):
    eng, ids = stack["eng"], stack["ids"]
    eng.prefill(ids[:N_PRE])
    snap = E.snapshot_state(eng)
    a = [eng.decode(t) for t in ids[N_PRE:]]
    after = E.snapshot_state(eng)
    assert any(not torch.equal(x, y) for x, y in zip(after["S"], snap["S"], strict=True) if x is not None)  # the state did move
    E.restore_state(eng, snap)
    assert eng.seq_len == N_PRE and eng.tokens == ids[:N_PRE]
    b = [eng.decode(t) for t in ids[N_PRE:]]
    assert len(a) == N_STEP == 5 and all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    again = E.snapshot_state(eng)
    assert all(torch.equal(x, y) for k in ("S", "conv") for x, y in zip(again[k], after[k], strict=True) if x is not None)
    E.restore_state(eng, snap)  # another continuation overwrites the KV rows above the snapshot only
    c = eng.decode(ids[0])
    E.restore_state(eng, snap)
    assert torch.equal(eng.decode(ids[N_PRE]), a[0]) and not torch.equal(c, a[0])
    eng.prefill(ids[1:N_PRE + 1])  # another sequence: its KV rows are not the snapshot's
    with pytest.raises(ValueError, match="does not extend"):
        E.restore_state(eng, snap)
    assert snap["len"] == N_PRE and sum(s is not None for s in snap["S"]) == 30
    NUMBERS["stack/snapshot_bytes"] = sum(t.numel() * t.element_size() for k in ("S", "conv") for t in snap[k] if t is not None)
    assert NUMBERS["stack/snapshot_bytes"] == 30 * 2_195_456


@needs_model
def test_a_failed_pass_is_refused_until_the_state_is_rebuilt(stack, monkeypatch):
    """A layer that raises leaves the DeltaNet layers before it advanced: decode is refused (the tokens would be applied
    twice) until restore_state or a fresh prefill."""
    eng, ids = stack["eng"], stack["ids"]
    eng.prefill(ids[:N_PRE])
    snap = E.snapshot_state(eng)
    want = eng.decode(ids[N_PRE])
    E.restore_state(eng, snap)
    layer = eng.layer

    def fails_at_layer_2(li, x, start):
        if li == 2:
            raise OSError("read failed")
        return layer(li, x, start)
    monkeypatch.setattr(eng, "layer", fails_at_layer_2)
    with pytest.raises(OSError):
        eng.decode(ids[N_PRE])
    monkeypatch.setattr(eng, "layer", layer)
    assert eng.seq_len == N_PRE and not torch.equal(eng.dn_S[0], snap["S"][0])  # layer 0 moved, the position did not
    with pytest.raises(RuntimeError, match="failed part-way"):
        eng.decode(ids[N_PRE])
    E.restore_state(eng, snap)
    assert torch.equal(eng.decode(ids[N_PRE]), want)
    monkeypatch.setattr(eng, "layer", fails_at_layer_2)
    with pytest.raises(OSError):
        eng.decode(ids[N_PRE + 1])
    monkeypatch.setattr(eng, "layer", layer)
    eng.prefill(ids[:N_PRE])  # a fresh sequence starts from zero state
    assert torch.equal(eng.decode(ids[N_PRE]), want)
