"""Discovery: a Hugging Face model directory -> IR layer form (STEP4_PLAN 4b, §7 C1/C4/C6; DESIGN §3.2, R5).

Mechanisms, not names: dims and options come from config.json; the family conventions table (conventions.json, data)
supplies only semantics config.json does not state. Every config key is classified - semantic (read here), inert
(allowlisted with a reason) or unknown (stop, naming it).
"""
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONVENTIONS = json.loads((HERE / "conventions.json").read_text())


class DiscoveryError(ValueError):
    pass


# keys that do not change inference semantics (reason per group)
INERT = {
    # provenance / tooling
    "_name_or_path", "architectures", "model_type", "torch_dtype", "dtype", "transformers_version", "auto_map", "unsloth_fixed",
    "unsloth_version", "_attn_implementation_autoset", "is_llama_config", "transformers.js_config",
    # training-only
    "initializer_range", "attention_dropout", "hidden_dropout", "classifier_dropout", "embd_pdrop", "resid_pdrop", "aux_loss_alpha", "seq_aux",
    "router_aux_loss_coef", "output_router_logits", "router_z_loss_coef", "pretraining_tp", "use_cache",
    "gradient_checkpointing", "dropout", "router_jitter_noise",
    # weight initialisation only (Mamba)
    "rescale_prenorm_residual", "time_step_floor", "time_step_init_scheme", "time_step_max", "time_step_min",
    "time_step_scale",
    # implementation / scheduling choices with identical math
    "use_mamba_kernels", "use_mambapy", "chunk_size", "num_logits_to_keep",
    # HF cache class choice (gemma3 "hybrid" = HybridCache); the window itself comes from sliding_window* (SEMANTIC)
    "cache_implementation",

    # token ids used only by tokenizers / generation front-ends
    "pad_token_id", "sep_token_id", "cls_token_id",
    # grouped routing parameters, inert ONLY with topk_method greedy (checked below)
    "n_group", "topk_group",
    # tied-word-embedding flag of the vision / multimodal wrapper is read via tie_word_embeddings
}
# semantic keys this discovery reads (anything else that is not inert -> stop)
SEMANTIC = {
    "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "num_hidden_layers",
    "vocab_size", "rms_norm_eps", "layer_norm_epsilon", "rope_theta", "rope_scaling", "max_position_embeddings",
    "tie_word_embeddings", "attention_bias", "mlp_bias", "use_bias", "bos_token_id", "eos_token_id", "hidden_act",
    "sliding_window", "use_sliding_window", "max_window_layers", "layer_types", "sliding_window_pattern",
    "rope_local_base_freq", "query_pre_attn_scalar", "attn_logit_softcapping", "final_logit_softcapping",
    "embedding_multiplier", "residual_multiplier", "attention_multiplier", "logits_scaling",
    "num_experts", "num_local_experts", "n_routed_experts", "num_experts_per_tok", "norm_topk_prob", "moe_intermediate_size",
    "shared_expert_intermediate_size", "n_shared_experts", "decoder_sparse_step", "mlp_only_layers", "first_k_dense_replace",
    "moe_layer_freq", "routed_scaling_factor", "topk_method",
    "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "scale_emb", "scale_depth",
    "dim_model_base", "partial_rotary_factor", "clip_qkv", "quantization_config", "original_max_position_embeddings",
    "hidden_activation", "qkv_bias", "_sliding_window_pattern", "use_conv_bias", "rms_norm", "mamba_conv_bias",
    "mamba_proj_bias", "rope_interleaved", "scoring_func", "residual_in_fp32",
    "expand", "state_size", "conv_kernel", "time_step_rank", "num_heads", "n_groups", "time_step_limit",
    "attn_layer_period", "attn_layer_offset", "expert_layer_period", "expert_layer_offset", "mamba_expand",
    "mamba_d_state", "mamba_d_conv", "mamba_dt_rank",
    # LayerNorm families (read only under their conventions; GPT-NeoX's old names alias the new ones and must agree)
    "layer_norm_eps", "rotary_pct", "rotary_emb_base", "use_parallel_residual", "use_qkv_bias", "qk_layernorm",
}


_SOURCE_OK = {}


def check_source(name, conv):
    """The modelling file a convention was read from must be the reviewed one (sha256); a different transformers
    version can change the semantics silently (STEP4_PLAN §7 C6). Remote-code families: pinned per checkpoint later."""
    want = conv.get("source_sha256")
    if os.environ.get("CARTHAGE_IR_SKIP_SOURCE_CHECK") == "1":
        return
    if conv.get("remote_sha256") is not None:
        return  # checked per checkpoint in check_remote (the modelling file ships with the model)
    if not want:
        raise DiscoveryError(f"{name}: convention has no pinned source hash")
    if name not in _SOURCE_OK:
        import hashlib
        import importlib.util
        spec = importlib.util.find_spec("transformers")
        if spec is None or spec.origin is None:
            raise DiscoveryError(f"{name}: transformers is not installed, so the convention source cannot be verified "
                                 "(set CARTHAGE_IR_SKIP_SOURCE_CHECK=1 to proceed unverified)")
        f = Path(spec.origin).parent / conv["source_file"].split("transformers/", 1)[1]
        got = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
        _SOURCE_OK[name] = got == want
        if got != want:
            raise DiscoveryError(f"{name}: {conv['source_file']} sha256 {got} differs from the reviewed {want[:12]}; "
                                 "re-review the convention before trusting it")
    if not _SOURCE_OK[name]:
        raise DiscoveryError(f"{name}: convention source drifted")


def check_remote(name, conv, path):
    """Remote-code families: the checkpoint's own modelling file must be one of the reviewed versions."""
    want = conv.get("remote_sha256")
    if want is None or os.environ.get("CARTHAGE_IR_SKIP_SOURCE_CHECK") == "1":
        return
    import hashlib
    cfg = json.load(open(os.path.join(path, "config.json")))
    if "auto_map" not in cfg and conv.get("builtin_sha256"):
        # no remote code shipped: the transformers built-in class defines the semantics. It differs from the remote
        # code only in the yarn softmax mscale^2 (Phase 3 A8), so that case is ambiguous -> stop
        if (cfg.get("rope_scaling") or {}).get("mscale_all_dim"):
            raise DiscoveryError(f"{name}: yarn mscale without the remote modelling code: built-in and remote "
                                 "semantics differ (mscale^2); not decidable")
        check_source(name, {"source_sha256": conv["builtin_sha256"], "source_file": conv["builtin_file"]})
        return
    f = Path(path) / conv["source_file"].split(":", 1)[1]
    got = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
    if got not in want:
        raise DiscoveryError(f"{name}: checkpoint modelling file {f.name} sha256 {got} is not a reviewed version")


def _convention(c, path):
    arch = (c.get("architectures") or [None])[0]
    matches = [(k, v) for k, v in CONVENTIONS.items() if not k.startswith("_") and
               (k == arch or (arch is None and v["model_type"] == c.get("model_type")))]
    if len(matches) != 1:
        raise DiscoveryError(f"{path}: {len(matches)} convention entries match architecture {arch!r} / model_type "
                             f"{c.get('model_type')!r} (need exactly 1)")
    name, conv = matches[0]
    check_source(name, conv)
    check_remote(name, conv, path)
    if conv["model_type"] != c.get("model_type"):
        raise DiscoveryError(f"{path}: architecture {name} but model_type {c.get('model_type')!r} "
                             f"(convention says {conv['model_type']!r})")
    return name, conv


def classify_keys(c, path):
    unknown = sorted(k for k in c if k not in INERT and k not in SEMANTIC)
    if unknown:
        raise DiscoveryError(f"{path}: config keys of unknown semantics {unknown}; classify them (conventions / INERT)")
    if c.get("topk_method", "greedy") != "greedy":
        raise DiscoveryError(f"{path}: topk_method {c['topk_method']!r}: grouped routing is not supported")
    if c.get("partial_rotary_factor", 1.0) != 1.0 and not CONVENTIONS.get((c.get("architectures") or [None])[0], {}).get(
            "partial_rotary"):
        raise DiscoveryError(f"{path}: partial rotary embeddings are not supported")
    if c.get("clip_qkv") not in (None, 0):
        raise DiscoveryError(f"{path}: clip_qkv={c['clip_qkv']} changes q/k/v and is not implemented")
    if c.get("use_sliding_window") and c.get("max_window_layers") not in (None, c.get("num_hidden_layers")):
        raise DiscoveryError(f"{path}: max_window_layers with sliding windows enabled is not implemented")
    # semantic keys accepted only at the value the implementation assumes (anything else -> stop)
    expect = {"hidden_activation": ("gelu_pytorch_tanh", None), "use_conv_bias": (True, None), "rms_norm": (True, None),
              "mamba_conv_bias": (True, None), "mamba_proj_bias": (False, None),
              # nanotron export key (SmolLM2); transformers' modelling code never reads it: only the value that agrees
              # with the family's RoPE layout is accepted
              "rope_interleaved": (False, None),
              # the router kernel implements softmax scores only (kernels/carthage_moe.cu moe_route_kernel)
              "scoring_func": ("softmax", None)}
    for k, ok in expect.items():
        if k in c and c[k] not in ok:
            raise DiscoveryError(f"{path}: {k}={c[k]!r} is not implemented (expected {ok[0]!r})")
    # Gemma and GPT-NeoX check their activation against their own allowlist in discover()
    if "hidden_act" in c and c.get("model_type") not in ("gemma2", "gemma3_text", "gpt_neox", "stablelm") and c["hidden_act"] != "silu":
        raise DiscoveryError(f"{path}: hidden_act={c['hidden_act']!r}: only SiLU-gated MLPs are implemented")
    if "qkv_bias" in c and c["qkv_bias"] is not True:
        raise DiscoveryError(f"{path}: qkv_bias={c['qkv_bias']!r} contradicts the family convention (q/k/v bias)")
    if "_sliding_window_pattern" in c and not c.get("layer_types") and \
            c["_sliding_window_pattern"] != c.get("sliding_window_pattern", 6):
        raise DiscoveryError(f"{path}: _sliding_window_pattern differs from sliding_window_pattern")


def tensor_shapes(path):
    """{name: shape} from the safetensors headers (no tensor data read); None if the directory has no weights
    (config-only fixtures)."""
    import struct
    files = sorted(Path(path).glob("*.safetensors"))
    if not files:
        return None
    out = {}
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            for k, v in json.loads(fh.read(n)).items():
                if k != "__metadata__":
                    out[k] = v["shape"]
    return out


def check_tensors(path, t, layer, H, NH, KVH, D, I):
    """Layer 0 of a standard (unfused, non-MLA, non-GPTQ) checkpoint: projection shapes and bias presence must match
    the IR (Codex 26 #7). Other layouts are checked by the converter's loader."""
    p = "model.layers.0."
    m, f = layer["mixer"], layer["ffn"]
    if m["kind"] != "attention" or m.get("variant") == "mla" or m.get("fused_qkv") or p + "self_attn.q_proj.weight" not in t:
        return
    want = {"self_attn.q_proj.weight": [NH * D, H], "self_attn.k_proj.weight": [KVH * D, H],
            "self_attn.v_proj.weight": [KVH * D, H], "self_attn.o_proj.weight": [H, NH * D]}
    if f["kind"] == "dense" and not f.get("fused") and p + "mlp.up_proj.weight" in t:
        want.update({"mlp.gate_proj.weight": [I, H], "mlp.up_proj.weight": [I, H], "mlp.down_proj.weight": [H, I]})
    for k, shape in want.items():
        if t.get(p + k) != shape:
            raise DiscoveryError(f"{path}: {p + k} has shape {t.get(p + k)}, the IR says {shape}")
    biases = [(f"self_attn.{x}_proj.bias", m["qkv_bias"]) for x in "qkv"] + [("self_attn.o_proj.bias", m["o_bias"])]
    if f["kind"] == "dense" and p + "mlp.up_proj.weight" in t:
        biases += [(f"mlp.{x}_proj.bias", f["bias"]) for x in ("gate", "up", "down")]
    for k, has in biases:
        if (p + k in t) != bool(has):
            raise DiscoveryError(f"{path}: {p + k} present={p + k in t} but the IR says bias={bool(has)}")


def _norm(eps, plus_one=False, layer=False):
    """RMSNorm, or LayerNorm with a bias (GPT-NeoX)."""
    return {"kind": "layer", "plus_one": False, "eps": eps, "bias": True} if layer else \
        {"kind": "rms", "plus_one": plus_one, "eps": eps}


def discover(path):
    path = str(path)
    c = json.load(open(os.path.join(path, "config.json")))
    if "text_config" in c:
        raise DiscoveryError(f"{path}: multimodal wrapper config (text_config) is not supported")
    arch, conv = _convention(c, path)
    classify_keys(c, path)
    mt = conv["model_type"]
    _tensors = tensor_shapes(path)
    L, H = c["num_hidden_layers"], c["hidden_size"]
    eos = c.get("eos_token_id")
    gen = os.path.join(path, "generation_config.json")
    if os.path.exists(gen):
        eos = json.load(open(gen)).get("eos_token_id", eos)
    tokens = {"bos": c.get("bos_token_id"), "eos": list(eos) if isinstance(eos, list) else ([eos] if eos is not None else [])}
    src = {"path": path, "architecture": arch, "model_type": mt, "convention_cite": conv["cite"]}
    if conv.get("mamba"):
        return _mamba(c, conv, src, tokens)
    heads = c["num_attention_heads"]
    eps = c.get("rms_norm_eps", conv["default_eps"])
    # LayerNorm families (Track A: GPT-NeoX, StableLM): LayerNorm with bias, partial rotary; their convention says the rest
    neox = conv.get("layernorm")
    if neox:
        eps = c.get("layer_norm_eps", conv["default_eps"])
        for new, old in (("partial_rotary_factor", conv.get("rotary_alias")), ("rope_theta", conv.get("theta_alias"))):
            if old and new in c and old in c and c[new] != c[old]:  # transformers aliases them; disagreement is ambiguous
                raise DiscoveryError(f"{path}: {new}={c[new]} but {old}={c[old]}")
        if conv.get("mha_only") and c.get("num_key_value_heads", heads) != heads:  # transformers ignores the key there
            raise DiscoveryError(f"{path}: num_key_value_heads={c['num_key_value_heads']} on {arch} (multi-head only)")
        if conv.get("bias_all") and not c.get("attention_bias", conv["attention_bias_default"]):
            raise DiscoveryError(f"{path}: attention_bias=false is not implemented for {arch}")
        for k in conv.get("refuse_true", ()):
            if c.get(k):
                raise DiscoveryError(f"{path}: {k}=true is not implemented for {arch}")
    gemma = bool(conv.get("gemma"))
    # ---- sliding windows
    rule, window = conv.get("sliding"), c.get("sliding_window") or 0
    types = c.get("layer_types")
    if types:
        sliding = [t == "sliding_attention" for t in types]
    elif rule == "even_layers":
        sliding = [i % 2 == 0 for i in range(L)]
    elif rule == "pattern":
        sliding = [(i + 1) % c.get("sliding_window_pattern", 6) != 0 for i in range(L)]
    elif rule == "all_if_window" and c.get("sliding_window"):
        sliding = [True] * L
    elif rule == "all_if_use_sliding_window" and c.get("sliding_window") and c.get("use_sliding_window"):
        sliding = [True] * L
    else:
        sliding = [False] * L
    # ---- MoE schedule
    n_exp = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts") or 0
    sched = conv.get("moe_schedule")
    if conv.get("jamba"):
        moe = [i % c["expert_layer_period"] == c["expert_layer_offset"] for i in range(L)]
    elif sched == "first_k_dense":
        k0, fq = c.get("first_k_dense_replace") or 0, c.get("moe_layer_freq") or 1
        moe = [n_exp > 0 and i >= k0 and i % fq == 0 for i in range(L)]
        if not any(moe):
            n_exp = 0
    elif sched == "sparse_step":
        step, dense = c.get("decoder_sparse_step", 1), set(c.get("mlp_only_layers") or [])
        moe = [n_exp > 0 and i not in dense and (i + 1) % step == 0 for i in range(L)]
    else:
        moe = [n_exp > 0] * L
    mamba_at = [i % c["attn_layer_period"] != c["attn_layer_offset"] for i in range(L)] if conv.get("jamba") else [False] * L
    # ---- per-model scalars
    ab = conv.get("all_bias_key")
    all_bias = bool(c.get(ab, False)) if ab else False
    qkv_bias = bool(conv.get("qkv_bias")) or bool(c.get("attention_bias", False)) or all_bias
    o_bias = bool(c.get("attention_bias", False)) or all_bias
    mlp_bias = bool(c.get("mlp_bias", False)) or all_bias
    act = "gelu_tanh" if gemma else "silu"
    if neox:
        act = c.get("hidden_act", conv["acts"][0])
        if act not in conv["acts"]:
            raise DiscoveryError(f"{path}: hidden_act={act!r} is not implemented for {arch}")
    embed_scale = H ** 0.5 if gemma else float(c.get("embedding_multiplier", 1.0))
    residual_scale = float(c.get("residual_multiplier", 1.0))
    attn_scale = (c["query_pre_attn_scalar"] ** -0.5 if gemma else
                  (float(c["attention_multiplier"]) if "attention_multiplier" in c else None))
    logits_div = float(c.get("logits_scaling", 1.0))
    tied = c.get("tie_word_embeddings", False)
    mla = bool(conv.get("mla"))
    rope_layout = conv.get("rope_layout", "half")
    scaling = c.get("rope_scaling")
    theta = c.get("rope_theta", c.get(conv["theta_alias"], 10000.0) if conv.get("theta_alias") else 10000.0)
    local_theta = c.get("rope_local_base_freq") if conv.get("local_rope") else None
    if mla:
        lat = {"q_rank": c.get("q_lora_rank") or 0, "kv_rank": c["kv_lora_rank"], "nope": c["qk_nope_head_dim"],
               "rope": c["qk_rope_head_dim"],
               "v_dim": H // heads if conv.get("minicpm_mup") else (c.get("v_head_dim") or c["qk_nope_head_dim"])}
        attn_scale = (lat["nope"] + lat["rope"]) ** -0.5
        rs = scaling or {}
        if conv.get("yarn_mscale_sq") and rs.get("mscale_all_dim") and rs.get("factor", 1) > 1:
            attn_scale *= (0.1 * rs["mscale_all_dim"] * math.log(rs["factor"]) + 1.0) ** 2
    if conv.get("minicpm_mup"):
        embed_scale = float(c.get("scale_emb", 1))
        residual_scale = float(c.get("scale_depth", 1)) / math.sqrt(L)
        logits_div = H / c.get("dim_model_base", H)
        tied = c.get("tie_word_embeddings", True)
    if "norm_topk" in conv and "norm_topk_prob" in c and bool(c["norm_topk_prob"]) != conv["norm_topk"] and n_exp:
        raise DiscoveryError(f"{path}: norm_topk_prob={c['norm_topk_prob']} but the {arch} implementation fixes "
                             f"{conv['norm_topk']} (convention); not implemented")
    norm_topk = conv["norm_topk"] if "norm_topk" in conv else c.get("norm_topk_prob", False)
    routed_scale = float(c.get("routed_scaling_factor") or 1.0) if conv.get("routed_scale") else 1.0
    shared_rule = conv.get("shared")
    shared = bool(c.get("shared_expert_intermediate_size") or (shared_rule == "ungated" and c.get("n_shared_experts")))
    head_dim = c.get("head_dim") or H // heads
    # transformers' GPTNeoXConfig default is rotary_pct = 0.25 (a config without the key rotates a quarter of each head)
    rot_dim = (int(head_dim * c.get(conv.get("rotary_alias") or "partial_rotary_factor", c.get("partial_rotary_factor", 0.25)))
               if neox else head_dim)
    if rot_dim % 2 or rot_dim <= 0:
        raise DiscoveryError(f"{path}: rotary dimension {rot_dim} must be positive and even")
    parallel = bool(c.get(conv["parallel_key"], conv["parallel_default"])) if neox else False
    if parallel and conv.get("parallel_style") != "neox":  # StableLM's parallel block shares ln1: not implemented
        raise DiscoveryError(f"{path}: {conv['parallel_key']}=true ({conv.get('parallel_style')} norm) is not implemented")
    if conv.get("qkv_bias_key"):
        qkv_bias = qkv_bias or bool(c.get(conv["qkv_bias_key"], False))
    layers = []
    for i in range(L):
        norm = _norm(eps, gemma, layer=bool(neox))
        pos = {"kind": "none" if conv.get("jamba") else "rope", "layout": rope_layout,
               "theta": local_theta if (sliding[i] and local_theta) else theta,
               "scaling": None if (sliding[i] and local_theta) else scaling,
               "max_position": c.get("max_position_embeddings"), "rotary_dim": rot_dim,
               "original_max_position": c.get("original_max_position_embeddings"),
               "local": bool(sliding[i] and local_theta)}
        if mamba_at[i]:
            mixer = {"kind": "ssm", "variant": "mamba1", "inner": c["mamba_expand"] * H, "state": c["mamba_d_state"],
                     "conv": c["mamba_d_conv"], "dt_rank": c["mamba_dt_rank"]}
        elif mla:
            mixer = {"kind": "attention", "variant": "mla", "o_bias": o_bias, "latent": lat, "scale": attn_scale,
                     "position": pos}
        else:
            kvh = c.get("num_key_value_heads", heads)
            mixer = {"kind": "attention", "variant": "mha" if kvh == heads else ("mqa" if kvh == 1 else "gqa"),
                     "qkv_bias": qkv_bias or bool(conv.get("bias_all")), "o_bias": o_bias or bool(conv.get("bias_all")), "qk_norm": conv.get("qk_norm", "none"), "position": pos,
                     "window": window if sliding[i] else 0, "softcap": float(c.get("attn_logit_softcapping") or 0),
                     "scale": attn_scale, "fused_qkv": bool(conv.get("fused"))}
        if moe[i]:
            ffn = {"kind": "moe", "act": act,
                   "router": {"topk": c.get("num_experts_per_tok", 0) or 0, "norm_topk": bool(norm_topk),
                              "scale": routed_scale, "scoring": "softmax"},
                   "experts": {"n": n_exp, "inter": c.get("moe_intermediate_size") or c["intermediate_size"]},
                   "shared": {"present": shared, "gated": shared_rule == "sigmoid_gated" and shared,
                              "inter": c.get("shared_expert_intermediate_size") or
                              ((c.get("n_shared_experts") or 0) * (c.get("moe_intermediate_size") or 0)) or None}}
        else:
            ffn = {"kind": "dense", "act": act, "gated": not conv.get("plain_mlp"), "bias": mlp_bias or bool(conv.get("bias_all")),
                   "fused": bool(conv.get("fused"))}
        lay = "sandwich" if gemma else ("parallel" if parallel else conv.get("layout", "pre"))
        layers.append({"norm": norm, "layout": lay, "mixer": mixer,
                       "ffn": ffn, "residual_scale": residual_scale})
    # MoE / dense facts that the legacy config keeps at model level even when a layer is dense
    if _tensors is not None:
        check_tensors(path, _tensors, layers[0], H, heads, c.get("num_key_value_heads", heads), head_dim,
                      c["intermediate_size"])
    model = {"num_experts": n_exp, "experts_per_tok": c.get("num_experts_per_tok", 0) or 0, "norm_topk": bool(norm_topk),
             "routed_scale": routed_scale, "shared": shared}
    return {"name": Path(path).name, "source": src,
            "dims": {"hidden": H, "heads": heads, "kv_heads": c.get("num_key_value_heads", heads), "head_dim": head_dim,
                     "intermediate": c["intermediate_size"], "layers": L, "vocab": c["vocab_size"]},
            "embed": {"scale": embed_scale}, "layers": layers, "final_norm": _norm(eps, gemma, layer=bool(neox)),
            "head": {"tied": tied, "softcap": float(c.get("final_logit_softcapping") or 0), "divisor": logits_div},
            "tokens": tokens, "model": model, "support": {"executed": True, "precision_deviations": _precision_notes(c)}}


def _precision_notes(c):
    """Precision differences the implementation knowingly has vs the reference (recorded in the IR, not hidden)."""
    return ["residual stream in fp16 (config residual_in_fp32=true)"] if c.get("residual_in_fp32") else []


def _mamba(c, conv, src, tokens):
    m2 = conv["mamba"] == 2
    H, L = c["hidden_size"], c["num_hidden_layers"]
    eps = c.get("layer_norm_epsilon", conv["default_eps"])
    ssm = {"kind": "ssm", "variant": "mamba2" if m2 else "mamba1",
           "inner": c["expand"] * H if m2 else c["intermediate_size"], "state": c["state_size"], "conv": c["conv_kernel"],
           "dt_rank": 0 if m2 else c["time_step_rank"], "heads": c["num_heads"] if m2 else 0,
           "groups": c["n_groups"] if m2 else 0,
           "dt_limit": [float(x) for x in c.get("time_step_limit", (0.0, float("inf")))]}
    layers = [{"norm": _norm(eps), "layout": "pre", "mixer": ssm, "ffn": {"kind": "none"}, "residual_scale": 1.0}] * L
    return {"name": Path(src["path"]).name, "source": src,
            "dims": {"hidden": H, "heads": 1, "kv_heads": 1, "head_dim": 64, "intermediate": 0, "layers": L,
                     "vocab": c["vocab_size"]},
            "embed": {"scale": 1.0}, "layers": [dict(x) for x in layers], "final_norm": _norm(eps),
            "head": {"tied": c.get("tie_word_embeddings", True), "softcap": 0.0, "divisor": 1.0}, "tokens": tokens,
            "model": {"num_experts": 0, "experts_per_tok": 0, "norm_topk": False, "routed_scale": 1.0, "shared": False},
            "support": {"executed": True, "precision_deviations": _precision_notes(c)}}
