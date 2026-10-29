"""Lowering: core IR -> the legacy ModelConfig fields (STEP4_PLAN 4b, §7 C1 / C3).

Reads ONLY the core graph (node attrs, values, entry points, tokens, provenance) - never the layer form or
config.json - so the IR is authoritative: if lower(core) reproduces ModelConfig.from_dir, the graph carries every
semantic the runtime uses.

Mechanisms the legacy runtime has no flag for are lowered to weight transforms:
  rope.interleave on standard attention -> qk_permute = "interleave_to_half": the head-local permutation
  P_D = [0, 2, ..., D-2, 1, 3, ..., D-1] on the q / k projection output rows (weights and bias, before quantization).
  Scores are invariant (q . k over D is unchanged by a shared permutation); v / o are untouched; the half-layout
  cos / sin tables are kept. Layout-equivalent under Carthage's fp16 RoPE policy, not bit-identical to HF fp32 RoPE.
"""
import math

# model types the native engine accepts (native/engine_load.cu allowlist); an unseen architecture lowers to one of these
# implementation tags, chosen by its mechanisms, and keeps its own name as IR provenance
NATIVE_TAGS = {"qwen2", "llama", "mistral", "olmoe", "qwen3", "gemma2", "gemma3_text", "phi3", "granite", "olmo2",
               "mixtral", "qwen3_moe", "minicpm3", "deepseek_v2", "qwen2_moe", "gpt_neox", "stablelm"}
PYTHON_TAGS = NATIVE_TAGS | {"mamba", "mamba2", "jamba", "gpt_neox", "stablelm"}


class LoweringError(ValueError):
    pass


def _nodes(sg, name):
    return [n for n in sg["nodes"] if n["op"].split("@")[0] == name]


def _one(sg, name):
    ns = _nodes(sg, name)
    return ns[0] if ns else None


def _layer_kinds(core):
    """Per layer index: its subgraph (from the decode_step repeat ranges)."""
    rep = next(r for r in core["entry_points"]["decode_step"]["body"] if isinstance(r, dict))["repeat"]
    out = [None] * max(r["end"] for r in rep)
    for r in rep:
        for i in range(r["start"], r["end"]):
            out[i] = core["subgraphs"][r["subgraph"]]
    if any(x is None for x in out):
        raise LoweringError("repeat ranges do not cover every layer")
    return out


def _layout(sg):
    names = {n["outputs"][0].split(".")[1] for n in sg["nodes"] if n["op"].startswith("norm.")}
    if any(n["attrs"].get("parallel") for n in sg["nodes"] if n["op"].startswith("norm.")):
        return "parallel"
    if "in_norm" not in names:
        return "post"
    return "sandwich" if "attn_out_norm" in names else "pre"


def _graph_dims(core, kinds, attn):
    """Dimensions read from the graph (attention attrs, value shapes, repeat coverage); core["dims"] is only checked
    against them, so the graph stays authoritative."""
    v = core["values"]
    d = {"hidden": v["x0"]["shape"][1], "vocab": v["embed.w"]["shape"][0], "layers": len(kinds)}
    a = next((x[0] or x[1] for x in attn if x[0] or x[1]), None)
    if a and a["op"].startswith("attention@"):
        d.update(heads=a["attrs"]["heads"], kv_heads=a["attrs"]["kv_heads"], head_dim=a["attrs"]["head_dim"])
    elif a:
        d.update(heads=a["attrs"]["heads"], kv_heads=a["attrs"]["kv_heads"], head_dim=core["dims"]["head_dim"])
    else:
        d.update(heads=core["dims"]["heads"], kv_heads=core["dims"]["kv_heads"], head_dim=core["dims"]["head_dim"])
    ups = [sg["values"]["L.up.w"]["shape"][0] for sg in kinds if "L.up.w" in sg["values"]]
    d["intermediate"] = ups[0] if ups else core["dims"]["intermediate"]
    return d


def lower(core):
    kinds = _layer_kinds(core)
    src = core.get("source", {})
    main = {"nodes": core["nodes"]}
    emb, logits, fnorm = _one(main, "embed"), _one(main, "logits"), _one(main, "norm.rms") or _one(main, "norm.layer")
    if emb is None or logits is None:
        raise LoweringError("the graph has no embed or no logits node")
    tied = bool(core["values"]["head.w"].get("alias_of"))
    attn = [(_one(sg, "attention"), _one(sg, "mla.attention"), _one(sg, "rope")) for sg in kinds]
    ssm = [_one(sg, "ssm.update") for sg in kinds]
    routes = [_one(sg, "moe.route") for sg in kinds]
    d = _graph_dims(core, kinds, attn)
    any_attn = next((a for a in attn if a[0] or a[1]), None)
    att0 = (any_attn[1] or any_attn[0]) if any_attn else None  # the first attention node (MLA or standard)
    mla = any(a[1] for a in attn)
    # ---- RoPE: the model-level base (non-local rope nodes), the local base (Gemma 3 sliding layers), scaling
    ropes = [a[2] for a in attn if a[2]] + [a[1] for a in attn if a[1]]
    glob = [r for r in ropes if not r["attrs"].get("local")]
    loc = [r for r in ropes if r["attrs"].get("local")]
    g = (glob or [None])[0]
    theta = g["attrs"]["theta"] if g else 10000.0
    scaling = g["attrs"].get("scaling") if g else None
    max_pos = g["attrs"].get("max_position") if g else None
    local_theta = loc[0]["attrs"]["theta"] if loc else None
    layouts = {(r["attrs"].get("layout") or r["attrs"].get("rope_layout")) for r in ropes}
    if len(layouts) > 1:
        raise LoweringError(f"mixed RoPE layouts {layouts}")
    layout = layouts.pop() if layouts else "half"
    qk_permute = ""
    rope_interleave = False
    if layout == "interleave":
        if mla:
            rope_interleave = True  # the MLA kernels implement interleaved pairs natively
        else:
            for a, _, r in attn:
                if not a:
                    continue
                if r is None:
                    raise LoweringError("interleaved RoPE lowering: an attention layer has no rope node")
                D = a["attrs"]["head_dim"]
                if r["attrs"]["rotary_dim"] != D or D % 2:  # partial interleaved RoPE (GPT-J) is not lowered yet
                    raise LoweringError("interleaved RoPE lowering needs full-width rotary and an even head_dim")
                if a["attrs"]["heads"] % a["attrs"]["kv_heads"]:
                    raise LoweringError("heads not divisible by kv_heads")
            if any(_one(sg, "norm.rms") and any(n["outputs"][0].split(".")[1] in ("q_norm", "k_norm")
                                                 for n in _nodes(sg, "norm.rms")) for sg in kinds):
                raise LoweringError("interleaved RoPE with q/k norm: the norm weights would need the permutation too")
            qk_permute = "interleave_to_half"
    # ---- attention options (first attention layer; uniformity checked)
    a0 = any_attn[0]["attrs"] if any_attn and any_attn[0] else {}
    for a, _, _ in attn:
        if a and {k: a["attrs"][k] for k in ("heads", "kv_heads", "head_dim", "softcap", "scale", "fused_qkv")} != \
                {k: a0[k] for k in ("heads", "kv_heads", "head_dim", "softcap", "scale", "fused_qkv")}:
            raise LoweringError("non-uniform attention layers are not expressible in the legacy config")
    sg0 = next(sg for sg, a in zip(kinds, attn, strict=True) if a[0] or a[1]) if any_attn else kinds[0]
    _check_uniform(kinds, attn)
    lin = {n["outputs"][0].split(".")[1]: n for n in _nodes(sg0, "linear")}
    qn = [n for n in _nodes(sg0, "norm.rms") if n["outputs"][0].split(".")[1] == "q_norm"]
    qkinds = {tuple(bool(n["attrs"].get("per_head")) for n in _nodes(sg, "norm.rms")
                    if n["outputs"][0].split(".")[1] == "q_norm") for sg, a in zip(kinds, attn, strict=True) if a[0]}
    if len(qkinds) > 1:
        raise LoweringError("non-uniform q/k normalisation across layers is not expressible in the legacy config")
    norm0 = (_nodes(kinds[0], "norm.rms") or _nodes(kinds[0], "norm.layer") or [fnorm])[0]["attrs"]
    # ---- FFN / MoE
    dense = [_one(sg, "act") for sg in kinds]
    mlp_bias = any(lin.get(k, {}).get("attrs", {}).get("bias") for k in ("up", "gate", "down"))
    if not mlp_bias:
        for sg in kinds:
            ln = {n["outputs"][0].split(".")[1]: n for n in _nodes(sg, "linear")}
            mlp_bias = mlp_bias or any(ln.get(k, {}).get("attrs", {}).get("bias") for k in ("up", "gate", "down"))
    r0 = next((r for r in routes if r), None)
    exp0 = next((_one(sg, "moe.experts") for sg in kinds if _one(sg, "moe.experts")), None)
    sh0 = next((_one(sg, "moe.shared") for sg in kinds if _one(sg, "moe.shared")), None)
    act = next((n["attrs"]["fn"] for n in dense if n), None) or (exp0["attrs"]["act"] if exp0 else "silu")
    scales = [n for sg in kinds for n in _nodes(sg, "scale")]
    residual_scale = scales[0]["attrs"]["factor"] if scales else 1.0
    # ---- SSM
    s0 = next((s for s in ssm if s), None)
    mt = src.get("model_type")
    tag = mt if mt in PYTHON_TAGS else _implementation_tag(core, mla, s0)
    _check_tag(tag, mla, s0, any_attn)
    eos = core.get("tokens", {}).get("eos", [])
    cfg = {
        "model_type": tag, "hidden": d["hidden"], "heads": d["heads"], "kv_heads": d["kv_heads"],
        "head_dim": d["head_dim"], "intermediate": d["intermediate"], "layers": d["layers"], "vocab": d["vocab"],
        "eps": norm0["eps"], "rope_theta": theta, "tie_embeddings": tied,
        "qkv_bias": bool(lin.get("q", {}).get("attrs", {}).get("bias")),
        "bos_token_id": core.get("tokens", {}).get("bos"), "eos_token_ids": tuple(eos),
        "num_experts": exp0["attrs"]["n"] if exp0 else 0,
        "experts_per_tok": r0["attrs"]["topk"] if r0 else 0,
        "norm_topk_prob": r0["attrs"]["norm_topk"] if r0 else False,
        "moe_layers": tuple(bool(r) for r in routes) if r0 else (False,) * d["layers"],
        "shared_expert": bool(sh0), "routed_scale": r0["attrs"]["scale"] if r0 else 1.0,
        "qk_norm": bool(qn) and not qn[0]["attrs"].get("per_head"),
        "qk_head_norm": bool(qn) and bool(qn[0]["attrs"].get("per_head")),
        "norm_offset": bool(norm0.get("plus_one")), "norm_layout": _layout(kinds[0]) if not s0 or any_attn else "pre",
        "act": act, "embed_scale": emb["attrs"]["scale"], "residual_scale": residual_scale,
        "attn_scale": att0["attrs"]["scale"] if att0 else None,
        "logits_div": logits["attrs"]["divisor"],
        "attn_softcap": a0.get("softcap", 0.0), "final_softcap": logits["attrs"]["softcap"],
        "windows": tuple((a[0]["attrs"]["window"] if a[0] else 0) for a in attn) if any(a[0] for a in attn) else
        tuple(0 for _ in attn),
        "local_rope_theta": local_theta, "fused": bool(a0.get("fused_qkv")),
        "o_bias": bool(lin.get("o", {}).get("attrs", {}).get("bias")), "mlp_bias": bool(mlp_bias),
        "kv_lora_rank": 0, "q_lora_rank": 0, "qk_nope": 0, "qk_rope": 0, "v_head_dim": 0,
        "rope_interleave": rope_interleave, "qk_permute": qk_permute,
        "norm_kind": "layer" if fnorm and fnorm["op"].startswith("norm.layer") else "rms",
        "rotary_dim": _rotary_dim(attn, d["head_dim"]),
        "mlp_gated": not any(_one(sg, "mul") is None and _one(sg, "act") is not None for sg in kinds),
        "mamba_layers": (), "ssm_inner": 0, "ssm_state": 0, "ssm_conv": 0, "ssm_dt_rank": 0, "ssm_heads": 0,
        "ssm_groups": 0, "ssm_dt_limit": (0.0, float("inf")), "no_rope": False,
    }
    if mla:
        m = next(a[1] for a in attn if a[1])["attrs"]  # the first MLA node: the first attention layer may not be MLA
        cfg.update(kv_lora_rank=m["kv_rank"], q_lora_rank=m["q_rank"], qk_nope=m["nope"], qk_rope=m["rope"],
                   v_head_dim=m["v_dim"])
    if s0:
        a = s0["attrs"]
        cfg.update(mamba_layers=tuple(bool(s) for s in ssm), ssm_inner=a["inner"], ssm_state=a["state"],
                   ssm_conv=a["conv"], ssm_dt_rank=a["dt_rank"], ssm_heads=a.get("heads", 0),
                   ssm_groups=a.get("groups", 0),
                   ssm_dt_limit=tuple(a["dt_limit"]) if "dt_limit" in a else (0.0, float("inf")))
        if not any_attn:  # attention-free: the legacy placeholders
            cfg.update(heads=1, kv_heads=1, head_dim=64, intermediate=0, rope_theta=10000.0, norm_layout="pre",
                       moe_layers=(), windows=())
        else:
            cfg["no_rope"] = not ropes  # attention without positional encoding (Jamba)
    raw = {"rope_scaling": scaling, "max_position_embeddings": max_pos}
    if g and g["attrs"].get("original_max_position") is not None:  # read by the longrope formula (Phi-3)
        raw["original_max_position_embeddings"] = g["attrs"]["original_max_position"]
    return cfg, raw


def _rotary_dim(attn, head_dim):
    """The rotated width of each head: 0 = the whole head (the legacy default); uniform across layers or refused."""
    dims = {r["attrs"]["rotary_dim"] for _, _, r in attn if r}
    if len(dims) > 1:
        raise LoweringError(f"non-uniform rotary dimensions {dims}")
    rd = dims.pop() if dims else head_dim
    return 0 if rd == head_dim else rd


def _check_uniform(kinds, attn):
    """Fields the legacy config holds once for the whole model must agree on every layer that has them (Codex 27 #3):
    projection biases, norm eps / kind / plus_one, activation, branch layout, residual scale."""
    def sig(sg):
        ln = {n["outputs"][0].split(".")[1]: n["attrs"].get("bias") for n in _nodes(sg, "linear")}
        norms = {(n["op"], n["attrs"]["eps"], n["attrs"].get("plus_one")) for n in sg["nodes"] if n["op"].startswith("norm.")}
        acts = {n["attrs"]["fn"] for n in _nodes(sg, "act")}
        scales = {n["attrs"]["factor"] for n in _nodes(sg, "scale")}
        return ln, norms, acts, scales
    seen = {}
    for i, sg in enumerate(kinds):
        ln, norms, acts, scales = sig(sg)
        for k, v in ln.items():
            if seen.setdefault(("bias", k), v) != v:
                raise LoweringError(f"layer {i}: {k} bias differs from other layers")
        for key, v in (("norms", frozenset(norms)), ("acts", frozenset(acts)), ("scales", frozenset(scales))):
            if v and seen.setdefault(key, v) != v:
                raise LoweringError(f"layer {i}: non-uniform {key}")
    lays = {_layout(sg) for sg, a in zip(kinds, attn, strict=True) if a[0] or a[1]}
    if len(lays) > 1:
        raise LoweringError(f"non-uniform branch layout {lays}")


def _check_tag(tag, mla, ssm, any_attn):
    """The implementation tag selects loader conventions; it must agree with the graph's mechanisms (provenance
    cannot change what runs)."""
    if bool(mla) != (tag in ("deepseek_v2", "minicpm3")):
        raise LoweringError(f"tag {tag} vs MLA={bool(mla)}")
    if bool(ssm) != (tag in ("mamba", "mamba2", "jamba")):
        raise LoweringError(f"tag {tag} vs SSM={bool(ssm)}")
    if (not any_attn) != (tag in ("mamba", "mamba2")):
        raise LoweringError(f"tag {tag} vs attention-free={not any_attn}")


def _implementation_tag(core, mla, ssm):
    """An unseen architecture runs on an existing implementation: pick the tag whose loader conventions (tensor names)
    and kernels match the mechanisms. Only the plain decoder (Llama tensor names) is mapped so far."""
    if mla or ssm:
        raise LoweringError("no implementation tag for an unseen MLA / SSM architecture yet")
    return "llama"


def _close(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isinf(a) and math.isinf(b))
    return a == b
