"""Carthage inference engine for Llama/Qwen2-family decoder LLMs on small GPUs.

Weights are streamed tensor-by-tensor from safetensors and quantized directly on the GPU (group-wise W4 or W8,
per-token INT8 activations, DP4A kernels), so a model never has to fit in VRAM or RAM at FP16.
The KV cache is FP16; single-token decode is captured in a CUDA graph.
"""
import dataclasses
import json
import re
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Set, Tuple, Union, cast

import torch
import torch.nn.functional as F
from safetensors import safe_open

import carthage_qlinear
from runtime.qlinear import dequantize_weight, hadamard_rotate, quantize_weight, repack_gptq, to_cpu_layout

if TYPE_CHECKING:  # runtime.moe imports this module
    from runtime.moe import ExpertStore

# Test hook: when True, every projection runs fp32 math on dequantized weights instead of the INT8 kernels,
# removing activation-rounding noise so KV-cache / RoPE / attention indexing can be checked exactly.
REFERENCE_MATH = False

SUPPORTED_ARCHS = {"qwen2", "llama", "mistral", "olmoe", "qwen3", "gemma2", "gemma3_text", "phi3", "granite", "olmo2",
                   "mixtral", "qwen3_moe", "minicpm3", "deepseek_v2", "qwen2_moe", "mamba", "mamba2", "jamba", "qwen3_5_moe"}
DEFAULT_RMS_EPS = {"qwen2": 1e-6, "llama": 1e-6, "mistral": 1e-6, "olmoe": 1e-5, "qwen3": 1e-6, "gemma2": 1e-6,
                   "gemma3_text": 1e-6, "phi3": 1e-5, "granite": 1e-6, "olmo2": 1e-6, "mixtral": 1e-5,
                   "qwen3_moe": 1e-6, "minicpm3": 1e-6, "deepseek_v2": 1e-6, "qwen2_moe": 1e-6, "mamba": 1e-5, "mamba2": 1e-5, "jamba": 1e-6,
                   "qwen3_5_moe": 1e-6}  # transformers config defaults


def qk_permute_rows(w: torch.Tensor, b: Optional[torch.Tensor], head_dim: int, kind: str):
    """IR lowering of interleaved-pair RoPE (tools/ir/lower.py): permute each head's output rows with
    P_D = [0, 2, .., D-2, 1, 3, .., D-1], so half-layout RoPE on the permuted projection computes the interleaved
    rotation; q . k is unchanged because q and k heads get the same permutation. Weights / bias before quantization."""
    if kind != "interleave_to_half":
        raise ValueError(f"unknown qk_permute {kind!r}")
    D = head_dim
    if D % 2 or w.shape[0] % D:
        raise ValueError(f"qk_permute: rows {w.shape[0]} / head_dim {D}")
    perm = torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)]).to(w.device)
    w = w.view(-1, D, w.shape[1])[:, perm].reshape(-1, w.shape[-1])
    if b is not None:
        b = b.view(-1, D)[:, perm].reshape(-1)
    return w, b


def ir_lowering(path: str):
    """(lowered ModelConfig fields, raw subset, core IR) for a model directory, via tools/ir."""
    import sys
    tools = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from ir import discover as _d, ir as _ir, lower as _l
    core = _ir.expand(_d.discover(path))
    _ir.validate(core)
    cfg, raw = _l.lower(core)
    return cfg, raw, core


def rope_frequencies(c: dict, head_dim: int, theta: float, scaling: Optional[dict], max_len: int,
                     device: str, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, float]:
    """(inverse frequencies [head_dim / 2], cos/sin scale) for a config's RoPE variant; the formulas of
    transformers' modeling_rope_utils (default, linear, dynamic within the trained length, llama3, yarn, longrope)."""
    base = torch.arange(0, head_dim, 2, device=device).to(dtype) / head_dim
    kind = (scaling or {}).get("rope_type", (scaling or {}).get("type", "default"))
    if kind == "default" or scaling is None:
        return 1.0 / (theta ** base), 1.0
    if kind == "linear":
        return 1.0 / (theta ** base) / scaling["factor"], 1.0
    if kind == "dynamic":  # NTK-aware scaling only changes anything beyond the trained context
        if max_len > c.get("max_position_embeddings", max_len):
            raise ValueError("dynamic rope scaling beyond max_position_embeddings is not supported")
        return 1.0 / (theta ** base), 1.0
    if kind == "llama3":
        inv = 1.0 / (theta ** base)
        factor, lo, hi = scaling["factor"], scaling["low_freq_factor"], scaling["high_freq_factor"]
        old = scaling["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv
        inv_l = torch.where(wavelen > old / lo, inv / factor, inv)
        smooth = (old / wavelen - lo) / (hi - lo)
        smoothed = (1 - smooth) * inv_l / factor + smooth * inv_l
        medium = ~(wavelen < old / hi) * ~(wavelen > old / lo)
        return torch.where(medium, smoothed, inv_l), 1.0
    if kind == "yarn":
        factor = scaling["factor"]
        orig = scaling.get("original_max_position_embeddings") or c["max_position_embeddings"]

        def mscale(sc, m=1.0):
            return 1.0 if sc <= 1 else 0.1 * m * math.log(sc) + 1.0
        att = scaling.get("attention_factor")
        if att is None:
            m, mad = scaling.get("mscale"), scaling.get("mscale_all_dim")
            att = float(mscale(factor, m) / mscale(factor, mad)) if (m and mad) else mscale(factor)
        fast, slow = scaling.get("beta_fast") or 32, scaling.get("beta_slow") or 1

        def corr_dim(rot):
            return (head_dim * math.log(orig / (rot * 2 * math.pi))) / (2 * math.log(theta))
        low, high = corr_dim(fast), corr_dim(slow)
        if scaling.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, head_dim - 1)
        if low == high:
            high += 0.001
        ramp = torch.clamp((torch.arange(head_dim // 2, dtype=torch.float32, device=device) - low) / (high - low), 0, 1)
        pos = theta ** base
        extra = 1 - ramp
        return (1.0 / (factor * pos)) * (1 - extra) + (1.0 / pos) * extra, att
    if kind == "longrope" and c.get("model_type") == "minicpm3":
        # MiniCPM3's own (remote) MiniCPMLongRoPE: the original length inside rope_scaling, scale = max_position_embeddings
        # / original, and a table built at construction for max_position_embeddings positions - long factors iff
        # max_position_embeddings > original. A longer sequence rebuilds it (then long iff that length > original, for
        # every position), so a stored table matches only up to max_position_embeddings: refuse beyond it
        orig = scaling.get("original_max_position_embeddings")
        if not isinstance(orig, int):
            raise ValueError("minicpm3 longrope: rope_scaling has no integer original_max_position_embeddings")
        if max_len > c["max_position_embeddings"]:
            raise ValueError(f"minicpm3 longrope beyond max_position_embeddings ({max_len} > "
                             f"{c['max_position_embeddings']}): its table is rebuilt per sequence length there")
        scale = c["max_position_embeddings"] / orig
        att = math.sqrt(1 + math.log(scale) / math.log(orig))
        ext = scaling["long_factor"] if c["max_position_embeddings"] > orig else scaling["short_factor"]
        shape = torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim
        return 1.0 / (torch.tensor(ext, dtype=torch.float32, device=device) * theta ** shape), att
    if kind == "longrope":
        # as transformers (modeling_rope_utils): the original length is the config's own attribute, else
        # max_position_embeddings, and the factor their ratio when the attribute exists; a different value inside
        # rope_scaling is ambiguous (transformers ignores it) and refused
        has_orig = "original_max_position_embeddings" in c
        if has_orig and not isinstance(c["original_max_position_embeddings"], int):  # transformers cannot evaluate it
            raise ValueError("longrope: original_max_position_embeddings is present but not an integer")
        orig = c["original_max_position_embeddings"] if has_orig else c["max_position_embeddings"]
        if scaling.get("original_max_position_embeddings") not in (None, orig):
            raise ValueError(f"longrope: rope_scaling original_max_position_embeddings "
                             f"{scaling['original_max_position_embeddings']} differs from the config's {orig}")
        factor = c["max_position_embeddings"] / orig if has_orig else scaling.get("factor")
        if factor is None:  # math.log(None) below would raise a bare TypeError
            raise ValueError("longrope rope_scaling has no factor and no original_max_position_embeddings")
        att = scaling.get("attention_factor")
        if att is None:
            att = 1.0 if factor <= 1.0 else math.sqrt(1 + math.log(factor) / math.log(orig))
        # transformers switches factors per forward (long when max(position) + 1 > orig, short otherwise; cached keys keep
        # their rotation), so one stored table is exact only while no sequence can pass orig: refuse beyond it
        if max_len > orig:
            raise ValueError(f"longrope beyond the original context ({max_len} > {orig}) is not supported: transformers "
                             "switches between short and long factors by sequence length; convert with --max-len "
                             f"{orig} or less")
        ext = scaling["short_factor"]
        shape = torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim
        return 1.0 / (torch.tensor(ext, dtype=torch.float32, device=device) * theta ** shape), att
    raise ValueError(f"rope_scaling type {kind!r} is not supported")
# MLA's q_a / kv_a norms are built without an eps in both MiniCPM3's and DeepSeek-V2's modeling code: the class
# default 1e-6, not the config's rms_norm_eps (MiniCPM3: 1e-5)
MLA_NORM_EPS = 1e-6
ROT_SITES = ("attn", "mlp", "q_b", "o", "down")
ROT_SITE_OF = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "q_a_proj": "attn", "kv_a_proj_with_mqa": "attn",
               "gate_proj": "mlp", "up_proj": "mlp", "q_b_proj": "q_b", "o_proj": "o", "down_proj": "down"}
MAX_GRAPH_TOKENS = 8  # verify passes up to this size run as CUDA graphs; also the GEMV limit (M > 8 uses the GEMM)


@dataclass(frozen=True)
class ModelConfig:
    model_type: str
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    layers: int
    vocab: int
    eps: float
    rope_theta: float
    tie_embeddings: bool
    qkv_bias: bool
    bos_token_id: Optional[int]
    eos_token_ids: tuple
    num_experts: int = 0          # MoE (OLMoE): experts per layer, of which experts_per_tok are routed per token
    experts_per_tok: int = 0
    norm_topk_prob: bool = False
    moe_layers: tuple = ()        # per layer: routed experts (True) or a dense MLP (Qwen3-MoE mlp_only_layers)
    shared_expert: bool = False   # a dense shared expert added to the routed sum: Qwen2-MoE scales it by sigmoid(h . w_gate),
    #                               DeepSeek-V2 adds it ungated (shared_experts, n_shared_experts x moe_intermediate_size)
    routed_scale: float = 1.0     # DeepSeek routed_scaling_factor (top-k weights times this)
    qk_norm: bool = False         # RMSNorm on the full q / k projections before RoPE (OLMo / OLMoE)
    # --- architecture options beyond the Llama layout (defaults = Llama/Qwen2) ---
    qk_head_norm: bool = False    # RMSNorm on each q / k head before RoPE (Qwen3, Gemma 3)
    norm_offset: bool = False     # norm weights are stored as w - 1 (Gemma): the engine uses 1 + w
    norm_layout: str = "pre"      # pre: x + f(norm(x)); sandwich (Gemma 2/3): x + norm(f(norm(x))); post (OLMo 2)
    act: str = "silu"             # MLP gate activation: silu | gelu_tanh
    embed_scale: float = 1.0      # embeddings times this (Gemma sqrt(hidden), Granite embedding_multiplier)
    residual_scale: float = 1.0   # branch outputs times this before the residual add (Granite)
    attn_scale: Optional[float] = None  # softmax scale (default 1/sqrt(head_dim))
    logits_div: float = 1.0       # logits divided by this (Granite logits_scaling)
    attn_softcap: float = 0.0     # softcap * tanh(score / softcap) (Gemma 2)
    final_softcap: float = 0.0    # the same on the logits (Gemma 2)
    windows: tuple = ()           # per-layer sliding window (0 = full attention)
    local_rope_theta: Optional[float] = None  # RoPE base of the sliding-window layers (Gemma 3)
    fused: bool = False           # fused qkv_proj / gate_up_proj weights (Phi-3)
    o_bias: bool = False          # o_proj bias (HF attention_bias: q/k/v AND o)
    mlp_bias: bool = False        # gate / up / down bias (HF mlp_bias)
    # MLA (multi-head latent attention: MiniCPM3, DeepSeek-V2): kv_lora_rank > 0. The cache holds the normed latent
    # [kv_lora_rank] + the rotated shared rope key [qk_rope] per token; q/k heads are qk_nope + qk_rope wide, v heads
    # v_head_dim; q_lora_rank 0 = a direct q_proj
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    qk_nope: int = 0
    qk_rope: int = 0
    v_head_dim: int = 0
    rope_interleave: bool = False  # RoPE on (even, odd) pairs (DeepSeek-V2) instead of the two halves
    # state-space (Mamba-1) mixer layers: inner width I, state size N, causal conv kernel K, dt rank
    mamba_layers: tuple = ()       # per layer: a Mamba mixer instead of attention
    ssm_inner: int = 0
    ssm_state: int = 0
    ssm_conv: int = 0
    ssm_dt_rank: int = 0
    ssm_heads: int = 0             # Mamba-2: heads (head_dim = ssm_inner / ssm_heads), B / C groups, dt clamp
    ssm_groups: int = 0
    ssm_dt_limit: tuple = (0.0, float("inf"))
    no_rope: bool = False          # attention without positional encoding (Jamba)
    # --- GPT-NeoX (Track A, first cluster)
    norm_kind: str = "rms"         # rms | layer (LayerNorm with a bias)
    rotary_dim: int = 0            # rotated width of each head (0: all of it); the rest passes through
    mlp_gated: bool = True         # False: up -> activation -> down (no gate projection)
    # --- Gated DeltaNet hybrid (Qwen3.5-MoE): a recurrent linear-attention mixer on most layers, attention on the rest
    deltanet_layers: tuple = ()    # per layer: a Gated DeltaNet mixer instead of attention
    dn_key_heads: int = 0          # key heads (each serves dn_value_heads / dn_key_heads value heads)
    dn_value_heads: int = 0
    dn_key_dim: int = 0            # per head
    dn_value_dim: int = 0
    dn_conv: int = 0               # causal depthwise conv kernel over the q | k | v channels
    attn_gate: bool = False        # q_proj rows per head are [query | gate]; attention output times sigmoid(gate)
    # weight transform from the IR lowering (tools/ir/lower.py): "interleave_to_half" = interleaved-pair RoPE run as
    # half-layout RoPE by permuting each q / k head's projection rows with P_D = [0, 2, .., D-2, 1, 3, .., D-1]
    qk_permute: str = ""
    raw: dict = field(default_factory=dict, compare=False, hash=False, repr=False)  # config.json

    @classmethod
    def resolve(cls, path: str) -> "ModelConfig":
        """Known architectures: from_dir (certified path). An architecture with no legacy branch: the IR path
        (tools/ir discover -> expand -> lower), which refuses anything it cannot express."""
        low, raw, _ = ir_lowering(path)  # strict discovery for EVERY architecture (unknown keys stop here)
        mt = json.load(open(os.path.join(path, "config.json"))).get("model_type")
        if mt in SUPPORTED_ARCHS and os.environ.get("CARTHAGE_FORCE_IR") != "1":
            return cls.from_dir(path)  # certified path; tools/ir/equiv proves it equal to the IR lowering
        return cls.from_ir(low, raw)

    @classmethod
    def from_ir(cls, lowered: dict, raw: dict) -> "ModelConfig":
        """The IR path (tools/ir: discover -> expand -> lower): the lowered fields + the raw keys the runtime reads."""
        return cls(**lowered, raw=dict(raw))

    @classmethod
    def from_dir(cls, path: str) -> "ModelConfig":
        c = json.load(open(os.path.join(path, "config.json")))
        mt = c["model_type"]
        if mt not in SUPPORTED_ARCHS:
            raise ValueError(f"unsupported architecture {mt!r}; supported: {sorted(SUPPORTED_ARCHS)}")
        q35 = mt == "qwen3_5_moe"
        if q35:  # nested text_config / rope_parameters: read explicitly, top-level defaults would be silently wrong
            c = cls._q35_text_config(c)
        elif c.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("partial rotary embeddings are not supported yet")
        if mt in ("mamba", "mamba2"):  # attention-free: one mixer per layer, no MLP (heads / head_dim: placeholders)
            eos = c.get("eos_token_id")
            m2 = mt == "mamba2"
            return cls(model_type=mt, hidden=c["hidden_size"], heads=1, kv_heads=1, head_dim=64, intermediate=0,
                       layers=c["num_hidden_layers"], vocab=c["vocab_size"],
                       eps=c.get("layer_norm_epsilon", DEFAULT_RMS_EPS[mt]), rope_theta=10000.0,
                       tie_embeddings=c.get("tie_word_embeddings", True), qkv_bias=False,
                       bos_token_id=c.get("bos_token_id"), eos_token_ids=(eos,) if eos is not None else (),
                       mamba_layers=(True,) * c["num_hidden_layers"],
                       ssm_inner=c["expand"] * c["hidden_size"] if m2 else c["intermediate_size"],
                       ssm_state=c["state_size"], ssm_conv=c["conv_kernel"], ssm_dt_rank=0 if m2 else c["time_step_rank"],
                       ssm_heads=c["num_heads"] if m2 else 0, ssm_groups=c["n_groups"] if m2 else 0,
                       ssm_dt_limit=tuple(float(x) for x in c.get("time_step_limit", (0.0, float("inf")))), raw=c)
        heads = c["num_attention_heads"]
        L = c["num_hidden_layers"]
        gemma = mt in ("gemma2", "gemma3_text")
        # sliding-window layers: explicit layer_types, else the family's pattern
        types = c.get("layer_types")
        if types:
            sliding = [t == "sliding_attention" for t in types]
        elif mt == "gemma2":
            sliding = [i % 2 == 0 for i in range(L)]
        elif mt == "gemma3_text":
            sliding = [(i + 1) % c.get("sliding_window_pattern", 6) != 0 for i in range(L)]
        elif mt in ("mistral", "mixtral", "qwen2", "qwen3", "qwen3_moe", "phi3") and c.get("sliding_window") and \
                (mt not in ("qwen2", "qwen3", "qwen3_moe") or c.get("use_sliding_window")):
            sliding = [True] * L
        else:
            sliding = [False] * L
        window = c.get("sliding_window") or 0
        windows = tuple(window if sl else 0 for sl in sliding)
        eos = c.get("eos_token_id")
        gen = os.path.join(path, "generation_config.json")
        if os.path.exists(gen):
            eos = json.load(open(gen)).get("eos_token_id", eos)
        eos_ids = tuple(eos) if isinstance(eos, list) else ((eos,) if eos is not None else ())
        n_exp = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts") or 0
        if mt == "deepseek_v2" and c.get("topk_method", "greedy") != "greedy":
            raise ValueError("deepseek_v2: only greedy top-k routing (V2-Lite) is supported, not group_limited_greedy")
        mla = mt in ("minicpm3", "deepseek_v2")
        minicpm = mt == "minicpm3"
        if mt == "deepseek_v2":  # dense MLP in the first first_k_dense_replace layers, then MoE every moe_layer_freq
            k0, fq = c.get("first_k_dense_replace") or 0, c.get("moe_layer_freq") or 1
            moe_layers = tuple(n_exp > 0 and i >= k0 and i % fq == 0 for i in range(L))
            n_exp = n_exp if any(moe_layers) else 0  # every layer dense (first_k_dense_replace >= layers)
        elif mt == "jamba":  # periodic layer kinds: attention every attn_layer_period, MoE every expert_layer_period
            moe_layers = tuple(i % c["expert_layer_period"] == c["expert_layer_offset"] for i in range(L))
        elif mt in ("qwen3_moe", "qwen2_moe"):
            step, dense = c.get("decoder_sparse_step", 1), set(c.get("mlp_only_layers") or [])
            moe_layers = tuple(n_exp > 0 and i not in dense and (i + 1) % step == 0 for i in range(L))
        else:
            moe_layers = (n_exp > 0,) * L
        cfg = cls(
            model_type=mt, hidden=c["hidden_size"], heads=heads, kv_heads=c.get("num_key_value_heads", heads),
            head_dim=c.get("head_dim") or c["hidden_size"] // heads, intermediate=c["intermediate_size"],
            layers=c["num_hidden_layers"], vocab=c["vocab_size"],
            eps=c.get("rms_norm_eps", DEFAULT_RMS_EPS[mt]),  # transformers' per-architecture default when absent
            rope_theta=c.get("rope_theta", 10000.0), tie_embeddings=c.get("tie_word_embeddings", False),
            qkv_bias=mt in ("qwen2", "qwen2_moe") or c.get("attention_bias", False), bos_token_id=c.get("bos_token_id"),
            o_bias=bool(c.get("attention_bias", False)), mlp_bias=bool(c.get("mlp_bias", False)),
            eos_token_ids=eos_ids, num_experts=n_exp, experts_per_tok=c.get("num_experts_per_tok", 0) or 0,
            # Mixtral always renormalizes; transformers' DeepSeek-V2 gate never does (its norm_topk_prob is unused)
            # Qwen3.5-MoE: no config field, its router always renormalizes the kept probabilities
            norm_topk_prob=True if mt == "mixtral" or q35 else (False if mt == "deepseek_v2" else c.get("norm_topk_prob", False)),
            routed_scale=float(c.get("routed_scaling_factor") or 1.0) if mt == "deepseek_v2" else 1.0,
            moe_layers=moe_layers,
            shared_expert=bool(c.get("shared_expert_intermediate_size") or (mt == "deepseek_v2" and c.get("n_shared_experts"))),
            mamba_layers=tuple(i % c["attn_layer_period"] != c["attn_layer_offset"] for i in range(L))
            if mt == "jamba" else (), ssm_inner=c.get("mamba_expand", 0) * c["hidden_size"] if mt == "jamba" else 0,
            ssm_state=c.get("mamba_d_state", 0) if mt == "jamba" else 0,
            ssm_conv=c.get("mamba_d_conv", 0) if mt == "jamba" else 0,
            ssm_dt_rank=c.get("mamba_dt_rank", 0) if mt == "jamba" else 0, no_rope=mt == "jamba",
            qk_norm=mt in ("olmoe", "olmo2"), qk_head_norm=mt in ("qwen3", "qwen3_moe", "gemma3_text") or q35,
            norm_offset=gemma or q35,  # Qwen3.5-MoE: every norm but the DeltaNet mixer's own gated norm
            rotary_dim=c["rotary_dim"] if q35 else 0,
            deltanet_layers=tuple(t == "linear_attention" for t in c["layer_types"]) if q35 else (),
            dn_key_heads=c["linear_num_key_heads"] if q35 else 0, dn_value_heads=c["linear_num_value_heads"] if q35 else 0,
            dn_key_dim=c["linear_key_head_dim"] if q35 else 0, dn_value_dim=c["linear_value_head_dim"] if q35 else 0,
            dn_conv=c["linear_conv_kernel_dim"] if q35 else 0, attn_gate=bool(q35 and c.get("attn_output_gate", True)),
            norm_layout="sandwich" if gemma else ("post" if mt == "olmo2" else "pre"),
            act="gelu_tanh" if gemma else "silu",
            embed_scale=c["hidden_size"] ** 0.5 if gemma else float(c.get("embedding_multiplier", 1.0)),
            residual_scale=float(c.get("residual_multiplier", 1.0)),
            attn_scale=(c["query_pre_attn_scalar"] ** -0.5 if gemma else
                        (float(c["attention_multiplier"]) if "attention_multiplier" in c else None)),
            logits_div=float(c.get("logits_scaling", 1.0)), attn_softcap=float(c.get("attn_logit_softcapping") or 0),
            final_softcap=float(c.get("final_logit_softcapping") or 0), windows=windows,
            local_rope_theta=c.get("rope_local_base_freq") if mt == "gemma3_text" else None, fused=mt == "phi3",
            kv_lora_rank=c["kv_lora_rank"] if mla else 0, q_lora_rank=(c.get("q_lora_rank") or 0) if mla else 0,
            qk_nope=c["qk_nope_head_dim"] if mla else 0, qk_rope=c["qk_rope_head_dim"] if mla else 0,
            # MiniCPM3's attention uses hidden / heads for v whatever the config says
            v_head_dim=(c["hidden_size"] // heads if minicpm else c.get("v_head_dim") or c["qk_nope_head_dim"]) if mla else 0,
            rope_interleave=mt == "deepseek_v2",
            raw=c)
        if mla:
            scale = (cfg.qk_nope + cfg.qk_rope) ** -0.5
            rs = c.get("rope_scaling") or {}
            if mt == "deepseek_v2" and rs.get("mscale_all_dim") and rs.get("factor", 1) > 1:
                # DeepSeek's reference code (modeling_deepseek.py) and llama.cpp scale the softmax by yarn mscale^2
                # (V2-Lite: 1.26^2 = 1.59); transformers' built-in DeepseekV2 class (4.56) leaves it out
                scale *= (0.1 * rs["mscale_all_dim"] * math.log(rs["factor"]) + 1.0) ** 2
            cfg = dataclasses.replace(cfg, attn_scale=scale)
        if minicpm:  # muP-style multipliers; tied embeddings unless the config says otherwise
            cfg = dataclasses.replace(cfg, embed_scale=float(c.get("scale_emb", 1)),
                                      residual_scale=float(c.get("scale_depth", 1)) / math.sqrt(L),
                                      logits_div=c["hidden_size"] / c.get("dim_model_base", c["hidden_size"]),
                                      tie_embeddings=c.get("tie_word_embeddings", True))
        return cfg

    @staticmethod
    def _q35_text_config(c: dict) -> dict:
        """Qwen3.5-MoE (qwen3_5_moe): config.json nests the text model under text_config and the rotary settings under
        text_config.rope_parameters. Returns the text config with them lifted to the keys from_dir reads; refuses what
        the engine does not implement. Text-only positions make the three mrope axes equal, so "default" is 1-D RoPE."""
        mt = c["model_type"]
        if not isinstance(c.get("text_config"), dict):
            raise ValueError(f"{mt}: config.json has no text_config")
        t = dict(c["text_config"])
        missing = [k for k in ("hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads", "head_dim",
                               "num_experts", "num_experts_per_tok", "moe_intermediate_size", "linear_num_key_heads",
                               "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                               "linear_conv_kernel_dim") if k not in t]
        if missing:  # every key read below or by from_dir without a default: named here, never a bare KeyError
            raise ValueError(f"{mt}: text_config lacks {missing}")
        rp = t.pop("rope_parameters", None)
        if not isinstance(rp, dict) or "rope_theta" not in rp:
            raise ValueError(f"{mt}: text_config.rope_parameters.rope_theta is missing")
        if rp.get("rope_type") != "default":
            raise ValueError(f"{mt}: unsupported rope_type {rp.get('rope_type')!r}")
        prf = rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))
        if t.get("partial_rotary_factor", prf) != prf:
            raise ValueError(f"{mt}: partial_rotary_factor differs between text_config and rope_parameters")
        types = t.get("layer_types")
        if not types or len(types) != t["num_hidden_layers"] or set(types) - {"full_attention", "linear_attention"}:
            raise ValueError(f"{mt}: layer_types must name full_attention / linear_attention for every layer")
        if t.get("mtp_num_hidden_layers", 0):
            raise ValueError(f"{mt}: multi-token-prediction layers are not supported")
        rot = t["head_dim"] * prf
        if rot != int(rot) or int(rot) % 2:
            raise ValueError(f"{mt}: head_dim * partial_rotary_factor = {rot} is not an even integer")
        if t["linear_num_value_heads"] % t["linear_num_key_heads"]:
            raise ValueError(f"{mt}: value heads must be a multiple of key heads")
        if t["linear_conv_kernel_dim"] < 2:  # the conv state holds kernel - 1 columns
            raise ValueError(f"{mt}: linear_conv_kernel_dim {t['linear_conv_kernel_dim']} is below 2")
        if not 1 <= t["num_experts_per_tok"] <= t["num_experts"]:
            raise ValueError(f"{mt}: num_experts_per_tok {t['num_experts_per_tok']} is outside 1 .. num_experts "
                             f"{t['num_experts']}")
        if t["num_attention_heads"] % t.get("num_key_value_heads", t["num_attention_heads"]):
            raise ValueError(f"{mt}: num_attention_heads {t['num_attention_heads']} is not a multiple of "
                             f"num_key_value_heads {t['num_key_value_heads']}")
        if t.get("hidden_act", "silu") != "silu":
            raise ValueError(f"{mt}: unsupported hidden_act {t['hidden_act']!r}")
        t.update(model_type=mt, rope_theta=float(rp["rope_theta"]), partial_rotary_factor=prf, rotary_dim=int(rot),
                 tie_word_embeddings=c.get("tie_word_embeddings", t.get("tie_word_embeddings", False)),
                 intermediate_size=t.get("intermediate_size", t["moe_intermediate_size"]))  # every MLP is an expert
        return t

    @property
    def standard(self) -> bool:
        """True for the Llama/Qwen2 layer layout (the only one the streaming, CPU-layer and native paths handle)."""
        return (not self.qk_head_norm and not self.norm_offset and self.norm_layout == "pre" and self.act == "silu"
                and self.norm_kind == "rms" and not self.rotary_dim and self.mlp_gated
                and self.embed_scale == 1.0 and self.residual_scale == 1.0 and self.attn_scale is None
                and self.logits_div == 1.0 and not self.attn_softcap and not self.final_softcap
                and not any(self.windows) and self.local_rope_theta is None and not self.fused
                and not self.kv_lora_rank and not any(self.mamba_layers) and not any(self.deltanet_layers))


# canonical tensor name -> file, or -> (file, name in the file) for renamed checkpoints (Mamba's backbone.*)
Where = Dict[str, Union[str, Tuple[str, str]]]


class ReadTracker(dict):
    """The checkpoint's tensor map, recording every tensor the loader reads (ROADMAP A1): after loading, a tensor
    never read is an error, so a checkpoint carrying something the engine does not apply cannot load silently.
    Membership tests (`name in where`) are not reads."""

    def __init__(self, *a: Any) -> None:
        super().__init__(*a)
        self.read: Set[str] = set()

    def __getitem__(self, k: str):
        if k not in self:
            raise ValueError(f"checkpoint tensor {k!r} is missing (the configuration requires it)")
        self.read.add(k)
        return super().__getitem__(k)


# tensors a checkpoint may carry that the engine deliberately does not read, with the reason
UNREAD_OK = (
    (re.compile(r"model\.layers\.\d+\.self_attn\.rotary_emb\.inv_freq"),
     "RoPE frequencies are recomputed from the configuration (older checkpoints store them per layer)"),
    (re.compile(r"model\.layers\.\d+\.self_attn\.(bias|masked_bias)"),
     "GPT-NeoX's stored causal-mask buffers (a lower-triangular mask and a constant); the engine masks causally itself"),
)


def unread_tensors(where: "ReadTracker", tied: bool) -> List[str]:
    """Tensors never read. With tie_word_embeddings set, a stored lm_head.weight is not read: transformers ties the head to
    the embedding and ignores the stored copy (Qwen3-0.6B ships one); in an untied model it would be a real omission."""
    skip = {"lm_head.weight"} if tied else set()
    return sorted(k for k in where if k not in where.read and k not in skip and not any(p.fullmatch(k) for p, _ in UNREAD_OK))


def handles_get_cpu(where: Where, handles: Dict[str, Any], name: str) -> torch.Tensor:
    """Loads `name` through the per-file safetensors handles (opened on first use)."""
    w = where[name]
    f, real = w if isinstance(w, tuple) else (w, name)
    if f not in handles:
        handles[f] = safe_open(f, "pt", device="cpu")
    return handles[f].get_tensor(real)


def canonical_name(k: str) -> str:
    """Mamba checkpoints (backbone.*) under the engine's model.* names; other checkpoints unchanged. Only the block norm
    (layers.{i}.norm) becomes input_layernorm; a mixer's own norm (Mamba-2's gated norm) keeps its name. Jamba's
    final_layernorm is the final norm."""
    if k == "model.final_layernorm.weight":
        return "model.norm.weight"
    if k.startswith("model.language_model."):  # Qwen3.5-MoE: the text model inside the multimodal wrapper
        return "model." + k[len("model.language_model."):]
    if k.startswith("gpt_neox.") or k == "embed_out.weight":  # GPT-NeoX under the Llama names (q/k/v split at load)
        k = k.replace("gpt_neox.embed_in.", "model.embed_tokens.").replace("gpt_neox.final_layer_norm.", "model.norm.")
        k = k.replace("embed_out.", "lm_head.").replace("gpt_neox.layers.", "model.layers.")
        for a, b in ((".attention.query_key_value.", ".self_attn.query_key_value."), (".attention.dense.", ".self_attn.o_proj."),
                     (".attention.", ".self_attn."), (".mlp.dense_h_to_4h.", ".mlp.up_proj."),
                     (".mlp.dense_4h_to_h.", ".mlp.down_proj.")):
            k = k.replace(a, b)
        return k
    if not k.startswith("backbone."):
        return k
    k = "model." + k[len("backbone."):]
    k = k.replace("model.embeddings.", "model.embed_tokens.").replace("model.norm_f.", "model.norm.")
    return re.sub(r"^(model\.layers\.\d+)\.norm\.weight$", r"\1.input_layernorm.weight", k)


def needs_remote_code(path: str) -> bool:
    """Only architectures transformers does not implement (MiniCPM3) load their own modeling code; a supported one that
    also ships remote code (Phi-3.5) uses transformers' implementation."""
    from transformers import CONFIG_MAPPING
    c = json.load(open(os.path.join(path, "config.json")))
    if c["model_type"] == "deepseek_v2" and "auto_map" in c and (c.get("rope_scaling") or {}).get("mscale_all_dim"):
        return True  # transformers' DeepseekV2 omits the yarn softmax mscale^2 of DeepSeek's own code (see ModelConfig)
    return c["model_type"] not in CONFIG_MAPPING


def resolve_model_path(model: str) -> str:
    """Accepts a local directory, a repo id whose model sits in the repo's models/<name> directory, or a HuggingFace repo
    id that is already in the local cache. models/<name> wins: since the 2026-10-13 storage cleanup most HF cache
    snapshots keep only config files (no weights / tokenizer), so the cache alone no longer loads them."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    name = model.split("/")[-1]
    # the standalone tree keeps checkpoints in models/hf/<name>; models/<name> is the historical location
    local = next((d for d in (os.path.join(models_dir, name), os.path.join(models_dir, "hf", name))
                  if os.path.isfile(os.path.join(d, "config.json"))), os.path.join(models_dir, name))
    if os.path.isfile(os.path.join(local, "config.json")):
        # identity check (Codex EC1 code r1 #4): when the cache still holds this repo's config.json, the local copy
        # must carry the same one - a models/<name> of another org's same-named repo is not taken
        try:
            snap = snapshot_download(model, local_files_only=True)
        except Exception:
            snap = None
        cached = os.path.join(snap, "config.json") if snap else None
        if snap is None or cached is None or not os.path.isfile(cached):
            return local
        with open(cached, "rb") as a, open(os.path.join(local, "config.json"), "rb") as b:
            return local if a.read() == b.read() else snap
    return snapshot_download(model, local_files_only=True)


class QLinear:
    """Quantized weight bundle (no nn.Module overhead)."""
    # rot: the inputs are block-Hadamard rotated (the weights were quantized as W R); set by every constructor
    __slots__ = ("qweight", "scales", "offsets", "bias", "bits", "group", "n", "rot")
    TENSORS = ("qweight", "scales", "offsets", "bias")

    @classmethod
    def from_parts(cls, qweight, scales, offsets, bias, bits: int, group: int) -> "QLinear":
        self = cls.__new__(cls)
        self.qweight, self.scales, self.offsets = qweight.contiguous(), scales.contiguous(), offsets
        self.bias = bias.half().contiguous() if bias is not None else None
        self.bits, self.group, self.n = bits, group, qweight.shape[1]
        self.rot = False
        return self

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor], bits: int, group: int,
                 chunk_rows: int = 8192):
        # quantize in output-row chunks so fp32 temporaries stay small (a 152k-vocab head is ~2 GB in fp32)
        parts = [quantize_weight(weight[i:i + chunk_rows], bits, group) for i in range(0, weight.shape[0], chunk_rows)]
        self.qweight = torch.cat([p[0] for p in parts], 1).contiguous()
        self.scales = torch.cat([p[1] for p in parts], 1).contiguous()
        # the offsets exist for every chunk or for none (they depend on bits only)
        self.offsets = (torch.cat(cast(List[torch.Tensor], [p[2] for p in parts]), 1).contiguous()
                        if parts[0][2] is not None else None)
        del parts
        self.bias = bias.half().contiguous() if bias is not None else None
        self.bits, self.group, self.n = bits, group, weight.shape[0]
        self.rot = False

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if REFERENCE_MATH:
            return self.ref(x)
        return carthage_qlinear.qlinear(x, self.qweight, self.scales, self.offsets, self.bias, self.bits, self.group,
                                        self.rot)

    def ref(self, x: torch.Tensor) -> torch.Tensor:
        """FP32 matmul on the dequantized weight: same weights, no activation quantization (test oracle)."""
        xf, cols = (hadamard_rotate(x.float()) if self.rot else x.float()), []
        for n0 in range(0, self.n, 8192):  # column blocks keep the fp32 weight small (a vocab head is ~1 GB)
            sl = slice(n0, n0 + 8192)
            off = self.offsets[:, sl] if self.offsets is not None else None
            cols.append(xf @ dequantize_weight(self.qweight[:, sl], self.scales[:, sl], off, self.bits, self.group))
        y = torch.cat(cols, -1)
        return (y + self.bias.float() if self.bias is not None else y).half()

    def q(self, a, xs, asum) -> torch.Tensor:
        return carthage_qlinear.qlinear_q(a, xs, asum, self.qweight, self.scales, self.offsets, self.bias,
                                          self.bits, self.group)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Row lookup for a weight stored as [vocab, hidden] (lm_head layout): dequantize selected columns."""
        cols = self.qweight.index_select(1, ids)  # [K/4, n_ids] for W8
        assert self.bits == 8, "embedding lookup requires W8 storage"
        q = cols.contiguous().view(torch.int8).view(cols.shape[0], len(ids), 4).permute(0, 2, 1)
        q = q.reshape(cols.shape[0] * 4, len(ids)).float()
        s = self.scales.index_select(1, ids).float().repeat_interleave(self.group, 0)
        return (q * s).t().contiguous().half()

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.qweight, self.scales, self.offsets, self.bias)
                   if t is not None)


def _cpu_proj(cpu: Dict, names, h: torch.Tensor) -> List[torch.Tensor]:
    """Runs CPU-resident projections on a GPU activation: one small device->host copy, the AVX2 kernel, one copy back."""
    import carthage_cpu
    from runtime.hw import cpu_threads_for
    cpu_threads_for(carthage_cpu)  # S11
    a, xs = carthage_cpu.quantize_per_token(h.float().cpu())
    outs = []
    for n in names:
        w, sc, of, bias, group = cpu[n]
        outs.append(torch.cat([carthage_cpu.qlinear(a[i:i + 64], xs[i:i + 64], w, sc, of, bias, group)
                               for i in range(0, a.shape[0], 64)]))
    return [o.to(h.device).half() for o in outs]


def _cpu_mlp(cpu: Dict, h: torch.Tensor) -> torch.Tensor:
    """gate/up -> SiLU(gate)*up -> down entirely on the CPU (one round trip for the whole MLP)."""
    import carthage_cpu
    def lin(n, a, xs):
        return torch.cat([carthage_cpu.qlinear(a[i:i + 64], xs[i:i + 64], *cpu[n][:4], cpu[n][4])
                          for i in range(0, a.shape[0], 64)])

    a, xs = carthage_cpu.quantize_per_token(h.float().cpu())
    m = F.silu(lin("gate", a, xs)).mul_(lin("up", a, xs))
    a2, xs2 = carthage_cpu.quantize_per_token(m)
    d = lin("down", a2, xs2)
    return d.to(h.device).half()


def _proj(lin: "QLinear", h: torch.Tensor, a) -> torch.Tensor:
    return lin.ref(h) if a is None else lin.q(*a)


class Layer:
    # in_norm: before attention; post_norm: before the MLP; attn_out_norm / mlp_out_norm: on the branch outputs
    # (Gemma sandwich, OLMo 2 post-norm). Absent norms are None.
    __slots__ = ("in_norm", "post_norm", "q", "k", "v", "o", "gate", "up", "down", "host", "cpu", "q_norm", "k_norm",
                 "router", "attn_out_norm", "mlp_out_norm", "q_a", "q_a_norm", "q_b", "kv_a", "kv_a_norm", "w_uk",
                 "w_uv", "sh_gate", "sh_up", "sh_down", "sh_router", "ssm", "in_norm_b", "post_norm_b")
    LINEARS = ("q", "k", "v", "o", "gate", "up", "down")

    def __init__(self):  # every optional part absent until the loader sets it
        for n in self.__slots__:
            setattr(self, n, None)

    def tensors(self):
        """(linear name, field, tensor) for every quantized tensor of this layer."""
        for a in Layer.LINEARS:
            lin = getattr(self, a)
            if lin is None:  # MoE layer: experts live in the ExpertStore
                continue
            for f in QLinear.TENSORS:
                t = getattr(lin, f)
                if t is not None:
                    yield a, f, t


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    # A custom kernel, one block per row: PyTorch's mean() picks its reduction strategy by shape, so a row's result
    # could differ in the last bit between a 1-row and a 4-row pass, and speculative verification / batching would no
    # longer reproduce plain decoding exactly.
    return carthage_qlinear.rms_norm(x.contiguous(), w.contiguous(), eps)


def rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    # the float oracle only (fp32 / fp64 on the CPU): the plain formula; a row's last bit may depend on the row count
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [S, heads, D]; cos/sin: [S, R] with R = the rotated width (D, or a partial width: GPT-NeoX, Qwen3.5-MoE); the
    # rest of each head passes through unchanged
    R = cos.shape[-1]
    xr = x[..., :R]
    half = R // 2
    rot = torch.cat([-xr[..., half:], xr[..., :half]], -1)
    out = xr * cos[:, None] + rot * sin[:, None]
    return out if R == x.shape[-1] else torch.cat([out, x[..., R:]], -1)


def rope_tables(cfg: ModelConfig, theta: float, scaling: Optional[dict], max_len: int, device: str,
                dtype: torch.dtype = torch.float16) -> Tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) [max_len, rotated width] in `dtype`, computed in fp32 (fp64 when dtype is fp64)."""
    if cfg.no_rope:  # cos = 1, sin = 0: the rotation is the identity
        return (torch.ones(max_len, cfg.head_dim, dtype=dtype, device=device),
                torch.zeros(max_len, cfg.head_dim, dtype=dtype, device=device))
    calc = torch.float64 if dtype == torch.float64 else torch.float32
    inv_freq, att = rope_frequencies(cfg.raw, cfg.qk_rope or cfg.rotary_dim or cfg.head_dim, theta, scaling,
                                     max_len, device, calc)
    freqs = torch.outer(torch.arange(max_len, device=device).to(calc), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    if att == 1.0:
        return emb.cos().to(dtype), emb.sin().to(dtype)
    return (emb.cos() * att).to(dtype), (emb.sin() * att).to(dtype)


class CarthageEngine:
    """prefill(), decode(), verify(), generate() act on the active KV slot (select()); step() runs rows of several
    slots (sequences) in one batched pass. Each slot remembers the tokens its KV cache holds, so a new prompt that
    shares a prefix with them only computes the rest (prefill_cached())."""

    def __init__(self, model: str, bits: int = 4, head_bits: int = 8, group: int = 128, max_len: int = 4096,
                 device: str = "cuda", use_cuda_graph: bool = True, vram_budget_mb: Optional[float] = None,
                 interleave: bool = True, cpu_share: float = 0.0, cpu_max_rows: int = 16,
                 bits_overrides: Optional[Dict[str, int]] = None, n_slots: int = 1,
                 expert_cache_mb: Optional[float] = None, expert_policy: str = "lru",
                 expert_weights: Optional[str] = None, hadamard_sites: Optional[Set[str]] = None):
        """vram_budget_mb: if set, layers that do not fit are kept in pinned host RAM and streamed over PCIe
        through two GPU staging buffers each forward pass (needed for models larger than the GPU)."""
        t0 = time.perf_counter()
        self.path = resolve_model_path(model)
        self.name = model
        self.cfg = cfg = ModelConfig.resolve(self.path)
        if any(cfg.deltanet_layers):  # no quantised DeltaNet mixer / gated attention yet: never run them as attention
            raise NotImplementedError("Gated DeltaNet layers run in FloatOracle only; the quantised path is not ported")
        self.bits, self.head_bits, self.group, self.max_len, self.device = bits, head_bits, group, max_len, device
        self.vram_budget = vram_budget_mb * 2**20 if vram_budget_mb else None
        self.interleave = interleave
        # per-projection bit widths, e.g. {"v": 8, "down": 8} keeps the most sensitive tensors at W8 (like Q4_K_M)
        self.bits_overrides = dict(bits_overrides or {})
        self.cpu_share = cpu_share  # fraction of non-resident layers computed on the CPU instead of PCIe-streamed
        self.cpu_max_rows = cpu_max_rows  # CPU layers handle passes up to this many tokens; larger ones stream
        torch.cuda.reset_peak_memory_stats()
        # FP16 KV cache: [layers][slots, KVH, max_len, D] (allocated before the weights so the budget accounts for it)
        self.n_slots = n_slots
        if cfg.kv_lora_rank:  # MLA: one latent + rope-key row per token, no per-head K / V
            if n_slots != 1:
                raise ValueError("MLA: one slot only")
            use_cuda_graph = False
            self.k_cache = [torch.zeros(n_slots, max_len, cfg.kv_lora_rank + cfg.qk_rope, dtype=torch.float16,
                                        device=device) for _ in range(cfg.layers)]
            self.v_cache: List[Optional[torch.Tensor]] = [None] * cfg.layers  # MLA: the latent is in k_cache
        else:
            self.k_cache = [torch.zeros(n_slots, cfg.kv_heads, max_len, cfg.head_dim, dtype=torch.float16,
                                        device=device) for _ in range(cfg.layers)]
            self.v_cache = [torch.zeros_like(k) for k in self.k_cache]
        # Mamba: per-slot recurrent state instead of a KV cache (fp32): the last K-1 conv inputs and the SSM state
        conv_dim = cfg.ssm_inner + 2 * cfg.ssm_groups * cfg.ssm_state  # Mamba-2 convolves x, B and C together
        self.conv_state = [torch.zeros(n_slots, conv_dim, max(cfg.ssm_conv - 1, 0), device=device)
                           if m else None for m in cfg.mamba_layers]
        self.ssm_h = [torch.zeros(n_slots, cfg.ssm_inner, cfg.ssm_state, device=device) if m else None
                      for m in cfg.mamba_layers]  # Mamba-2: the same numbers viewed as [heads, head_dim, state]
        if any(cfg.mamba_layers):  # _mamba keeps per-slot state across passes and zeroes it at start 0: a captured
            use_cuda_graph = False  # graph would bake start = 0 (state reset every replay) and one slot into the replay
        self.experts: Optional["ExpertStore"] = None
        self.expert_weights = expert_weights  # optional safetensors of pre-quantized experts (scripts/gptq_olmoe.py)
        # block-Hadamard rotation per activation site (RTN weights stored as W R, the quantizer rotates the inputs):
        # "attn" (q/k/v, q_a/kv_a), "mlp" (gate/up), "q_b", "o", "down"; a Hadamard GPTQ file implies all of them
        bad: Set[str] = set(hadamard_sites or ()) - set(ROT_SITES)
        if bad:
            raise ValueError(f"unknown hadamard sites {sorted(bad)}; choose from {ROT_SITES}")
        self.rot_sites = set(hadamard_sites or ())
        self._capture_hidden = None  # analysis hook: list collecting each layer's input residual stream
        self._load(cfg)
        unread = unread_tensors(self._ckpt, bool(cfg.tie_embeddings))
        del self._ckpt
        if unread:  # never run a model with weights the engine ignores
            raise ValueError(f"{self.path}: {len(unread)} checkpoint tensor(s) the engine does not use: {unread}")
        if self.streamed or self.cpu_layers:
            use_cuda_graph = False  # PCIe streaming / CPU layers run eagerly (copy stream, host round trips)
        if self.experts is not None:
            use_cuda_graph = False  # routing decides which experts run: host-synchronous per layer
            if expert_cache_mb is None:  # whatever the VRAM budget leaves after the dense weights and a workspace
                from runtime import hw  # P4-1b: placement default from the hardware profile (legacy 4 GB value here)
                budget = self.vram_budget if self.vram_budget is not None else \
                    hw.placement("python_moe_vram_budget_mib", hw.vram_usable_mib) * 2**20
                cache_mb = float(max(0, budget - torch.cuda.memory_allocated() - 400 * 2**20) / 2**20)  # hw-ok: workspace estimate (runtime constant)
            else:
                cache_mb = expert_cache_mb
            self.experts.finalize(int(cache_mb * 2**20), expert_policy)
        self.rope_cos, self.rope_sin = rope_tables(cfg, cfg.rope_theta, cfg.raw.get("rope_scaling"), max_len, device)
        # Gemma 3: the sliding-window layers use their own base and no scaling
        self.rope_local = rope_tables(cfg, cfg.local_rope_theta, None, max_len, device) if cfg.local_rope_theta else None
        self.scale = cfg.attn_scale if cfg.attn_scale is not None else 1.0 / math.sqrt(cfg.head_dim)
        # a device tensor made once: creating it inside _forward would copy from the host during CUDA-graph capture
        self.embed_scale = (torch.tensor(cfg.embed_scale, dtype=torch.float16, device=device)
                            if cfg.embed_scale != 1.0 else None)
        self.slot = 0                                    # active slot for the single-sequence API
        self.lens = [0] * n_slots                        # tokens held in each slot's KV cache
        self.tokens: List[List[int]] = [[] for _ in range(n_slots)]  # ...and which tokens (valid if len matches)
        self.use_cuda_graph = use_cuda_graph
        self._graphs: Dict[object, tuple] = {}  # rows-per-pass -> (graph, row_buf [3, n], logits_out)
        self._graph_pool = None
        self.load_seconds = time.perf_counter() - t0

    def _store(self) -> "ExpertStore":
        """The MoE expert store; only MoE models have one."""
        if self.experts is None:
            raise RuntimeError("this model has no MoE expert store")
        return self.experts

    # ------------------------------------------------------------------ loading
    def _tensors(self) -> Where:
        idx = os.path.join(self.path, "model.safetensors.index.json")
        if os.path.exists(idx):
            wm = {k: os.path.join(self.path, v) for k, v in json.load(open(idx))["weight_map"].items()}
        else:
            f = os.path.join(self.path, "model.safetensors")
            with safe_open(f, "pt") as h:
                wm = {k: f for k in h.keys()}
        out: Where = {}
        for k, v in wm.items():
            c = canonical_name(k)
            if c in out:  # two stored tensors under one name: one would be ignored without the audit seeing it
                raise ValueError(f"{self.path}: checkpoint tensors {k!r} and another both map to {c!r}")
            out[c] = v if c == k else (v, k)
        return out

    def _load(self, cfg: ModelConfig):
        where = self._ckpt = ReadTracker(self._tensors())
        handles: Dict[str, Any] = {}

        def get(name: str) -> torch.Tensor:
            return handles_get_cpu(where, handles, name).to(self.device)

        qc = json.load(open(os.path.join(self.path, "config.json"))).get("quantization_config") or {}
        self.gptq = qc.get("quant_method") == "gptq"
        if self.gptq:
            if qc.get("bits") != 4 or qc.get("desc_act"):
                raise ValueError("only 4-bit GPTQ checkpoints with desc_act=False are supported")
            gptq_group = qc["group_size"]
            if gptq_group % 64:
                raise ValueError(f"GPTQ group_size {gptq_group} must be a multiple of 64")
            zero_plus_one = qc.get("checkpoint_format", "gptq") == "gptq"  # original format stores zero - 1

        preq, preq_group = None, None
        if self.expert_weights:
            preq = safe_open(self.expert_weights, "pt", device="cpu")
            meta = preq.metadata() or {}
            if meta.get("bits") != "4":
                raise ValueError("pre-quantized expert file must be W4")
            preq_group = int(meta["group"])
            preq_keys = set(preq.keys())
            # quantized as W R (block Hadamard): every layer linear must see rotated inputs, including the W8 ones
            if meta.get("hadamard", "0") == "64":
                self.rot_sites = set(ROT_SITES)
        self.hadamard = bool(self.rot_sites)
        if self.hadamard and (cfg.num_experts or self.vram_budget is not None or self.cpu_share):
            raise ValueError("Hadamard-rotated weights: MoE, layer streaming and CPU layers are not supported")

        def lin(prefix: str, bias: bool = False, bits: Optional[int] = None,
                weight: Optional[torch.Tensor] = None, use_preq: bool = True,
                bias_t: Optional[torch.Tensor] = None) -> QLinear:
            if weight is not None:  # a slice of a fused projection (Phi-3 qkv_proj / gate_up_proj, GPT-NeoX qkv)
                if self.hadamard:
                    raise ValueError("Hadamard-rotated weights are not supported for fused projections")
                short = prefix.rsplit(".", 1)[-1].replace("_proj", "")
                g = self.group if weight.shape[1] % self.group == 0 else 64
                return QLinear(weight, bias_t, bits or self.bits_overrides.get(short, self.bits), g)
            # never the head / embedding table
            in_layer = prefix.startswith("model.layers.") and ROT_SITE_OF.get(prefix.rsplit(".", 1)[-1]) in self.rot_sites
            b = get(prefix + ".bias") if bias else None
            if use_preq and preq is not None and prefix + ".qweight" in preq_keys:  # GPTQ-calibrated experts / linears
                qw, sc, of = (preq.get_tensor(prefix + f).to(self.device) for f in (".qweight", ".scales", ".offsets"))
                # the source model's bias (Qwen2 q/k/v): a block-Hadamard rotation acts on the input side (x R)(W R)^T
                # = x W^T, so the output bias is unchanged
                assert preq_group is not None  # set together with preq
                out = QLinear.from_parts(qw, sc, of, b, 4, preq_group)
                out.rot = in_layer
                return out
            if cfg.qk_permute and (prefix + ".qweight" in where or (use_preq and preq is not None and
                                                                     prefix + ".qweight" in preq_keys)):
                raise ValueError("qk_permute on pre-quantized weights is not implemented")
            if prefix + ".qweight" in where:  # pre-quantized GPTQ: repack, never dequantize
                qw, s, off = repack_gptq(get(prefix + ".qweight"), get(prefix + ".qzeros"), get(prefix + ".scales"),
                                         zero_plus_one)
                return QLinear.from_parts(qw, s, off, b, 4, gptq_group)
            w = get(prefix + ".weight")
            if cfg.qk_permute and prefix.endswith(("self_attn.q_proj", "self_attn.k_proj")):
                w, b = qk_permute_rows(w, b, cfg.head_dim, cfg.qk_permute)
            if in_layer:
                w = hadamard_rotate(w.float()).to(w.dtype)
            short = prefix.rsplit(".", 1)[-1].replace("_proj", "")  # q, k, v, o, gate, up, down
            if ".shared_expert" in prefix:  # MoE shared expert(s): own override keys sh_gate / sh_up / sh_down
                short = "sh_" + short
            g = self.group if w.shape[1] % self.group == 0 else 64  # e.g. hidden 960 (SmolLM2) is not a multiple of 128
            out = QLinear(w, b, bits or self.bits_overrides.get(short, self.bits), g)
            out.rot = in_layer
            del w
            return out

        # 1. head first, while VRAM is empty (quantizing a 152k x 3.5k fp16 head needs ~1.1 GB of scratch)
        tied = cfg.tie_embeddings or "lm_head.weight" not in where
        # a tied model with a non-W8 head keeps a separate W8 table for the (exact) embedding lookup - the lookup kernel
        # reads W8 - and is converted as untied (tools/convert.py writes embed.* + lm_head.*)
        self.split_tied = tied and self.head_bits != 8
        self.lm_head = lin("model.embed_tokens" if tied else "lm_head", bits=self.head_bits)
        def norm(name: str) -> torch.Tensor:  # Gemma stores RMSNorm weights as w - 1
            w = get(name)
            return (1.0 + w.float()).half() if cfg.norm_offset else w.half()
        if not cfg.standard and (self.vram_budget is not None or self.cpu_share):
            raise ValueError(f"{cfg.model_type}: layer streaming / CPU layers support the Llama layout only")
        self.final_norm = norm("model.norm.weight")
        self.final_norm_b = get("model.norm.bias").half() if cfg.norm_kind == "layer" else None
        torch.cuda.empty_cache()
        # 2. layers: resident while they fit the budget, otherwise parked in pinned host RAM
        reserve = 400 * 2**20  # activations / workspace  # hw-ok: workspace estimate (runtime constant)
        if cfg.num_experts:
            from runtime.moe import ExpertStore
            self.experts = ExpertStore(cfg, self.device)
        self.layers: List[Layer] = []
        self.streamed: List[int] = []
        self.cpu_layers: List[int] = []
        stream_set, cpu_set = None, set()
        if cfg.mlp_bias and (cfg.fused or cfg.num_experts):  # neither path loads MLP biases: never drop them silently
            raise NotImplementedError("mlp_bias with fused or mixture-of-experts MLPs is not supported")
        for i in range(cfg.layers):
            p = f"model.layers.{i}."
            L = Layer()
            L.attn_out_norm = L.mlp_out_norm = None
            L.ssm = None
            if cfg.mamba_layers and cfg.mamba_layers[i] and cfg.model_type in ("mamba", "mamba2"):  # norm + mixer
                m = p + "mixer."
                L.in_norm, L.post_norm = norm(p + "input_layernorm.weight"), None
                f32 = lambda n: get(m + n).float()  # noqa: E731, B023
                L.ssm = {"in_proj": lin(m + "in_proj"), "out_proj": lin(m + "out_proj"),
                         "conv_w": f32("conv1d.weight")[:, 0], "conv_b": f32("conv1d.bias"),
                         "A": -torch.exp(f32("A_log")), "D": f32("D")}
                if cfg.model_type == "mamba":
                    L.ssm.update(x_proj=lin(m + "x_proj"), dt_w=f32("dt_proj.weight"), dt_b=f32("dt_proj.bias"))
                else:  # Mamba-2: dt bias per head, gated RMSNorm over the inner width
                    L.ssm.update(dt_b=f32("dt_bias"), norm=f32("norm.weight"))
                for a_ in ("q", "k", "v", "o", "gate", "up", "down", "q_norm", "k_norm", "router", "q_a", "q_a_norm",
                           "q_b", "kv_a", "kv_a_norm", "w_uk", "w_uv", "sh_gate", "sh_up", "sh_down", "sh_router"):
                    setattr(L, a_, None)
                L.host, L.cpu = None, None
                self.layers.append(L)
                continue
            if cfg.model_type == "jamba":  # input_layernorm -> mixer (attention or Mamba) -> pre_ff_layernorm -> MLP / MoE
                L.in_norm, L.post_norm = norm(p + "input_layernorm.weight"), norm(p + "pre_ff_layernorm.weight")
                if cfg.mamba_layers[i]:
                    m = p + "mamba."
                    f32 = lambda n: get(m + n).float()  # noqa: E731, B023
                    L.ssm = {"in_proj": lin(m + "in_proj"), "out_proj": lin(m + "out_proj"), "x_proj": lin(m + "x_proj"),
                             "conv_w": f32("conv1d.weight")[:, 0], "conv_b": f32("conv1d.bias"),
                             "dt_w": f32("dt_proj.weight"), "dt_b": f32("dt_proj.bias"),
                             "A": -torch.exp(f32("A_log")), "D": f32("D"),
                             "dt_norm": f32("dt_layernorm.weight"), "b_norm": f32("b_layernorm.weight"),
                             "c_norm": f32("c_layernorm.weight")}
            elif cfg.norm_layout in ("pre", "parallel"):
                L.in_norm = norm(p + "input_layernorm.weight")
                L.post_norm = norm(p + "post_attention_layernorm.weight")
            elif cfg.norm_layout == "sandwich":  # Gemma 2/3
                L.in_norm = norm(p + "input_layernorm.weight")
                L.attn_out_norm = norm(p + "post_attention_layernorm.weight")
                L.post_norm = norm(p + "pre_feedforward_layernorm.weight")
                L.mlp_out_norm = norm(p + "post_feedforward_layernorm.weight")
            else:  # OLMo 2: norms on the branch outputs only
                L.in_norm = L.post_norm = None
                L.attn_out_norm = norm(p + "post_attention_layernorm.weight")
                L.mlp_out_norm = norm(p + "post_feedforward_layernorm.weight")
            L.in_norm_b = L.post_norm_b = None
            if cfg.norm_kind == "layer":  # LayerNorm's shift
                L.in_norm_b = get(p + "input_layernorm.bias").half()
                L.post_norm_b = get(p + "post_attention_layernorm.bias").half()
            if L.ssm is not None:  # Jamba Mamba layer: no attention projections
                pass
            elif cfg.model_type == "gpt_neox":  # query_key_value [heads x (q|k|v) x D, hidden]: per head, not blocks
                nh, d_ = cfg.heads, cfg.head_dim
                w = get(p + "self_attn.query_key_value.weight").view(nh, 3, d_, -1)
                b = get(p + "self_attn.query_key_value.bias").view(nh, 3, d_)
                for j, nm in enumerate(("q", "k", "v")):
                    setattr(L, nm, lin(p + f"self_attn.{nm}_proj", weight=w[:, j].reshape(nh * d_, -1).contiguous(),
                                       bias_t=b[:, j].reshape(nh * d_).contiguous()))
                del w, b
            elif cfg.fused:  # Phi-3: qkv_proj [(H + 2 KVH) D, hidden]
                w = get(p + "self_attn.qkv_proj.weight")
                nq, nk = cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim
                L.q = lin(p + "self_attn.q_proj", weight=w[:nq])
                L.k = lin(p + "self_attn.k_proj", weight=w[nq:nq + nk])
                L.v = lin(p + "self_attn.v_proj", weight=w[nq + nk:])
                del w
            elif cfg.kv_lora_rank:  # MLA
                a_ = p + "self_attn."
                L.k = L.v = None
                if cfg.q_lora_rank:
                    L.q = None
                    L.q_a, L.q_a_norm, L.q_b = lin(a_ + "q_a_proj"), norm(a_ + "q_a_layernorm.weight"), lin(a_ + "q_b_proj")
                else:
                    L.q, L.q_a, L.q_a_norm, L.q_b = lin(a_ + "q_proj"), None, None, None
                L.kv_a, L.kv_a_norm = lin(a_ + "kv_a_proj_with_mqa"), norm(a_ + "kv_a_layernorm.weight")
                # kv_b [H (nope + v), rank] stays fp16 and is absorbed: attention runs on the latent cache
                w = get(a_ + "kv_b_proj.weight").half().view(cfg.heads, cfg.qk_nope + cfg.v_head_dim, cfg.kv_lora_rank)
                L.w_uk, L.w_uv = w[:, :cfg.qk_nope].contiguous(), w[:, cfg.qk_nope:].contiguous()
                del w
            else:
                L.q = lin(p + "self_attn.q_proj", cfg.qkv_bias)
                L.k = lin(p + "self_attn.k_proj", cfg.qkv_bias)
                L.v = lin(p + "self_attn.v_proj", cfg.qkv_bias)
            if not cfg.kv_lora_rank:
                L.q_a = L.q_a_norm = L.q_b = L.kv_a = L.kv_a_norm = L.w_uk = L.w_uv = None
            L.sh_gate = L.sh_up = L.sh_down = L.sh_router = None
            L.o = lin(p + "self_attn.o_proj", cfg.o_bias) if L.ssm is None else None
            has_qk = cfg.qk_norm or cfg.qk_head_norm
            L.q_norm = norm(p + "self_attn.q_norm.weight") if has_qk else None
            L.k_norm = norm(p + "self_attn.k_norm.weight") if has_qk else None
            ffn = p + ("feed_forward." if cfg.model_type == "jamba" else "mlp.")
            if cfg.num_experts and cfg.moe_layers[i]:  # MoE: router stays resident, experts go to the ExpertStore
                mix = cfg.model_type == "mixtral"  # block_sparse_moe, experts w1 (gate) / w3 (up) / w2 (down)
                m = p + "block_sparse_moe." if mix else ffn
                L.router = get(m + ("router.weight" if cfg.model_type == "jamba" else "gate.weight")).half()
                self._store().routers[i] = L.router
                L.gate = L.up = L.down = None
                names = {"gate": "w1", "up": "w3", "down": "w2"} if mix else {n: n + "_proj" for n in ("gate", "up", "down")}
                for e in range(cfg.num_experts):
                    self._store().add(i, e, {n: lin(f"{m}experts.{e}.{w}") for n, w in names.items()})
                if cfg.shared_expert:  # resident on the GPU next to the router
                    ds = cfg.model_type == "deepseek_v2"  # shared_experts (plural), no gate
                    sh = m + ("shared_experts." if ds else "shared_expert.")
                    L.sh_gate, L.sh_up, L.sh_down = (lin(f"{sh}{n}_proj") for n in ("gate", "up", "down"))
                    L.sh_router = None if ds else get(m + "shared_expert_gate.weight").half()
            elif not cfg.mlp_gated:  # GPT-NeoX: up -> activation -> down, biases always
                L.router = L.gate = None
                L.up = lin(ffn + "up_proj", True)
                L.down = lin(ffn + "down_proj", True)
            elif cfg.fused:  # Phi-3: gate_up_proj [2 I, hidden], gate first
                L.router = None
                w = get(p + "mlp.gate_up_proj.weight")
                L.gate = lin(p + "mlp.gate_proj", weight=w[:cfg.intermediate])
                L.up = lin(p + "mlp.up_proj", weight=w[cfg.intermediate:])
                del w
                L.down = lin(p + "mlp.down_proj")
            else:
                L.router = None
                L.gate = lin(ffn + "gate_proj", cfg.mlp_bias)
                L.up = lin(ffn + "up_proj", cfg.mlp_bias)
                L.down = lin(ffn + "down_proj", cfg.mlp_bias)
            L.host, L.cpu = None, None
            if self.vram_budget is not None and stream_set is None:
                # decide once, from layer 0's size (decoder layers are uniform): how many can stay resident, and
                # which ones stream. Interleaving spreads the streamed layers so PCIe transfers overlap the resident
                # layers' compute for the whole pass instead of only its tail.
                layer_bytes = sum(t.numel() * t.element_size() for _, _, t in L.tensors())
                free = self.vram_budget - torch.cuda.memory_allocated() - reserve  # layer 0 already counted
                n_res = 1 + int(free // layer_bytes)
                if n_res < cfg.layers:
                    n_res = 1 + int((free - 2 * layer_bytes) // layer_bytes)  # two staging slots for PCIe streaming
                n_stream = max(0, cfg.layers - max(1, n_res))  # non-resident layers (CPU-computed or streamed)
                if not n_stream:
                    stream_set = set()
                elif self.interleave:
                    stream_set = {min(cfg.layers - 1, int((j + 0.5) * cfg.layers / n_stream)) for j in range(n_stream)}
                    stream_set.discard(0)
                    extra = [x for x in range(cfg.layers - 1, 0, -1) if x not in stream_set]
                    while len(stream_set) < n_stream:
                        stream_set.add(extra.pop(0))
                else:
                    stream_set = set(range(cfg.layers - n_stream, cfg.layers))
                # of the non-resident layers, compute `cpu_share` on the CPU (from RAM) and stream the rest over
                # PCIe; alternating them lets the copy engine fetch the next streamed layer while the CPU works
                order = sorted(stream_set)
                n_cpu = round(self.cpu_share * len(order))
                cpu_set = {x for j, x in enumerate(order) if int((j + 1) * n_cpu / max(1, len(order))) >
                           int(j * n_cpu / max(1, len(order)))}
                stream_set -= cpu_set
                # red-team 14.1: CPU layers and the streaming slots carry dense projections only. An MoE layer on the
                # CPU, or as the slots' template, crashed the load; a streamed MoE layer's shared expert was dropped.
                moe = {x for x in stream_set | cpu_set if cfg.num_experts and cfg.moe_layers[x]}
                if moe & cpu_set or (stream_set and (min(stream_set) in moe or (moe and cfg.shared_expert))):
                    raise NotImplementedError("mixture-of-experts layers cannot be CPU-computed or PCIe-streamed "
                                              "here; raise vram_budget_mb or set cpu_share=0")
            if cpu_set and i in cpu_set:
                L.cpu = {}
                for a in Layer.LINEARS:
                    ql = getattr(L, a)
                    w, sc, of = to_cpu_layout(ql.qweight, ql.scales, ql.offsets, ql.bits)
                    L.cpu[a] = (w, sc, of, ql.bias.float().cpu() if ql.bias is not None else None, ql.group)
                L.host = {(a, f): t.cpu().pin_memory() for a, f, t in L.tensors()}  # for prefill passes
                for a in Layer.LINEARS:
                    setattr(L, a, None)
                self.cpu_layers.append(i)
            if stream_set and i in stream_set:
                L.host = {(a, f): t.cpu().pin_memory() for a, f, t in L.tensors()}
                for a in Layer.LINEARS:
                    setattr(L, a, None)
                self.streamed.append(i)
            self.layers.append(L)
            torch.cuda.empty_cache()
        if self.streamed or self.cpu_layers:
            self._init_streaming()
        # 3. embeddings: tied -> rows come from the quantized head; untied -> W8 on GPU, or fp16 rows gathered
        #    on the CPU when layers are being streamed (VRAM is the scarce resource then)
        if tied and not self.split_tied:
            self.embed_table, self.embed_cpu = self.lm_head, None
        elif self.split_tied and not (self.streamed or self.cpu_layers):  # never the (W4) GPTQ head from --prequant
            self.embed_table, self.embed_cpu = lin("model.embed_tokens", bits=8, use_preq=False), None
        elif self.streamed or self.cpu_layers:
            self.embed_table = None
            self.embed_cpu = handles_get_cpu(where, handles, "model.embed_tokens.weight").half().pin_memory()
        else:
            self.embed_table, self.embed_cpu = lin("model.embed_tokens", bits=8), None
        handles.clear()
        torch.cuda.empty_cache()

    def _init_streaming(self):
        """Two GPU staging slots shaped like one layer; streamed layers are copied in on a separate stream."""
        first = (self.streamed or self.cpu_layers)[0]
        tmpl = self.layers[first].host
        self.slots = []
        for _ in range(2):
            S = Layer()
            for a in Layer.LINEARS:
                parts = {f: (tmpl[(a, f)].to(self.device) if (a, f) in tmpl else None) for f in QLinear.TENSORS}
                bits = 4 if self.gptq else self.bits_overrides.get(a, self.bits)
                group = self._stored_group(tmpl, a, bits)  # a GPTQ group, or lin()'s fallback 64 (red-team 14.3)
                setattr(S, a, QLinear.from_parts(parts["qweight"], parts["scales"], parts["offsets"], parts["bias"],
                                                 bits, group))
            self.slots.append(S)
        self.copy_stream = torch.cuda.Stream()
        self.slot_ready = [torch.cuda.Event() for _ in range(2)]
        self.slot_free = [torch.cuda.Event() for _ in range(2)]
        for e in self.slot_free:
            e.record()

    def _stored_group(self, host: Dict, a: str, bits: int) -> int:
        """The group the layer's weights were quantized with: K / scale rows (qweight holds 32 / bits values per row)."""
        K = host[(a, "qweight")].shape[0] * (32 // bits)
        return K // host[(a, "scales")].shape[0]

    def _prefetch(self, k: int):
        """Copy the k-th layer of this pass's stream order into slot k % 2 (waits until that slot's last use)."""
        if k >= len(self._stream_order):
            return
        slot = k % 2
        host = self.layers[self._stream_order[k]].host
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.slot_free[slot])
            S = self.slots[slot]
            for (a, f), t in host.items():
                getattr(getattr(S, a), f).copy_(t, non_blocking=True)
            self.slot_ready[slot].record(self.copy_stream)

    def weight_bytes(self) -> int:
        """Bytes of quantized weights (resident + streamed), excluding CPU-side fp16 embeddings."""
        n = 0
        for L in self.layers:
            if L.cpu is not None:
                n += sum(t.numel() * t.element_size() for e in L.cpu.values() for t in e[:3])
            elif L.host is not None:
                n += sum(t.numel() * t.element_size() for t in L.host.values())
            else:
                n += sum(getattr(L, a).nbytes() for a in Layer.LINEARS if getattr(L, a) is not None)
        n += self.lm_head.nbytes()
        if self.embed_table is not None and self.embed_table is not self.lm_head:
            n += self.embed_table.nbytes()
        return n

    # ------------------------------------------------------------------ forward
    def _norm(self, x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor]) -> torch.Tensor:
        """RMSNorm, or LayerNorm with its bias (GPT-NeoX): the shared kernels the native runtime runs (one block per row,
        so a row's result does not depend on the row count)."""
        if self.cfg.norm_kind != "layer":
            return rms_norm(x, w, self.cfg.eps)
        if b is None:
            raise ValueError("LayerNorm without its bias")
        return carthage_qlinear.layer_norm(x.contiguous(), w.contiguous(), b.contiguous(), self.cfg.eps)

    def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return rope_rotate(x, cos, sin)

    def _mamba(self, L: "Layer", h: torch.Tensor, li: int, start: int) -> torch.Tensor:
        """Mamba-1 mixer (transformers' MambaMixer.slow_forward) for rows at positions start.. of the active slot:
        in_proj -> (x, gate); causal depthwise conv over [state, x] + SiLU; x_proj -> (dt, B, C); dt = softplus(dt_proj);
        h_t = exp(A dt_t) h_{t-1} + dt_t B_t x_t, y_t = C_t . h_t + D x_t; y * SiLU(gate) -> out_proj. The conv window
        and h carry across passes (fp32); a sequence starting at 0 starts from zero state."""
        cfg, P = self.cfg, L.ssm
        I, N, R = cfg.ssm_inner, cfg.ssm_state, cfg.ssm_dt_rank
        cs, sh = self.conv_state[li], self.ssm_h[li]
        assert cs is not None and sh is not None  # allocated for every Mamba layer
        conv, hs = cs[self.slot], sh[self.slot]
        if start == 0:
            conv.zero_()
            hs.zero_()
        if cfg.model_type == "mamba2":
            return self._mamba2(P, h, conv, hs)
        xz = P["in_proj"](h).float()                                       # [S, 2I]
        x, z = xz[:, :I], xz[:, I:]
        seq = torch.cat([conv, x.t()], 1)                                    # [I, K-1+S]
        xc = F.silu(F.conv1d(seq[None], P["conv_w"][:, None], P["conv_b"], groups=I)[0]).t()  # [S, I]
        conv.copy_(seq[:, seq.shape[1] - conv.shape[1]:])
        p = P["x_proj"](xc.half()).float()                                   # [S, R + 2N]
        dt, B, C = p[:, :R], p[:, R:R + N], p[:, R + N:]
        if "dt_norm" in P:  # Jamba: RMSNorm on dt, B and C after x_proj
            rn = lambda v, w: v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + cfg.eps) * w  # noqa: E731
            dt, B, C = rn(dt, P["dt_norm"]), rn(B, P["b_norm"]), rn(C, P["c_norm"])
        dt = F.softplus(dt @ P["dt_w"].t() + P["dt_b"])                     # [S, I]
        ys = []
        for t in range(xc.shape[0]):
            hs.mul_(torch.exp(P["A"] * dt[t, :, None])).add_(dt[t, :, None] * B[t][None, :] * xc[t, :, None])
            ys.append(hs @ C[t])
        y = (torch.stack(ys) + xc * P["D"]) * F.silu(z)
        return P["out_proj"](y.half())

    def _mamba2(self, P: dict, h: torch.Tensor, conv: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
        """Mamba-2 mixer (transformers' Mamba2Mixer, token-by-token recurrence of its cached path): in_proj -> (z, xBC,
        dt); causal depthwise conv over [state, xBC] + SiLU; x [H, P], B / C per group; dt = clamp(softplus(dt + b));
        h[k] = exp(dt_k A_k) h[k] + dt_k x_k (x) B_g(k); y_k = h[k] C_g(k) + D_k x_k; rmsnorm(y * SiLU(z)) w -> out_proj."""
        cfg = self.cfg
        I, N, H, G = cfg.ssm_inner, cfg.ssm_state, cfg.ssm_heads, cfg.ssm_groups
        Pd = I // H
        proj = P["in_proj"](h).float()                                     # [S, I + (I + 2GN) + H]
        z, xbc, dt = proj[:, :I], proj[:, I:2 * I + 2 * G * N], proj[:, 2 * I + 2 * G * N:]
        seq = torch.cat([conv, xbc.t()], 1)
        xbc = F.silu(F.conv1d(seq[None], P["conv_w"][:, None], P["conv_b"], groups=seq.shape[0])[0]).t()
        conv.copy_(seq[:, seq.shape[1] - conv.shape[1]:])
        x, B, C = xbc[:, :I].view(-1, H, Pd), xbc[:, I:I + G * N].view(-1, G, N), xbc[:, I + G * N:].view(-1, G, N)
        B, C = B.repeat_interleave(H // G, 1), C.repeat_interleave(H // G, 1)  # [S, H, N]
        dt = F.softplus(dt + P["dt_b"]).clamp(*cfg.ssm_dt_limit)            # [S, H]
        st = hs.view(H, Pd, N)
        ys = []
        for t in range(x.shape[0]):
            st.mul_(torch.exp(dt[t] * P["A"])[:, None, None]).add_(dt[t][:, None, None] * x[t][:, :, None] * B[t][:, None, :])
            ys.append(torch.einsum("hpn,hn->hp", st, C[t]) + P["D"][:, None] * x[t])
        y = torch.stack(ys).reshape(-1, I) * F.silu(z)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + cfg.eps) * P["norm"]
        return P["out_proj"](y.half())

    def _rope_pairs(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """RoPE on (even, odd) pairs (DeepSeek-V2's complex rotation); x [S, heads, D], cos/sin [S, D] as cat(f, f)."""
        c, s_ = cos[:, None, :x.shape[-1] // 2].float(), sin[:, None, :x.shape[-1] // 2].float()
        x0, x1 = x.float()[..., 0::2], x.float()[..., 1::2]
        return torch.stack([x0 * c - x1 * s_, x0 * s_ + x1 * c], -1).flatten(-2)

    def _mla(self, L: "Layer", h: torch.Tensor, li: int, start: int, S: int, rows, cos: torch.Tensor,
             sin: torch.Tensor) -> torch.Tensor:
        """Multi-head latent attention with absorbed kv_b: scores = (q_nope W_uk) . c_t + q_rope . k_rope_t, output
        = (softmax . c) W_uv, all over the latent cache; fp32 math. Returns [S, heads * v_head_dim] fp16."""
        cfg = self.cfg
        H, dn, dr, R = cfg.heads, cfg.qk_nope, cfg.qk_rope, cfg.kv_lora_rank
        a = None if REFERENCE_MATH else carthage_qlinear.quantize_per_token(h, "attn" in self.rot_sites)
        if L.q_a is not None:
            q = L.q_b(rms_norm(_proj(L.q_a, h, a), L.q_a_norm, MLA_NORM_EPS))
        else:
            q = _proj(L.q, h, a)
        q = q.view(S, H, dn + dr)
        kv = _proj(L.kv_a, h, a)
        c = rms_norm(kv[:, :R].contiguous(), L.kv_a_norm, MLA_NORM_EPS)
        if not REFERENCE_MATH:  # the shared kernels (kernels/carthage_mla.cu): the native runtime runs the same code
            if rows is not None:
                slot, pos = rows
            else:
                pos = torch.arange(start, start + S, device=h.device)
                slot = torch.full_like(pos, self.slot)
            carthage_qlinear.mla_cache_write(c, kv.contiguous(), self.rope_cos, self.rope_sin, slot, pos,
                                             self.k_cache[li], cfg.rope_interleave)
            att = carthage_qlinear.mla_attention(q.contiguous(), self.rope_cos, self.rope_sin, self.k_cache[li],
                                                 L.w_uk, L.w_uv, slot, pos, self.scale, cfg.rope_interleave)
            return att.view(S, H * cfg.v_head_dim)
        # reference math (fp32 einsum over the same latent cache): the oracle the kernels are checked against
        rope = self._rope_pairs if cfg.rope_interleave else (lambda x, co, si: self._rope(x.float(), co.float(), si.float()))
        q_pe = rope(q[..., dn:], cos, sin)                       # [S, H, dr] fp32
        k_pe = rope(kv[:, None, R:], cos, sin)[:, 0]            # [S, dr]
        cache = self.k_cache[li][self.slot]                     # [max_len, R + dr]
        cache[start:start + S, :R] = c
        cache[start:start + S, R:] = k_pe.half()
        T = start + S
        C, Kr = cache[:T, :R].float(), cache[:T, R:].float()
        q_lat = torch.einsum("shd,hdr->shr", q[..., :dn].float(), L.w_uk.float())
        scores = (torch.einsum("shr,tr->sht", q_lat, C) + torch.einsum("shd,td->sht", q_pe, Kr)) * self.scale
        pos = torch.arange(start, T, device=h.device)
        causal = torch.arange(T, device=h.device)[None, :] <= pos[:, None]  # [S, T]
        p = torch.softmax(scores.masked_fill(~causal[:, None, :], float("-inf")), -1)
        out = torch.einsum("shr,hvr->shv", torch.einsum("sht,tr->shr", p, C), L.w_uv.float())
        return out.reshape(S, H * cfg.v_head_dim).half()

    def _forward(self, ids: torch.Tensor, start: int, rows: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                 last_only: bool = False, tree_pos: Optional[torch.Tensor] = None,
                 tree_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """ids: [S]. Writes KV of the active slot at positions [start, start+S). Returns logits [S, vocab] (or
        [1, vocab]), fp32.
        Batched / graph-safe mode: rows = (slot [S], pos [S]) device tensors give every row its own KV slot and
        position (start is ignored); row i attends to positions 0..pos[i] of its slot.
        Tree verification: tree_pos [S] gives each node's RoPE position, tree_mask [S, S] which new nodes each node
        may attend to (its ancestors and itself); all cached tokens before `start` are always visible."""
        cfg = self.cfg
        S = ids.shape[0]
        H, KVH, D = cfg.heads, cfg.kv_heads, cfg.head_dim
        if self.embed_cpu is not None:
            x = self.embed_cpu.index_select(0, ids.cpu()).to(self.device, non_blocking=True)
        else:
            assert self.embed_table is not None  # None only when the table lives on the CPU (embed_cpu)
            x = self.embed_table.embed(ids)
        if self.embed_scale is not None:  # Gemma: sqrt(hidden) in the activation dtype; Granite: embedding_multiplier
            x = x * self.embed_scale
        # CPU layers compute small batches (decode / verification) from RAM; larger batches (prefill) are
        # compute-bound on the CPU, so those layers are streamed to the GPU like the others for this pass.
        use_cpu = S <= self.cpu_max_rows
        self._stream_order = [i for i, L in enumerate(self.layers)
                              if L.host is not None and not (use_cpu and L.cpu is not None)]
        if self._stream_order:
            self._prefetch(0)
            self._prefetch(1)
        k_streamed = 0
        if rows is None and tree_mask is None and S <= 16:
            # small eager passes (decode / verification without CUDA graphs: streamed, CPU-layer and MoE models) use
            # the per-row attention kernel too, so a token's result does not depend on how many rows share its pass
            # (PyTorch SDPA picks different kernels for 1 row and for a masked multi-row block)
            t = torch.tensor([[self.slot] * S, list(range(start, start + S))], dtype=torch.long).to(self.device)
            rows = (t[0], t[1])
        if rows is not None:  # graph-safe: slots and positions live on the device
            row_slot, positions = rows
            cos, sin = self.rope_cos.index_select(0, positions), self.rope_sin.index_select(0, positions)
        elif tree_pos is not None:
            cos, sin = self.rope_cos.index_select(0, tree_pos), self.rope_sin.index_select(0, tree_pos)
        else:
            cos, sin = self.rope_cos[start:start + S], self.rope_sin[start:start + S]
        cos_l = sin_l = None
        if self.rope_local is not None:
            lc, ls = self.rope_local
            if rows is not None:
                cos_l, sin_l = lc.index_select(0, positions), ls.index_select(0, positions)
            elif tree_pos is not None:
                cos_l, sin_l = lc.index_select(0, tree_pos), ls.index_select(0, tree_pos)
            else:
                cos_l, sin_l = lc[start:start + S], ls[start:start + S]
        # MoE early-exit self-draft: only the first `draft_layers` layers run; the skipped layers' routers are applied
        # to the last hidden state so their experts can be prefetched for the verification pass
        exit_at = self.experts.draft_layers if (self.experts is not None and self.experts.restricted) else None
        for li, L in enumerate(self.layers):
            if self._capture_hidden is not None:
                self._capture_hidden.append(x)
            if exit_at is not None and li >= exit_at:
                self._store().prefetch_skipped(li, self.layers, x)
                A = self._store().exit_adapter.get(exit_at)  # learned map to the last layer's residual stream
                if A is not None:
                    x = x + (x.float() @ A).half()
                break
            norms = L
            on_cpu = use_cpu and L.cpu is not None
            streamed_now = L.host is not None and not on_cpu
            if streamed_now:  # streamed layer: wait for its weights, compute from the staging slot
                slot = k_streamed % 2
                torch.cuda.current_stream().wait_event(self.slot_ready[slot])
                L = self.slots[slot]
            window = cfg.windows[li] if cfg.windows else 0
            lcos, lsin = (cos_l, sin_l) if (cos_l is not None and sin_l is not None and window) else (cos, sin)
            h = self._norm(x, norms.in_norm, norms.in_norm_b) if norms.in_norm is not None else x
            if L.ssm is not None:  # Mamba mixer; Jamba follows it with an MLP / MoE, pure Mamba has none
                x = x + self._mamba(L, h, li, start)
                if norms.router is None and L.gate is None:
                    continue
                h = rms_norm(x, norms.post_norm, cfg.eps)
                if norms.router is not None:
                    x = x + self._store().forward(li, norms.router, h)
                else:
                    a = None if REFERENCE_MATH else carthage_qlinear.quantize_per_token(h, "mlp" in self.rot_sites)
                    x = x + L.down(F.silu(_proj(L.gate, h, a)) * _proj(L.up, h, a))
                continue
            if cfg.kv_lora_rank:
                att = self._mla(L, h, li, start, S, rows, cos, sin)
            elif on_cpu:  # CPU-computed layer: projections run from RAM, attention stays on the GPU
                qp, kp, vp = _cpu_proj(norms.cpu, ("q", "k", "v"), h)
                q, k, v = self._rope(qp.view(S, H, D), cos, sin), self._rope(kp.view(S, KVH, D), cos, sin), \
                    vp.view(S, KVH, D)
            else:
                a = None if REFERENCE_MATH else carthage_qlinear.quantize_per_token(h, "attn" in self.rot_sites)
                qp, kp = _proj(L.q, h, a), _proj(L.k, h, a)
                if cfg.qk_norm:  # OLMoE / OLMo 2: RMSNorm over the whole projection, before the head split
                    qp, kp = rms_norm(qp, norms.q_norm, cfg.eps), rms_norm(kp, norms.k_norm, cfg.eps)
                elif cfg.qk_head_norm:  # Qwen3 / Gemma 3: RMSNorm over each head
                    qp = rms_norm(qp.view(S * H, D), norms.q_norm, cfg.eps)
                    kp = rms_norm(kp.view(S * KVH, D), norms.k_norm, cfg.eps)
                q = self._rope(qp.view(S, H, D), lcos, lsin)
                k = self._rope(kp.view(S, KVH, D), lcos, lsin)
                v = _proj(L.v, h, a).view(S, KVH, D)
            if cfg.kv_lora_rank:
                pass
            elif rows is not None:
                kc, vc = self.k_cache[li], self.v_cache[li]
                assert vc is not None  # only MLA (kv_lora_rank, handled above) has no V cache
                kc.permute(0, 2, 1, 3).index_put_((row_slot, positions), k)  # [NS, L, KVH, D] view
                vc.permute(0, 2, 1, 3).index_put_((row_slot, positions), v)
                att = carthage_qlinear.decode_attention(q.view(S, H, D), kc, vc, row_slot, positions,
                                                        self.scale, window, cfg.attn_softcap).view(S, H * D)
            else:
                vl = self.v_cache[li]
                assert vl is not None  # only MLA (handled above) has no V cache
                kc, vc = self.k_cache[li][self.slot], vl[self.slot]
                kc[:, start:start + S] = k.transpose(0, 1)
                vc[:, start:start + S] = v.transpose(0, 1)
                T = start + S
                qh = q.transpose(0, 1).unsqueeze(0)  # [1, H, S, D]
                kh, vh = kc[:, :T].unsqueeze(0), vc[:, :T].unsqueeze(0)
                if window or cfg.attn_softcap:  # sliding window / soft-capping: explicit attention (prefill, trees)
                    att = self._attention_ext(qh, kh, vh, start, window, cfg.attn_softcap, tree_mask, tree_pos)
                elif tree_mask is not None:
                    mask = torch.cat([torch.ones(S, start, dtype=torch.bool, device=ids.device), tree_mask], 1)
                    att = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=self.scale, enable_gqa=True)
                elif start == 0:
                    att = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=self.scale, enable_gqa=True)
                else:  # new tokens attend to all cached tokens + causally among themselves
                    mask = torch.ones(S, T, dtype=torch.bool, device=ids.device).tril(diagonal=start)
                    att = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=self.scale, enable_gqa=True)
                att = att[0].transpose(0, 1).reshape(S, H * D)
            if on_cpu:
                x = x + _cpu_proj(norms.cpu, ("o",), att)[0]
                h = rms_norm(x, norms.post_norm, cfg.eps)
                x = x + _cpu_mlp(norms.cpu, h)
            elif norms.router is not None:  # MoE layer
                x = x + L.o(att)
                h = rms_norm(x, norms.post_norm, cfg.eps)
                y = self._store().forward(li, norms.router, h)
                if L.sh_gate is not None:  # Qwen2-MoE shared expert: sigmoid(h . w_gate) * mlp(h)
                    a = None if REFERENCE_MATH else carthage_qlinear.quantize_per_token(h, "mlp" in self.rot_sites)
                    sh = L.sh_down(F.silu(_proj(L.sh_gate, h, a)) * _proj(L.sh_up, h, a))
                    y = y + (sh if L.sh_router is None else  # DeepSeek: ungated
                             (sh.float() * carthage_qlinear.gate_sigmoid(h, L.sh_router)[:, None]).half())
                x = x + y
            elif not cfg.mlp_gated:  # GPT-NeoX: x + attn(ln1(x)) + mlp(ln2(x)), or sequential
                y_attn = L.o(att)
                if cfg.norm_layout == "parallel":
                    h2 = self._norm(x, norms.post_norm, norms.post_norm_b)
                else:
                    x = x + y_attn
                    h2 = self._norm(x, norms.post_norm, norms.post_norm_b)
                a = None if REFERENCE_MATH else carthage_qlinear.quantize_per_token(h2, "mlp" in self.rot_sites)
                u = _proj(L.up, h2, a)
                y = L.down(carthage_qlinear.gelu_erf(u.contiguous()) if cfg.act == "gelu" else F.silu(u))
                x = (y + y_attn) + x if cfg.norm_layout == "parallel" else x + y  # transformers' summation order
            elif cfg.standard:
                x = x + L.o(att)
                h = rms_norm(x, norms.post_norm, cfg.eps)
                a = None if REFERENCE_MATH else carthage_qlinear.quantize_per_token(h, "mlp" in self.rot_sites)
                mlp = F.silu(_proj(L.gate, h, a)) * _proj(L.up, h, a)
                x = x + L.down(mlp)
            else:  # generic layout: optional branch-output norms, residual scale, GELU gate
                y = L.o(att)
                if norms.attn_out_norm is not None:
                    y = rms_norm(y, norms.attn_out_norm, cfg.eps)
                x = x + (y * cfg.residual_scale if cfg.residual_scale != 1.0 else y)
                h = self._norm(x, norms.post_norm, norms.post_norm_b) if norms.post_norm is not None else x
                a = None if REFERENCE_MATH else carthage_qlinear.quantize_per_token(h, "mlp" in self.rot_sites)
                g = _proj(L.gate, h, a)
                g = F.gelu(g, approximate="tanh") if cfg.act == "gelu_tanh" else F.silu(g)
                y = L.down(g * _proj(L.up, h, a))
                if norms.mlp_out_norm is not None:
                    y = rms_norm(y, norms.mlp_out_norm, cfg.eps)
                x = x + (y * cfg.residual_scale if cfg.residual_scale != 1.0 else y)
            if streamed_now:  # release the slot and start fetching the layer two streamed steps ahead
                self.slot_free[slot].record()
                self._prefetch(k_streamed + 2)
                k_streamed += 1
        if self._capture_hidden is not None:
            self._capture_hidden.append(x)
        if last_only:
            x = x[-1:]
        x = self._norm(x, self.final_norm, self.final_norm_b)
        logits = self.lm_head(x).float()
        if cfg.logits_div != 1.0:
            logits = logits / cfg.logits_div
        if cfg.final_softcap:
            logits = torch.tanh(logits / cfg.final_softcap) * cfg.final_softcap
        return logits

    def _attention_ext(self, qh, kh, vh, start: int, window: int, softcap: float, tree_mask, tree_pos) -> torch.Tensor:
        """Attention with a sliding window and/or tanh soft-capping, fp32 softmax. qh [1, H, S, D], kh/vh
        [1, KVH, T, D] (T = start + S). Returns [1, H, S, D] fp16."""
        H, S, T = qh.shape[1], qh.shape[2], kh.shape[2]
        rep = H // kh.shape[1]
        k = kh.repeat_interleave(rep, 1).float()
        v = vh.repeat_interleave(rep, 1).float()
        sc = (qh.float() @ k.transpose(-1, -2)) * self.scale  # [1, H, S, T]
        if softcap:
            sc = torch.tanh(sc / softcap) * softcap
        t = torch.arange(T, device=qh.device)
        if tree_mask is not None:  # cached tokens always visible, new nodes by the tree mask
            allow = torch.cat([torch.ones(S, start, dtype=torch.bool, device=qh.device), tree_mask], 1)
            qpos = tree_pos
            kpos = torch.cat([torch.arange(start, device=qh.device), tree_pos])
        else:
            qpos = torch.arange(start, start + S, device=qh.device)
            kpos = t
            allow = kpos[None, :] <= qpos[:, None]
        if window:
            allow = allow & (kpos[None, :] > qpos[:, None] - window)
        sc = sc.masked_fill(~allow, float("-inf"))
        return (torch.softmax(sc, -1) @ v).half()

    # ------------------------------------------------------------------ public API
    @property
    def seq_len(self) -> int:
        return self.lens[self.slot]

    @seq_len.setter
    def seq_len(self, n: int):
        self.lens[self.slot] = n
        del self.tokens[self.slot][n:]  # if n grew without tokens (direct _forward use), the record stays invalid

    def select(self, slot: int):
        """Makes `slot` the active sequence for prefill/decode/verify/generate."""
        assert 0 <= slot < self.n_slots
        self.slot = slot

    def reset(self):
        self.seq_len = 0

    def cached_prefix(self, ids: List[int], slot: Optional[int] = None) -> int:
        """Length of the longest prefix of ids whose KV the slot already holds."""
        s = self.slot if slot is None else slot
        have = self.tokens[s]
        if len(have) != self.lens[s]:
            return 0
        n = 0
        for a, b in zip(have, ids, strict=False):
            if a != b:
                break
            n += 1
        return n

    @torch.inference_mode()
    def prefill_cached(self, ids: List[int], chunk: int = 512) -> torch.Tensor:
        """Like reset() + prefill(ids), but keeps the KV of the longest prefix the active slot already holds
        (prefix cache). At least the last token is recomputed, to produce its logits. Sets self.reused."""
        if not ids:  # before n = -1 reaches rollback()
            raise ValueError("empty prompt")
        n = min(self.cached_prefix(ids), len(ids) - 1)
        self.rollback(n)
        self.reused = n
        return self.prefill(ids[n:], chunk)

    @torch.inference_mode()
    def prefill(self, ids: List[int], chunk: int = 512) -> torch.Tensor:
        """Appends ids to the sequence; returns logits of the last position [vocab]."""
        if not ids:
            raise ValueError("empty prompt")
        if self.seq_len + len(ids) > self.max_len:
            raise ValueError(f"context overflow: {self.seq_len + len(ids)} > max_len {self.max_len}")
        t = torch.tensor(ids, dtype=torch.long, device=self.device)
        logits = None
        for s in range(0, len(ids), chunk):
            logits = self._forward(t[s:s + chunk], self.seq_len, last_only=True)
            self.lens[self.slot] += min(chunk, len(ids) - s)
        self.tokens[self.slot].extend(ids)
        assert logits is not None  # ids is not empty: the loop ran
        return logits[-1]

    @torch.inference_mode()
    def verify(self, ids: List[int]) -> torch.Tensor:
        """Runs len(ids) tokens in one pass (speculative verification); returns logits [len(ids), vocab].
        The caller must call rollback() to discard rejected positions."""
        if not ids:
            raise ValueError("empty verification")
        if self.seq_len + len(ids) > self.max_len:
            raise ValueError("context overflow")
        if self.use_cuda_graph and len(ids) <= MAX_GRAPH_TOKENS:
            logits = self._replay(ids)
        else:
            logits = self._forward(torch.tensor(ids, dtype=torch.long, device=self.device), self.seq_len)
        self.lens[self.slot] += len(ids)
        self.tokens[self.slot].extend(ids)
        return logits

    @torch.inference_mode()
    def verify_tree(self, ids: List[int], parents: List[int]) -> torch.Tensor:
        """Verifies a token tree in one pass. ids[0] is the current (not yet consumed) token and the root
        (parents[0] = -1); every other node's parent has a smaller index. Returns logits [len(ids), vocab]:
        row i predicts the token after node i. Follow with commit_path()."""
        if self.cfg.kv_lora_rank or any(self.cfg.mamba_layers):  # MLA ignores tree_pos / tree_mask; Mamba scans
            raise NotImplementedError("tree verification needs standard attention")  # nodes as one sequence
        n = len(ids)
        if n == 0 or len(parents) != n:
            raise ValueError("verify_tree: need one parent per node")
        if self.seq_len + n > self.max_len:
            raise ValueError("context overflow")
        depth, anc = [0] * n, torch.zeros(n, n, dtype=torch.bool)
        for i, p in enumerate(parents):
            if (i == 0 and p != -1) or (i > 0 and not 0 <= p < i):
                raise ValueError("verify_tree: the root's parent is -1 and parents must precede their children")
            if i > 0:
                depth[i] = depth[p] + 1
                anc[i] = anc[p]
            anc[i, i] = True
        start = self.seq_len
        self._tree = (start, n, list(ids), list(parents))
        dev = self.device
        return self._forward(torch.tensor(ids, dtype=torch.long, device=dev), start,
                             tree_pos=torch.tensor([start + d for d in depth], device=dev), tree_mask=anc.to(dev))

    def commit_path(self, path: List[int]):
        """Keeps the root-to-leaf node indices `path` (starting with 0) from the last verify_tree: moves their KV
        entries to consecutive positions and discards every other node."""
        if self._tree is None:
            raise ValueError("commit_path: no verify_tree pass to commit")
        start, n, ids, parents = self._tree
        # a root-to-node chain of the verified tree: any other path would keep KV computed under different ancestors
        if not (path and path[0] == 0 and all(0 <= i < n for i in path) and
                all(parents[c] == p for p, c in zip(path, path[1:], strict=False))):  # round-2: not an assert, `python -O` drops those
            raise ValueError("commit_path: not a root-to-node path of the tree")
        src = torch.tensor([start + i for i in path], device=self.device)
        if any(i != d for d, i in enumerate(path)):
            for kc, vc in zip(self.k_cache, self.v_cache, strict=True):
                assert vc is not None  # verify_tree refuses MLA, the only layout without a V cache
                kc, vc = kc[self.slot], vc[self.slot]
                kc[:, start:start + len(path)] = kc.index_select(1, src)
                vc[:, start:start + len(path)] = vc.index_select(1, src)
        self.seq_len = start  # truncates the token record, then records the kept path
        self.lens[self.slot] = start + len(path)
        self.tokens[self.slot].extend(ids[i] for i in path)
        self._tree = None

    def rollback(self, new_len: int):
        """Discards positions >= new_len (stale KV entries are overwritten before they are read again). Recurrent
        (Mamba) state cannot be truncated: it is rebuilt by re-running the kept tokens from zero (cost ~ new_len)."""
        assert 0 <= new_len <= self.seq_len
        if any(self.cfg.mamba_layers) and new_len < self.seq_len:
            kept = self.tokens[self.slot][:new_len]
            assert len(kept) == new_len, "token record incomplete: cannot rebuild the recurrent state"
            self.seq_len = 0
            if kept:
                self.prefill(kept)  # start 0 zeroes the state, then replays the kept tokens
            return
        self.seq_len = new_len

    @torch.inference_mode()
    def decode(self, token: int) -> torch.Tensor:
        """Appends one token; returns next-token logits [vocab]."""
        if self.seq_len >= self.max_len:
            raise ValueError("context overflow")
        if not self.use_cuda_graph:
            logits = self._forward(torch.tensor([token], device=self.device), self.seq_len)[0]
        else:
            logits = self._replay([token])[0]
        self.lens[self.slot] += 1
        self.tokens[self.slot].append(token)
        return logits

    @torch.inference_mode()
    def step(self, batch: List[Tuple[int, List[int]]]) -> torch.Tensor:
        """One batched pass over several sequences: batch = [(slot, tokens)], each slot at most once. Every slot's
        tokens are appended at its current length (one token = decode, several = speculative verification).
        Returns logits [total tokens, vocab] in batch order; advance/rollback per slot like verify()."""
        if not batch:
            raise ValueError("empty batch")
        ids, slots, pos = [], [], []
        seen = set()
        for slot, toks in batch:
            assert 0 <= slot < self.n_slots and slot not in seen and toks, "each slot once, with >= 1 token"
            seen.add(slot)
            if self.lens[slot] + len(toks) > self.max_len:
                raise ValueError(f"context overflow in slot {slot}")
            ids += toks
            slots += [slot] * len(toks)
            pos += range(self.lens[slot], self.lens[slot] + len(toks))
        if any(self.cfg.mamba_layers):  # recurrent state is per slot and _mamba runs one sequence: one pass per slot
            cur, outs = self.slot, []
            for slot, toks in batch:
                self.slot = slot
                outs.append(self._forward(torch.tensor(toks, dtype=torch.long, device=self.device), self.lens[slot]))
            self.slot = cur
            logits = torch.cat(outs)
        elif self.use_cuda_graph and len(ids) <= MAX_GRAPH_TOKENS:
            logits = self._replay_rows(ids, slots, pos)
        else:
            t = torch.tensor([ids, slots, pos], dtype=torch.long, device=self.device)
            logits = self._forward(t[0], 0, rows=(t[1], t[2]))
        for slot, toks in batch:
            self.lens[slot] += len(toks)
            self.tokens[slot].extend(toks)
        return logits

    def _replay(self, ids: List[int]) -> torch.Tensor:
        """Runs len(ids) tokens of the active slot at seq_len through a CUDA graph."""
        return self._replay_rows(ids, [self.slot] * len(ids), list(range(self.seq_len, self.seq_len + len(ids))))

    def _replay_rows(self, ids: List[int], slots: List[int], pos: List[int]) -> torch.Tensor:
        """Runs rows (token, slot, position) through the CUDA graph captured for that row count."""
        n = len(ids)
        if n not in self._graphs:
            self._capture(n)
        graph, row_buf, out = self._graphs[n]
        row_buf.copy_(torch.tensor([ids, slots, pos], dtype=torch.long), non_blocking=True)
        graph.replay()
        return out

    def _scratch_kv(self, n: int):
        """Graph warm-up really executes and writes KV at slot 0, positions [max_len - n, max_len). Those rows may
        belong to a live sequence (graphs are captured lazily, mid-serving), so save them for _restore_kv."""
        if self.cfg.kv_lora_rank:  # MLA runs eager (no graphs) and its cache is [slots, T, R], not [slots, KVH, T, D]
            raise NotImplementedError("graph warm-up KV save: MLA has no decode graphs")
        saved = []
        for k, v in zip(self.k_cache, self.v_cache, strict=True):
            assert v is not None  # only MLA has no V cache
            saved.append((k[0, :, -n:].clone(), v[0, :, -n:].clone()))
        return saved

    def _restore_kv(self, saved, n: int):
        for (ks, vs), k, v in zip(saved, self.k_cache, self.v_cache, strict=True):
            assert v is not None  # _scratch_kv refuses MLA, the only layout without a V cache
            k[0, :, -n:] = ks
            v[0, :, -n:] = vs

    def _capture(self, n: int):
        # Warm-up writes KV at the last n positions of slot 0; they are restored afterwards (see _scratch_kv).
        saved = self._scratch_kv(n)
        row_buf = torch.zeros(3, n, dtype=torch.long, device=self.device)
        row_buf[2] = torch.arange(self.max_len - n, self.max_len, device=self.device)

        def fwd():
            return self._forward(row_buf[0], 0, rows=(row_buf[1], row_buf[2]))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # warm-up allocations outside the graph
            for _ in range(2):
                fwd()
        torch.cuda.current_stream().wait_stream(s)
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()  # graphs never run concurrently: share memory
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            out = fwd()
        self._restore_kv(saved, n)
        self._graphs[n] = (graph, row_buf, out)

    @torch.inference_mode()
    def draft_chain(self, token: int, k: int) -> Tuple[List[int], List[int]]:
        """Greedy-decodes k tokens starting from `token` (appended at seq_len) in ONE CUDA-graph launch: each step's
        argmax is fed to the next step on the device, so there is a single host sync. Returns (tokens, runner-ups)
        and advances seq_len by k (the k-th proposal itself is not consumed, exactly like k decode() calls)."""
        if k < 1:  # the graph path cannot capture an empty chain
            raise ValueError(f"draft_chain: k must be >= 1, got {k}")
        if self.seq_len + k > self.max_len:
            raise ValueError("context overflow")
        if not self.use_cuda_graph or self.streamed:
            props, alts = [], []
            for _ in range(k):
                top = self.decode(token).topk(2).indices.tolist()
                token = top[0]
                props.append(top[0])
                alts.append(top[1])
            return props, alts
        key = ("chain", k)
        if key not in self._graphs:
            self._capture_chain(k)
        graph, row_buf, out = self._graphs[key]
        row_buf.copy_(torch.tensor([token, self.slot, self.seq_len], dtype=torch.long), non_blocking=True)
        graph.replay()
        top = out.tolist()  # [k, 2]
        props = [t[0] for t in top]
        self.lens[self.slot] += k
        self.tokens[self.slot].extend([token] + props[:k - 1])
        return props, [t[1] for t in top]

    def _capture_chain(self, k: int):
        saved = self._scratch_kv(k)  # warm-up writes slot 0, positions [max_len - k, max_len): restore afterwards
        row_buf = torch.tensor([0, 0, self.max_len - k], dtype=torch.long, device=self.device)  # token, slot, pos
        tok_buf, slot_buf, pos_buf = row_buf[0:1], row_buf[1:2], row_buf[2:3]  # scratch positions (see _capture)

        def chain():
            tok, outs = tok_buf, []
            for step in range(k):
                logits = self._forward(tok, 0, rows=(slot_buf, pos_buf + step))[0]
                top = logits.topk(2).indices
                outs.append(top)
                tok = top[:1]
            return torch.stack(outs)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                chain()
        torch.cuda.current_stream().wait_stream(s)
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            out = chain()
        self._restore_kv(saved, k)
        self._graphs[("chain", k)] = (graph, row_buf, out)

    @torch.inference_mode()
    def generate(self, ids: List[int], max_new_tokens: int = 128, temperature: float = 0.0, top_p: float = 1.0,
                 top_k: int = 0, repetition_penalty: float = 1.0, stop_ids: Optional[set] = None,
                 seed: Optional[int] = None) -> Iterator[int]:
        """Fresh sequence: prefill ids, then yield sampled tokens until a stop id or max_new_tokens.
        seed=None samples with torch's fixed default generator seed: unseeded sampling is reproducible by design."""
        stop_ids = set(self.cfg.eos_token_ids) if stop_ids is None else stop_ids
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)
        self.reset()
        logits = self.prefill(ids)
        history = list(ids)
        for _ in range(max_new_tokens):
            tok = sample(logits, history, temperature, top_p, top_k, repetition_penalty, gen)
            if tok in stop_ids:
                return
            yield tok
            history.append(tok)
            if self.seq_len >= self.max_len:
                return
            logits = self.decode(tok)


def sample(logits: torch.Tensor, history: List[int], temperature: float, top_p: float, top_k: int,
           repetition_penalty: float, gen: Optional[torch.Generator] = None) -> int:
    if not (math.isfinite(temperature) and temperature >= 0.0 and math.isfinite(top_p) and 0.0 < top_p <= 1.0
            and math.isfinite(repetition_penalty) and repetition_penalty > 0.0 and top_k >= 0):
        raise ValueError("need finite temperature >= 0, 0 < top_p <= 1, finite repetition_penalty > 0, top_k >= 0")
    logits = logits.float()
    if repetition_penalty != 1.0 and history:
        idx = torch.tensor(sorted(set(history)), device=logits.device)  # every id, as native/sampling.h and HF (N5 G173)
        vals = logits[idx]
        logits = logits.clone()
        logits[idx] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, -1)
    if top_p < 1.0:
        sp, si = probs.sort(descending=True)
        keep = sp.cumsum(0) - sp < top_p
        probs = torch.zeros_like(probs).scatter_(0, si[keep], sp[keep])
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=gen))


# ---------------------------------------------------------------------- the float oracle (no quantisation)
DELTANET_L2_EPS = 1e-6  # transformers' l2norm default inside the delta rule: a constant of the reference, not a config field
_ST_FLOAT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}


class FloatCheckpoint:
    """A checkpoint's float tensors under the engine's canonical names, in their stored dtype, read one tensor (or a
    few rows of one) at a time with plain file reads: no shard is mapped, so nothing but what is asked for is held."""

    def __init__(self, path: str):
        self.where: Dict[str, Tuple[str, int, str, Tuple[int, ...]]] = {}  # name -> (file, offset, dtype, shape)
        for f in sorted(os.listdir(path)):
            if not f.endswith(".safetensors"):
                continue
            full = os.path.join(path, f)
            with open(full, "rb") as h:
                n = int.from_bytes(h.read(8), "little")
                if n > os.path.getsize(full):
                    raise ValueError(f"{full}: header length {n} beyond the file")
                head = json.loads(h.read(n))
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                c = canonical_name(k)
                if c in self.where:
                    raise ValueError(f"{path}: checkpoint tensors {k!r} and another both map to {c!r}")
                a, b = v["data_offsets"]
                shape = tuple(int(s) for s in v["shape"])
                if v["dtype"] not in _ST_FLOAT or b - a != math.prod(shape) * _ST_FLOAT[v["dtype"]].itemsize:
                    raise ValueError(f"{full}: {k}: not a float tensor of its stated size ({v['dtype']}, {shape})")
                self.where[c] = (full, 8 + n + a, v["dtype"], shape)

    def get(self, name: str, rows: Optional[List[int]] = None) -> torch.Tensor:
        """The tensor, or its given rows ([len(rows), ...]: embedding rows without the table)."""
        full, off, dt, shape = self.where[name]
        dtype = _ST_FLOAT[dt]
        row = math.prod(shape[1:]) * dtype.itemsize
        spans = [(off, math.prod(shape) * dtype.itemsize)] if rows is None else [(off + r * row, row) for r in rows]
        if rows is not None and not all(0 <= r < shape[0] for r in rows):
            raise IndexError(f"{name}: row outside [0, {shape[0]})")
        buf = bytearray(sum(n for _, n in spans))
        view, at = memoryview(buf), 0
        with open(full, "rb") as h:
            for o, n in spans:
                h.seek(o)
                if h.readinto(view[at:at + n]) != n:
                    raise ValueError(f"{full}: {name}: short read")
                at += n
        if not buf:
            return torch.empty(shape if rows is None else (0,) + shape[1:], dtype=dtype)
        return torch.frombuffer(buf, dtype=dtype).view(shape if rows is None else (len(rows),) + shape[1:])


def moe_route_ref(h: torch.Tensor, router: torch.Tensor, k: int, norm: bool, scale: float = 1.0):
    """carthage_qlinear.moe_route's contract in plain torch, any dtype: softmax over every expert, the k largest
    probabilities (descending), divided by their sum when `norm`, times `scale`. Returns (indices [S, k], weights)."""
    w, idx = torch.topk(torch.softmax(h @ router.T, -1), k, -1)
    if norm:
        w = w / w.sum(-1, keepdim=True)
    return idx, (w * scale if scale != 1.0 else w)


def deltanet_mix(P: Dict[str, torch.Tensor], h: torch.Tensor, S: torch.Tensor, conv: torch.Tensor,
                 cfg: ModelConfig) -> torch.Tensor:
    """Gated DeltaNet mixer (transformers' torch_recurrent_gated_delta_rule after causal_conv1d_update).
    h [n, hidden]: the normed input. State, updated in place: S [value heads, key dim, value dim] and conv
    [conv channels, kernel - 1] (the last pre-activation q | k | v rows). P: the mixer's tensors in h.dtype.
    Per token: qkv = SiLU(causal depthwise conv, no bias); q, k L2-normalised per key head (q also / sqrt(key dim)),
    each key head serving value_heads / key_heads value heads; S decays by exp(-exp(A_log) * softplus(a + dt_bias)),
    takes the rank-1 write k (v - S^T k) sigmoid(b), and is read with q. The output norm is RMS with the stored
    weight as the gain (no 1 +), then times SiLU(z): norm first, gate second (Mamba-2's gated norm is the reverse)."""
    n, KH, VH, DK, DV = h.shape[0], cfg.dn_key_heads, cfg.dn_value_heads, cfg.dn_key_dim, cfg.dn_value_dim
    kd = KH * DK
    pre = h @ P["qkv"].T                                          # [n, 2 kd + VH DV], order q | k | v
    z = (h @ P["z"].T).view(n, VH, DV)
    beta = torch.sigmoid(h @ P["b"].T)                            # [n, VH] write strength
    decay = (-P["A_log"].exp() * F.softplus(h @ P["a"].T + P["dt_bias"])).exp()  # [n, VH] in (0, 1]
    win = torch.cat([conv, pre.T], 1)                             # [channels, kernel - 1 + n], oldest first
    conv.copy_(win[:, n:])
    qkv = F.silu((win.unfold(1, cfg.dn_conv, 1) * P["conv"][:, None, :]).sum(-1)).T  # tap kernel - 1 = this token

    def l2(x):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + DELTANET_L2_EPS)
    q = l2(qkv[:, :kd].view(n, KH, DK)).repeat_interleave(VH // KH, dim=1) * DK ** -0.5
    k = l2(qkv[:, kd:2 * kd].view(n, KH, DK)).repeat_interleave(VH // KH, dim=1)
    v = qkv[:, 2 * kd:].view(n, VH, DV)
    out = []
    for t in range(n):
        S.mul_(decay[t][:, None, None])
        delta = (v[t] - torch.einsum("hkv,hk->hv", S, k[t])) * beta[t][:, None]  # what the decayed state misses
        S.add_(k[t][:, :, None] * delta[:, None, :])
        out.append(torch.einsum("hkv,hk->hv", S, q[t]))           # read with the updated state
    o = rms_norm_ref(torch.stack(out), P["norm"], cfg.eps) * F.silu(z)
    return o.reshape(n, VH * DV) @ P["out"].T


class FloatOracle:
    """The unquantised reference of a model: fp32 or fp64 math on the checkpoint's own float weights, on the CPU or a
    GPU, one sequence. It runs on ModelConfig's attributes and the shared blocks (rms_norm, rope_tables / rope_rotate,
    moe_route_ref, deltanet_mix). Implemented: pre-norm layers whose mixer is a Gated DeltaNet or attention with
    per-head q / k norms, (partial) RoPE and an optional output gate, each followed by routed experts plus a gated
    shared expert; every other option is refused at load.
    Weights are read on first use and kept in their stored dtype (bf16: half the fp32 bytes), cast when used. Of a
    layer's experts only the routed ones are ever read. ram_budget_mb: when a pass enters a layer, the least recently
    used other layers are dropped until the kept weights fit (None: keep everything read)."""

    def __init__(self, model: str, dtype: torch.dtype = torch.float32, max_len: int = 4096, device: str = "cpu",
                 n_layers: Optional[int] = None, ram_budget_mb: Optional[float] = None):
        """n_layers: run only the first n layers, then the final norm and the head (stage gates on a truncated stack)."""
        if dtype not in (torch.float32, torch.float64):  # the reference runs the recurrence, norms and router in fp32
            raise ValueError(f"FloatOracle runs in float32 or float64, not {dtype}")
        self.path = resolve_model_path(model)
        self.cfg = cfg = ModelConfig.from_dir(self.path)
        refused = [name for name, on in (
            ("a layout other than pre-norm RMS / SiLU", cfg.norm_layout != "pre" or cfg.norm_kind != "rms" or cfg.act != "silu"),
            ("scaled embeddings / residuals / logits / softmax", cfg.embed_scale != 1.0 or cfg.residual_scale != 1.0
             or cfg.logits_div != 1.0 or cfg.attn_scale is not None),
            ("soft-capping", cfg.attn_softcap or cfg.final_softcap), ("sliding windows", any(cfg.windows)),
            ("biases", cfg.qkv_bias or cfg.o_bias or cfg.mlp_bias), ("fused projections", cfg.fused),
            ("MLA", cfg.kv_lora_rank), ("Mamba layers", any(cfg.mamba_layers)), ("whole-projection q / k norm", cfg.qk_norm),
            ("attention without q / k head norms", not cfg.qk_head_norm), ("no RoPE / interleaved RoPE", cfg.no_rope or cfg.rope_interleave),
            ("dense MLP layers", not (cfg.num_experts and all(cfg.moe_layers))), ("no gated shared expert", not cfg.shared_expert),
            ("tied embeddings", cfg.tie_embeddings), ("a weight transform", cfg.qk_permute)) if on]
        if refused:
            raise NotImplementedError(f"FloatOracle does not implement: {', '.join(refused)}")
        self.dtype, self.device, self.max_len = dtype, device, max_len
        self.n_layers = cfg.layers if n_layers is None else n_layers
        self.ram_budget = None if ram_budget_mb is None else ram_budget_mb * 2**20
        self.ckpt = FloatCheckpoint(self.path)
        unknown = sorted(set(self.ckpt.where) - self._names())
        unknown = [k for k in unknown if not any(p.fullmatch(k) for p, _ in UNREAD_OK)]
        missing = sorted(self._names(routed=False) - set(self.ckpt.where))
        if unknown or missing:  # never run a model with weights the oracle ignores, or without one it needs
            raise ValueError(f"{self.path}: {len(unknown)} tensor(s) the oracle does not use {unknown[:8]}, "
                             f"{len(missing)} it needs and the checkpoint lacks {missing[:8]}")
        dn = cfg.deltanet_layers or (False,) * cfg.layers

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=device)
        # KV per attention layer [KVH, max_len, D]; per DeltaNet layer the recurrent state instead (see deltanet_mix)
        self.k_cache: List[Optional[torch.Tensor]] = [None if d else zeros(cfg.kv_heads, max_len, cfg.head_dim) for d in dn]
        self.v_cache: List[Optional[torch.Tensor]] = [None if d else zeros(cfg.kv_heads, max_len, cfg.head_dim) for d in dn]
        self.dn_S: List[Optional[torch.Tensor]] = [
            zeros(cfg.dn_value_heads, cfg.dn_key_dim, cfg.dn_value_dim) if d else None for d in dn]
        self.dn_conv: List[Optional[torch.Tensor]] = [
            zeros(2 * cfg.dn_key_heads * cfg.dn_key_dim + cfg.dn_value_heads * cfg.dn_value_dim, cfg.dn_conv - 1)
            if d else None for d in dn]
        self.rope_cos, self.rope_sin = rope_tables(cfg, cfg.rope_theta, cfg.raw.get("rope_scaling"), max_len, device, dtype)
        self.scale = 1.0 / math.sqrt(cfg.head_dim)
        self.len = 0                 # tokens held (KV rows written, recurrent state advanced)
        self.tokens: List[int] = []
        self._kept: "OrderedDict[int, Dict[str, torch.Tensor]]" = OrderedDict()  # layer (-1: norm, head) -> tensors
        self.kept_bytes = 0
        # analysis hook: list collecting each layer's input residual stream, then the last output
        self._capture_hidden: Optional[List[torch.Tensor]] = None
        # analysis hook: per layer pass, (layer, the stream after the mixer, routed expert ids, their weights)
        self._capture_layer: Optional[List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]] = None
        self._torn = False           # a pass failed part-way: see _forward

    def _names(self, routed: bool = True) -> Set[str]:
        """Every tensor name the oracle reads (routed=False: without the experts, which are read only when routed)."""
        cfg = self.cfg
        names = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
        mlp = ("gate_proj", "up_proj", "down_proj")
        for i in range(cfg.layers):
            p = f"model.layers.{i}."
            own = ["input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate.weight",
                   "mlp.shared_expert_gate.weight"] + [f"mlp.shared_expert.{m}.weight" for m in mlp]
            if cfg.deltanet_layers and cfg.deltanet_layers[i]:
                own += ["linear_attn." + s for s in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight",
                                                     "in_proj_a.weight", "dt_bias", "A_log", "conv1d.weight",
                                                     "norm.weight", "out_proj.weight")]
            else:
                own += [f"self_attn.{s}.weight" for s in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")]
            if routed:
                own += [f"mlp.experts.{e}.{m}.weight" for e in range(cfg.num_experts) for m in mlp]
            names.update(p + s for s in own)
        return names

    # ------------------------------------------------------------------ weights
    def _enter(self, li: int) -> None:
        """Marks layer li as the one in use; drops the least recently used others while over the budget."""
        self._kept.setdefault(li, {})
        self._kept.move_to_end(li)
        while self.ram_budget is not None and self.kept_bytes > self.ram_budget and len(self._kept) > 1:
            _, gone = self._kept.popitem(last=False)
            self.kept_bytes -= sum(t.numel() * t.element_size() for t in gone.values())

    def _t(self, li: int, name: str, gain: bool = False) -> torch.Tensor:
        """Layer li's tensor (li -1: a model-level name) in the working dtype; gain: a norm weight, 1 + w if stored so."""
        kept = self._kept.setdefault(li, {})
        if name not in kept:
            kept[name] = t = self.ckpt.get(name if li < 0 else f"model.layers.{li}.{name}").to(self.device)
            self.kept_bytes += t.numel() * t.element_size()
        w = kept[name].to(self.dtype)
        return 1.0 + w if gain and self.cfg.norm_offset else w

    def _mlp(self, li: int, p: str, h: torch.Tensor) -> torch.Tensor:
        return (F.silu(h @ self._t(li, p + "gate_proj.weight").T) * (h @ self._t(li, p + "up_proj.weight").T)) \
            @ self._t(li, p + "down_proj.weight").T

    # ------------------------------------------------------------------ forward
    def layer(self, li: int, x: torch.Tensor, start: int) -> torch.Tensor:
        """One layer on x [n, hidden] at positions start .. start + n - 1; writes its KV rows / advances its state."""
        cfg = self.cfg
        n, H, KVH, D = x.shape[0], cfg.heads, cfg.kv_heads, cfg.head_dim
        self._enter(li)
        h = rms_norm_ref(x, self._t(li, "input_layernorm.weight", gain=True), cfg.eps)
        if cfg.deltanet_layers and cfg.deltanet_layers[li]:
            S, conv = cast(torch.Tensor, self.dn_S[li]), cast(torch.Tensor, self.dn_conv[li])
            if start == 0:  # a fresh sequence
                S.zero_()
                conv.zero_()
            P = {k: self._t(li, "linear_attn." + s) for k, s in (
                ("qkv", "in_proj_qkv.weight"), ("z", "in_proj_z.weight"), ("b", "in_proj_b.weight"),
                ("a", "in_proj_a.weight"), ("dt_bias", "dt_bias"), ("A_log", "A_log"), ("out", "out_proj.weight"))}
            P["conv"] = self._t(li, "linear_attn.conv1d.weight")[:, 0, :]
            P["norm"] = self._t(li, "linear_attn.norm.weight")  # the gain itself: never 1 + w
            x = x + deltanet_mix(P, h, S, conv, cfg)
        else:
            qp = h @ self._t(li, "self_attn.q_proj.weight").T
            gate = None
            if cfg.attn_gate:  # rows per head: [query D | gate D]
                qp = qp.view(n, H, 2 * D)
                qp, gate = qp[..., :D], qp[..., D:].reshape(n, H * D)
            q = rms_norm_ref(qp.view(n, H, D), self._t(li, "self_attn.q_norm.weight", gain=True), cfg.eps)
            k = rms_norm_ref((h @ self._t(li, "self_attn.k_proj.weight").T).view(n, KVH, D),
                         self._t(li, "self_attn.k_norm.weight", gain=True), cfg.eps)
            cos, sin = self.rope_cos[start:start + n], self.rope_sin[start:start + n]
            q, k = rope_rotate(q, cos, sin), rope_rotate(k, cos, sin)
            v = (h @ self._t(li, "self_attn.v_proj.weight").T).view(n, KVH, D)
            kc, vc = cast(torch.Tensor, self.k_cache[li]), cast(torch.Tensor, self.v_cache[li])
            kc[:, start:start + n] = k.transpose(0, 1)
            vc[:, start:start + n] = v.transpose(0, 1)
            T = start + n  # new tokens attend to all cached tokens + causally among themselves
            mask = torch.ones(n, T, dtype=torch.bool, device=x.device).tril(diagonal=start)
            att = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), kc[:, :T].unsqueeze(0),
                                                 vc[:, :T].unsqueeze(0), attn_mask=mask, scale=self.scale, enable_gqa=True)
            att = att[0].transpose(0, 1).reshape(n, H * D)
            if gate is not None:
                att = att * torch.sigmoid(gate)
            x = x + att @ self._t(li, "self_attn.o_proj.weight").T
        h = rms_norm_ref(x, self._t(li, "post_attention_layernorm.weight", gain=True), cfg.eps)
        idx, w = moe_route_ref(h, self._t(li, "mlp.gate.weight"), cfg.experts_per_tok, cfg.norm_topk_prob, cfg.routed_scale)
        if self._capture_layer is not None:
            self._capture_layer.append((li, x, idx, w))
        y = torch.zeros_like(h)
        for e in idx.unique().tolist():  # ascending expert order, as ExpertStore.forward accumulates
            rows, col = (idx == e).nonzero(as_tuple=True)
            y.index_add_(0, rows, w[rows, col][:, None] * self._mlp(li, f"mlp.experts.{e}.", h[rows]))
        y = y + torch.sigmoid(h @ self._t(li, "mlp.shared_expert_gate.weight").T) * self._mlp(li, "mlp.shared_expert.", h)
        return x + y

    def _forward(self, ids: List[int], last_only: bool = False) -> torch.Tensor:
        """Appends ids to the sequence; logits [len(ids), vocab] (or [1, vocab]) in the working dtype."""
        start = self.len
        if not ids or start + len(ids) > self.max_len:
            raise ValueError(f"{len(ids)} token(s) at position {start}: empty, or beyond max_len {self.max_len}")
        if self._torn:
            raise RuntimeError("FloatOracle: an earlier pass failed part-way; reset() (prefill / forward) or "
                               "restore_state() before continuing")
        x = self.ckpt.get("model.embed_tokens.weight", rows=list(ids)).to(self.device, self.dtype)
        # A layer that raises leaves the DeltaNet layers before it advanced by these tokens (their state is updated in
        # place) while len is not: continuing would apply the tokens twice. The sequence is refused until its state is
        # rebuilt from zero (reset) or from a snapshot (restore_state); the KV rows written above len are overwritten.
        self._torn = True
        for li in range(self.n_layers):
            if self._capture_hidden is not None:
                self._capture_hidden.append(x)
            x = self.layer(li, x, start)
        if self._capture_hidden is not None:
            self._capture_hidden.append(x)
        self.len, self.tokens = start + len(ids), self.tokens + list(ids)
        self._torn = False
        self._enter(-1)
        x = rms_norm_ref(x[-1:] if last_only else x, self._t(-1, "model.norm.weight", gain=True), self.cfg.eps)
        return x @ self._t(-1, "lm_head.weight").T

    # ------------------------------------------------------------------ the engine's single-sequence API
    @property
    def seq_len(self) -> int:
        return self.len

    def reset(self) -> None:
        self.len, self.tokens, self._torn = 0, [], False  # position 0 zeroes each DeltaNet layer's state

    def forward(self, ids: List[int]) -> torch.Tensor:
        """Teacher-forced logits [len(ids), vocab] of a fresh sequence."""
        self.reset()
        return self._forward(ids)

    def prefill(self, ids: List[int]) -> torch.Tensor:
        """Fresh sequence; logits [vocab] of the last position."""
        self.reset()
        return self._forward(ids, last_only=True)[0]

    def decode(self, token: int) -> torch.Tensor:
        return self._forward([token], last_only=True)[0]


def snapshot_state(eng: FloatOracle) -> dict:
    """What a later restore_state needs: the position and tokens, and a copy of S and the conv buffer of every
    DeltaNet layer. KV rows are not copied: the cache is append-only, so the rows below the position stay valid."""
    return {"len": eng.len, "tokens": list(eng.tokens),
            "S": [None if s is None else s.clone() for s in eng.dn_S],
            "conv": [None if c is None else c.clone() for c in eng.dn_conv]}


def restore_state(eng: FloatOracle, snap: dict) -> None:
    """Rewinds eng to the snapshot. Refused when the sequence no longer starts with the snapshot's tokens: the KV rows
    below its position would then belong to another sequence."""
    n = snap["len"]
    if n > eng.len or eng.tokens[:n] != snap["tokens"]:
        raise ValueError("restore_state: the engine's sequence does not extend the snapshot's")
    for li, (s, c) in enumerate(zip(snap["S"], snap["conv"], strict=True)):
        if s is not None:
            cast(torch.Tensor, eng.dn_S[li]).copy_(s)
            cast(torch.Tensor, eng.dn_conv[li]).copy_(c)
    eng.len, eng.tokens, eng._torn = n, list(snap["tokens"]), False
