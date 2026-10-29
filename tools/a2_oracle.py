#!/usr/bin/env python3
"""ROADMAP A2 (structural gate): the engine's graph against transformers, independent of the converter.

Fixtures are tiny random checkpoints whose every quantized tensor is exactly representable in the engine's W8 format
(per output row a power-of-two scale s and integer codes q in [-127, 127], with |q| = 127 at the start of every
64-wide input block, so absmax / 127 = s exactly; norms and biases fp16-exact). Quantization is then lossless, and
transformers running the *original* checkpoint computes with the very weights the engine runs: no weight mapping, no
converter code on the reference side. The engine runs in REFERENCE_MATH (fp32 matmuls on the dequantized weights,
no activation quantization), so what is left is the graph (wiring, positions, masks, norms, multipliers) plus fp16
activations and fp16 RoPE tables.

Compared per family and fixture, on fixed prompts: the full forward (`verify` from an empty cache), a chunked prefill
followed by `verify` of the rest, and token-by-token `decode` - each against transformers' full forward in fp32 with
eager attention. The bound (stated as a bound, never as exactness):
  max over positions of max |logit diff| / std(reference logits) <= FLOOR_FACTOR x the same measure for transformers'
  own fp16 run of the fixture (the fp16 noise floor, measured per fixture), and the same argmax at every position whose
  reference top-2 margin is >= MARGIN x std (closer positions are near-ties and not counted).
History: the first bound, a fixed 0.05 set before any measurement, was refuted by the floor itself - on the Llama
fixture transformers' own fp16 run is 0.222 from its fp32 run (Qwen3 0.024, Gemma-2 0.068) while the engine was 0.087;
the floor-relative rule replaced it after that single family's result, before any other family was run.
Calibration: each planted bug (`--planted`) must exceed the bound on the family it applies to; a bound that a
planted wiring bug passes is not a bound.

  python3 tools/measuring_lock.py run -- python3 tools/a2_oracle.py [FAMILY ...] [--planted] [--out OUT.json]
"""
import argparse
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FLOOR_FACTOR = 2.0  # the engine may be at most twice as far from fp32 as transformers' own fp16 run
MARGIN = 0.1
GROUP = 64
SEED = 20261028
PROMPT_LEN = 96  # crosses the 24-position sliding windows below and the 32-token prefill chunk boundaries
CHUNK, SPLIT = 32, 40

BASE = dict(vocab_size=512, hidden_size=192, intermediate_size=320, num_hidden_layers=3, num_attention_heads=3,
            num_key_value_heads=1, head_dim=64, max_position_embeddings=2048, rms_norm_eps=1e-5,
            tie_word_embeddings=False, rope_theta=10000.0, pad_token_id=0, bos_token_id=1, eos_token_id=2)

# family -> (config class, extra config kwargs); one fixture per supported branch worth separating
FAMILIES = {
    "llama": ("LlamaConfig", {}),
    "llama_tied_llama3rope": ("LlamaConfig", dict(tie_word_embeddings=True, rope_scaling={
        "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
        "original_max_position_embeddings": 64})),
    "llama_bias": ("LlamaConfig", dict(attention_bias=True, mlp_bias=True)),
    "mistral_window": ("MistralConfig", dict(sliding_window=24)),
    "qwen2_bias": ("Qwen2Config", dict(tie_word_embeddings=True)),
    "qwen3": ("Qwen3Config", dict(tie_word_embeddings=True)),
    "gemma2": ("Gemma2Config", dict(tie_word_embeddings=True, sliding_window=24, query_pre_attn_scalar=48,
                                     attn_logit_softcapping=50.0, final_logit_softcapping=30.0, rms_norm_eps=1e-6)),
    "gemma3_text": ("Gemma3TextConfig", dict(tie_word_embeddings=True, sliding_window=24, query_pre_attn_scalar=48,
                                              rope_local_base_freq=10000.0, rope_theta=1000000.0, rms_norm_eps=1e-6,
                                              layer_types=["sliding_attention", "full_attention", "sliding_attention"])),
    "phi3": ("Phi3Config", dict(rope_scaling={"type": "longrope", "short_factor": [1.0 + i / 64 for i in range(32)],
                                              "long_factor": [2.0 + i / 8 for i in range(32)]},
                                original_max_position_embeddings=2048, max_position_embeddings=8192)),
    "granite": ("GraniteConfig", dict(embedding_multiplier=4.0, residual_multiplier=0.5, attention_multiplier=0.125,
                                      logits_scaling=2.0)),
    "olmo2": ("Olmo2Config", dict(rms_norm_eps=1e-6)),
    # Track A first cluster: LayerNorm with bias, 25% partial rotary, plain exact-GELU MLP, parallel / sequential residual
    "gpt_neox": ("GPTNeoXConfig", dict(rotary_pct=0.25, hidden_act="gelu", layer_norm_eps=1e-5,
                                       use_parallel_residual=True)),
    "gpt_neox_seq": ("GPTNeoXConfig", dict(rotary_pct=0.25, hidden_act="gelu", layer_norm_eps=1e-5,
                                           use_parallel_residual=False)),
    # StableLM-2: LayerNorm with bias, 25% partial rotary, q/k/v bias, gated SiLU MLP, sequential, GQA
    "stablelm": ("StableLmConfig", dict(partial_rotary_factor=0.25, use_qkv_bias=True, layer_norm_eps=1e-5,
                                        use_parallel_residual=False, num_key_value_heads=1)),
}
ENGINE_MAX_LEN = {"phi3": 2048}  # LongRoPE: within the original context only (PR #32)

# planted bugs: applied to the transformers copy only; each must exceed NERR_MAX where it applies
PLANTED = {
    "rope_theta_x1.5": lambda c, sd: (c.update(rope_theta=c["rope_theta"] * 1.5), sd)[1],
    "swap_q_heads_0_1": lambda _c, sd: swap_rows(sd, "self_attn.q_proj.weight", 0, 64, 64),
    "bias_zeroed": lambda _c, sd: zero_like(sd, "self_attn.q_proj.bias"),
    "softcap_off": lambda c, sd: (c.update(attn_logit_softcapping=None), sd)[1],
    # a quantizer that kept one scale per row: the reference sees every group at its row's first-block scale
    "row_scale_w8": lambda _c, sd: row_scale(sd),
    "parallel_flipped": lambda c, sd: (c.update(use_parallel_residual=not c["use_parallel_residual"]), sd)[1],
    "rotary_full": lambda c, sd: (c.update(rotary_pct=1.0, partial_rotary_factor=1.0), sd)[1],
    "ln_bias_zeroed": lambda _c, sd: zero_like(sd, "input_layernorm.bias"),
    "gelu_tanh": lambda c, sd: (c.update(hidden_act="gelu_new"), sd)[1],
}
PLANTED_ON = {"rope_theta_x1.5": ("llama", "qwen3", "gemma2"), "swap_q_heads_0_1": ("llama", "qwen2_bias", "olmo2"),
              "softcap_off": ("gemma2",), "row_scale_w8": ("llama", "qwen3"),
              "parallel_flipped": ("gpt_neox", "gpt_neox_seq"),
              "ln_bias_zeroed": ("gpt_neox", "stablelm"), "bias_zeroed": ("qwen2_bias", "llama_bias", "stablelm"),
              "rotary_full": ("gpt_neox", "stablelm")}
# Measured blind spots (2026-10-29), kept out of PLANTED_ON because the bound cannot separate them: exact GELU vs its tanh
# approximation scores 0.015 on gpt_neox (bound 0.042) - the functions differ by less than fp16 noise here. Mechanisms
# listed here need their own elementwise test (the activation kernel against torch's erf GELU).
BLIND_SPOTS = {"gelu_tanh": ("gpt_neox", "exact vs tanh GELU differ below the fp16 floor")}


def swap_rows(sd, suffix, a, b, n):
    for k, v in sd.items():
        if k.endswith(suffix):
            v[[*range(a, a + n), *range(b, b + n)]] = v[[*range(b, b + n), *range(a, a + n)]].clone()
    return sd


def row_scale(sd):
    """Every 2-D tensor re-expressed with its first block's scale for the whole row (codes kept)."""
    for k, v in sd.items():
        if v.dim() == 2 and v.shape[1] % GROUP == 0:
            blocks = v.view(v.shape[0], -1, GROUP)
            scale = blocks.abs().amax(-1, keepdim=True) / 127.0
            sd[k] = (blocks / scale * scale[:, :1]).reshape(v.shape)
    return sd


def zero_like(sd, suffix):
    for k, v in sd.items():
        if k.endswith(suffix):
            v.zero_()
    return sd


def w8_exact(shape, g):
    """[rows, cols] with a power-of-two scale per (row, 64-wide block) and codes in [-127, 127], |q| = 127 at every block
    start: each group is exact on its own, and an implementation that shares one group's scale across a row fails."""
    rows, cols = shape
    assert cols % GROUP == 0, f"fixture width {cols} is not a multiple of {GROUP}"
    q = torch.randint(-126, 127, (rows, cols), generator=g).float()
    q[:, ::GROUP] = 127.0 * torch.where(torch.rand(rows, cols // GROUP, generator=g) < 0.5, -1.0, 1.0)
    s = torch.pow(2.0, -torch.randint(8, 11, (rows, cols // GROUP), generator=g).float())
    return q * s.repeat_interleave(GROUP, dim=1)


def build_fixture(family, out_dir):
    import transformers as t
    cls, extra = FAMILIES[family]
    ccls = getattr(t, cls)
    # a key the config class does not take would be stored as an unknown attribute: refused by discovery, or worse,
    # read with a meaning the model does not have (num_key_value_heads on GPT-NeoX, which is multi-head only)
    sig = inspect.signature(ccls).parameters
    kw = {k: v for k, v in dict(BASE, **extra).items() if k in sig or k in extra}
    cfg = ccls(**kw)
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    cfg.architectures = [MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[cfg.model_type]]
    torch.manual_seed(SEED)
    model = t.AutoModelForCausalLM.from_config(cfg).eval()
    g = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2:  # every linear and the embedding / head: W8-exact
                p.copy_(w8_exact(tuple(p.shape), g))
            elif name.endswith(".bias"):
                p.copy_(torch.randint(-64, 65, p.shape, generator=g).float() / 256)
            else:  # norm weights (fp16-exact, near one; Gemma's stored w - 1 near zero)
                base = 0.0 if "gemma" in family else 1.0
                p.copy_(base + torch.randint(-8, 9, p.shape, generator=g).float() / 64)
    model.save_pretrained(out_dir, safe_serialization=True)
    return cfg


def hf_run(model_dir, ids, dtype):
    """transformers on the GPU (both the fp32 reference and the fp16 floor: same device, so the floor is precision only)."""
    import transformers as t
    torch.backends.cuda.matmul.allow_tf32 = False
    m = t.AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="eager",
                                             device_map="cuda").eval()
    with torch.no_grad():
        out = m(torch.tensor([ids], device="cuda")).logits[0].float().cpu()
    del m
    torch.cuda.empty_cache()
    return out


def fp16_run(model_dir, ids):
    """transformers' own fp16 run: compared with its fp32 run over each path's positions, the fp16 noise floor there."""
    return hf_run(model_dir, ids, torch.float16)


def reference_logits(model_dir, ids, planted=None):
    import transformers as t
    from safetensors.torch import load_file
    cfg = t.AutoConfig.from_pretrained(model_dir)
    if planted is None:
        return hf_run(model_dir, ids, torch.float32)
    else:
        c = cfg.to_dict()
        sd = {}
        for f in sorted(Path(model_dir).glob("*.safetensors")):
            sd.update(load_file(str(f)))
        sd = PLANTED[planted](c, sd)
        m = t.AutoModelForCausalLM.from_config(type(cfg).from_dict(c), torch_dtype=torch.float32,
                                               attn_implementation="eager")
        res = m.load_state_dict(sd, strict=False)
        tied = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
        if set(res.missing_keys) - tied or res.unexpected_keys:  # a planted run must differ only by its mutation
            raise SystemExit(f"{planted}: state dict mismatch {res.missing_keys} {res.unexpected_keys}")
        m = m.to("cuda")
    with torch.no_grad():
        return m.eval()(torch.tensor([ids], device="cuda")).logits[0].float().cpu()


def engine_logits(model_dir, ids, max_len):
    import runtime.engine as E
    prev, E.REFERENCE_MATH = E.REFERENCE_MATH, True
    try:
        eng = E.CarthageEngine(model_dir, bits=8, head_bits=8, group=GROUP, max_len=max_len, use_cuda_graph=False)
        full = eng.verify(ids).float().cpu()
        eng.reset()
        eng.prefill(ids[:SPLIT], chunk=CHUNK)
        rest = eng.verify(ids[SPLIT:]).float().cpu()
        eng.reset()
        eng.prefill(ids[:1])
        dec = torch.stack([eng.decode(t).float().cpu() for t in ids[1:]])
        del eng
    finally:
        E.REFERENCE_MATH = prev  # never leave a later engine in reference mode
        torch.cuda.empty_cache()
    return {"full": full, "chunked": rest, "decode": dec}


def compare(ref, got):
    """(max normalized error, argmax disagreements outside near-ties, positions compared)"""
    if got.shape != ref.shape:  # broadcasting would compare a wrong output contract as if it matched
        raise SystemExit(f"shape {tuple(got.shape)} != reference {tuple(ref.shape)}")
    sd = ref.std(-1, keepdim=True).clamp_min(1e-6)
    nerr = ((got - ref).abs().max(-1, keepdim=True).values / sd).max().item()
    top2 = ref.topk(2, -1).values
    clear = (top2[:, 0] - top2[:, 1]) >= MARGIN * sd[:, 0]
    bad = int(((got.argmax(-1) != ref.argmax(-1)) & clear).sum())
    return nerr, bad, int(ref.shape[0])


def check(family, planted=None):
    with tempfile.TemporaryDirectory() as d:
        build_fixture(family, d)
        g = torch.Generator().manual_seed(SEED + 1)
        ids = torch.randint(3, int(BASE["vocab_size"]), (PROMPT_LEN,), generator=g).tolist()
        ref = reference_logits(d, ids, planted)
        clean = ref if planted is None else reference_logits(d, ids)  # floors are always the correct model's
        h16 = fp16_run(d, ids)
        got = engine_logits(d, ids, ENGINE_MAX_LEN.get(family, 1024))
    sl = {"full": slice(0, None), "chunked": slice(SPLIT, None), "decode": slice(1, None)}
    res = {}
    for k, s_ in sl.items():  # each path against the floor over its own positions
        nerr, bad, n = compare(ref[s_], got[k])
        floor = compare(clean[s_], h16[s_])[0]
        res[k] = {"nerr": nerr, "argmax_disagreements": bad, "positions": n, "fp16_floor": floor,
                  "bound": FLOOR_FACTOR * floor}
    ok = all(v["nerr"] <= v["bound"] and v["argmax_disagreements"] == 0 for v in res.values())
    return {"family": family, "planted": planted, "bound": min(v["bound"] for v in res.values()), "paths": res, "pass": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--planted", action="store_true", help="also run every planted bug where it applies")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for f in a.families:
        r = check(f)
        rows.append(r)
        print(json.dumps({"family": f, "pass": r["pass"], "bound": round(r["bound"], 4),
                          **{k: round(v["nerr"], 5) for k, v in r["paths"].items()}}))
        if a.planted:
            for name, fams in PLANTED_ON.items():
                if f in fams:
                    p = check(f, name)
                    p["detected"] = not p["pass"]
                    rows.append(p)
                    print(json.dumps({"family": f, "planted": name, "detected": p["detected"], "bound": round(p["bound"], 4),
                                      **{k: round(v["nerr"], 5) for k, v in p["paths"].items()}}))
    if a.out:
        Path(a.out).write_text(json.dumps({"floor_factor": FLOOR_FACTOR, "margin": MARGIN, "rows": rows}, indent=1) + "\n")
    fail = [r for r in rows if (r["planted"] is None and not r["pass"]) or (r["planted"] and not r.get("detected"))]
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
