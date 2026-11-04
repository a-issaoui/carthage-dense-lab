#!/usr/bin/env python3
"""ROADMAP A0: the architecture inventory, generated from both registries at pinned revisions.

Every transformers causal-LM model type and every llama.cpp architecture gets one disposition:
  dense      - a dense decoder-only text model: in scope for Track A
  moe        - mixture of experts (frozen until the dense tracks are complete)
  recurrent  - SSM / linear-attention / RWKV / hybrid with such layers (frozen)
  multimodal - a model whose entry point is not a text-only decoder (vision / audio / speech towers)
  encoder    - encoder or embedding models, encoder-decoders
  other      - none of the above (diffusion LMs, tokenizer decoders, ...), with the reason
  UNCLASSIFIED - the evidence does not decide; A0's exit needs none left

Evidence, not names: a transformers type is classified from its default configuration (expert counts, recurrent-layer
keys, sub-configurations); a llama.cpp architecture from the tensors its model class creates (expert tensors, SSM /
time-mix tensors) and from the transformers type it matches by name or alias. A reviewed override table (OVERRIDES)
settles what the evidence cannot, each with its reason. Carthage's status per type comes from the runtime itself:
`SUPPORTED_ARCHS` (certified path) and `tools/ir/conventions.json` (IR path).

  python3 tools/arch_inventory.py            # -> docs/ARCHITECTURES.md and reports/architectures.json
  python3 tools/arch_inventory.py --check    # exit 1 if the pinned revisions differ or an entry is UNCLASSIFIED
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA_SRC = ROOT / "third_party/llama.cpp/src"
PIN = {"transformers": "4.56.2", "llama.cpp": "6050b46"}
OUT_MD, OUT_JSON = ROOT / "docs/ARCHITECTURES.md", ROOT / "reports/architectures.json"

MOE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts", "num_experts_per_tok",
            "moe_intermediate_size", "n_shared_experts", "num_shared_experts")
RECURRENT_KEYS = ("state_size", "ssm_state_size", "mamba_d_state", "mamba_expand", "conv_kernel", "linear_attn_config",
                  "time_step_rank", "attn_layer_period", "mamba_d_conv", "rwkv")
RECURRENT_LAYER_WORDS = ("mamba", "ssm", "linear", "recurrent", "conv", "rwkv", "deltanet")

# llama.cpp architecture name -> transformers model type, where the names differ (reviewed)
ALIASES = {"command-r": "cohere", "phi2": "phi", "starcoder": "gpt_bigcode", "gptneox": "gpt_neox",
           "deepseek2": "deepseek_v2", "hunyuan-dense": "hunyuan_v1_dense", "hunyuan-moe": "hunyuan_v1_moe",
           "minicpm3": "minicpm3", "qwen3next": "qwen3_next", "nemotron_h": "nemotron_h", "granitehybrid": "granitemoehybrid",
           "gemma3": "gemma3_text", "gemma3n": "gemma3n_text", "exaone4": "exaone4", "qwen2moe": "qwen2_moe",
           "qwen3moe": "qwen3_moe", "olmoe": "olmoe", "gpt-oss": "gpt_oss", "openai-moe": "gpt_oss",
           "falcon-h1": "falcon_h1", "bailingmoe": "bailing_moe", "ernie4_5-moe": "ernie4_5_moe", "glm4moe": "glm4_moe",
           "lfm2": "lfm2", "smollm3": "smollm3", "seed_oss": "seed_oss", "arcee": "arcee", "apertus": "apertus"}

# settled by review where the evidence does not decide: name -> (disposition, reason)
OVERRIDES_HF = {
    "jamba": ("recurrent", "attention + Mamba hybrid"),
    "zamba": ("recurrent", "attention + Mamba hybrid"),
    "zamba2": ("recurrent", "attention + Mamba hybrid"),
    "bamba": ("recurrent", "attention + Mamba-2 hybrid"),
    "falcon_mamba": ("recurrent", "Mamba"),
    "mamba": ("recurrent", "Mamba"),
    "mamba2": ("recurrent", "Mamba-2"),
    "rwkv": ("recurrent", "RWKV"),
    "recurrent_gemma": ("recurrent", "Griffin recurrent blocks"),
    "xlstm": ("recurrent", "xLSTM"),
    "lfm2": ("recurrent", "hybrid of attention and short gated convolutions"),
    "fuyu": ("multimodal", "image patches enter the decoder directly"),
    "emu3": ("multimodal", "image tokens through a VQ tokenizer"),
    "moshi": ("multimodal", "speech-text model"),
    "trocr": ("multimodal", "the decoder of a vision encoder-decoder"),
    "speech_to_text_2": ("multimodal", "the decoder of a speech encoder-decoder"),
    "musicgen": ("multimodal", "audio-token decoder"),
    "musicgen_melody": ("multimodal", "audio-token decoder"),
    "reformer": ("other", "LSH attention and reversible layers, not a standard causal decoder"),
    "xlnet": ("other", "permutation language model (two-stream attention)"),
    "transfo-xl": ("other", "segment-recurrence memory (deprecated in transformers)"),
    "mega": ("other", "moving-average gated attention"),
    "bert-generation": ("encoder", "BERT encoder-decoder components"),
}
OVERRIDES_LLAMA = {
    "(unknown)": ("other", "the enum's unknown sentinel, not an architecture"),
    "clip": ("multimodal", "vision encoder"),
    "t5": ("encoder", "encoder-decoder"),
    "t5encoder": ("encoder", "encoder only"),
    "bert": ("encoder", "embedding encoder"),
    "nomic-bert": ("encoder", "embedding encoder"),
    "nomic-bert-moe": ("encoder", "embedding encoder (MoE)"),
    "jina-bert-v2": ("encoder", "embedding encoder"),
    "jina-bert-v3": ("encoder", "embedding encoder"),
    "modern-bert": ("encoder", "embedding encoder"),
    "neo-bert": ("encoder", "embedding encoder"),
    "eurobert": ("encoder", "embedding encoder"),
    "gemma-embedding": ("encoder", "embedding model"),
    "gemma-embedding2": ("encoder", "embedding model"),
    "llama-embed": ("encoder", "embedding model"),
    "pangu-embedded": ("encoder", "embedding model"),
    "wavtokenizer-dec": ("other", "audio tokenizer decoder"),
    "rwkv6": ("recurrent", "RWKV-6"),
    "rwkv6qwen2": ("recurrent", "RWKV-6 layers on a Qwen2 body"),
    "rwkv7": ("recurrent", "RWKV-7"),
    "arwkv7": ("recurrent", "RWKV-7 variant"),
    "mamba": ("recurrent", "Mamba"),
    "mamba2": ("recurrent", "Mamba-2"),
    "dream": ("other", "diffusion language model"),
    "llada": ("other", "diffusion language model"),
    "llada-moe": ("other", "diffusion language model (MoE)"),
    "baichuan": ("dense", "Llama-style decoder (transformers: remote code only)"),
    "internlm2": ("dense", "Llama-style decoder with fused wqkv (transformers: remote code only)"),
    "xverse": ("dense", "Llama-style decoder (transformers: remote code only)"),
    "orion": ("dense", "LayerNorm decoder (transformers: remote code only)"),
    "codeshell": ("dense", "GPT-2-style decoder (transformers: remote code only)"),
    "refact": ("dense", "ALiBi decoder (transformers: remote code only)"),
    "jais": ("dense", "ALiBi decoder with SwiGLU (transformers: remote code only)"),
    "chatglm": ("dense", "GLM decoder (transformers: remote code only)"),
    "minicpm": ("dense", "Llama-style decoder with scaled residuals (transformers: remote code only)"),
    "openelm": ("dense", "per-layer widths decoder (transformers: remote code only)"),
    "deci": ("dense", "variable-GQA decoder (transformers: remote code only)"),
    "exaone": ("dense", "Llama-style decoder (transformers: remote code only)"),
    "plamo": ("dense", "parallel-block decoder (transformers: remote code only)"),
    "qwen": ("dense", "Qwen-1 decoder (transformers: remote code only)"),
    "arctic": ("moe", "dense-MoE hybrid residual (Snowflake Arctic)"),
    "bailingmoe": ("moe", "MoE"),
    "bailingmoe2": ("moe", "MoE"),
    "cohere2moe": ("moe", "MoE"),
    "exaone-moe": ("moe", "MoE"),
    "grovemoe": ("moe", "MoE"),
    "lfm2moe": ("moe", "MoE with convolution layers"),
    "deepseek": ("moe", "DeepSeek-MoE (dense DeepSeek LLMs use the llama architecture)"),
    "grok": ("moe", "MoE"),
    "minimax-01": ("recurrent", "lightning (linear) attention layers, with MoE"),
    "minimax-m2": ("moe", "MoE"),
    "smallthinker": ("moe", "MoE"),
    "qwen3vlmoe": ("multimodal", "vision-language MoE"),
    "chameleon": ("multimodal", "mixed-modal early fusion"),
    "cogvlm": ("multimodal", "vision-language"),
    "qwen2vl": ("multimodal", "vision-language (M-RoPE)"),
    "qwen3vl": ("multimodal", "vision-language"),
    "hunyuan_vl": ("multimodal", "vision-language"),
    "paddleocr": ("multimodal", "OCR vision-language"),
    "deepseek2-ocr": ("multimodal", "OCR vision-language"),
    "qwen3tts": ("multimodal", "text-to-speech"),
    "pockettts": ("multimodal", "text-to-speech"),
    "minicpm3": ("dense", "dense decoder with MLA attention (transformers: remote code only)"),
    "eagle3": ("other", "speculative-decoding draft head"),
    "nemotron_h_moe": ("recurrent", "Mamba-2 hybrid with MoE"),
}


def hf_registry():
    import transformers
    from transformers import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as CLM
    from transformers.models.auto.modeling_auto import MODEL_FOR_MASKED_LM_MAPPING_NAMES as MLM
    rows = {}
    for mt, cls in sorted(CLM.items()):
        ev = []
        try:
            cfg = CONFIG_MAPPING[mt]()
        except Exception as e:  # noqa: BLE001 - recorded as evidence
            rows[mt] = {"class": cls, "evidence": [f"default config not constructible: {type(e).__name__}"]}
            continue
        d = cfg.to_dict()
        if any(k in d for k in ("vision_config", "audio_config", "speech_config")):
            ev.append("vision/audio sub-configuration")
        if mt in MLM:
            ev.append("masked-LM family (an encoder with an optional causal head)")
        text = d.get("text_config") or d
        experts = sorted(k for k, v in walk(text) if k in MOE_KEYS and isinstance(v, (int, float)) and v > 0)
        if experts:
            ev.append("experts: " + ", ".join(experts))
        rec = [k for k in RECURRENT_KEYS if k in text]
        lt = text.get("layer_types") or []
        rec += [f"layer_types has {w}" for w in RECURRENT_LAYER_WORDS if any(w in str(x).lower() for x in lt)]
        if rec:
            ev.append("recurrent: " + ", ".join(rec))
        if text.get("is_encoder_decoder"):
            ev.append("encoder-decoder")
        rows[mt] = {"class": cls, "evidence": ev}
    return transformers.__version__, rows


def walk(d):
    """Every (key, value) of a nested configuration dictionary (DBRX keeps its expert count in ffn_config)."""
    for k, v in d.items():
        yield k, v
        if isinstance(v, dict):
            yield from walk(v)


def hf_disposition(mt, r):
    if mt in OVERRIDES_HF:
        return OVERRIDES_HF[mt]
    ev = " ".join(r["evidence"])
    if "not constructible" in ev:
        return "UNCLASSIFIED", ev
    if "encoder-decoder" in ev or "masked-LM family" in ev:
        return "encoder", ev
    if "vision/audio" in ev:
        return "multimodal", ev
    if "recurrent:" in ev:
        return "recurrent", ev
    if "experts:" in ev:
        return "moe", ev
    return "dense", "no expert, recurrent or modality keys in the default configuration"


def llama_registry():
    src = (LLAMA_SRC / "llama-arch.cpp").read_text()
    names = dict(re.findall(r'\{\s*LLM_ARCH_([A-Z0-9_]+),\s*"([^"]+)"\s*\}', src))
    factory = dict(re.findall(r"case LLM_ARCH_([A-Z0-9_]+):\s*return new (llama_model_[a-z0-9_]+)\(",
                              (LLAMA_SRC / "llama-model.cpp").read_text()))
    files = {}
    for f in sorted((LLAMA_SRC / "models").glob("*.cpp")):
        # definitions only ("void cls::load_arch_tensors("): a derived architecture's file calls its base's
        for cls in set(re.findall(r"void\s+(llama_model_[a-z0-9_]+)::load_arch_tensors\s*\(", f.read_text())):
            if cls in files:
                raise SystemExit(f"{cls}: load_arch_tensors defined in {files[cls].name} and {f.name}")
            files[cls] = f
    rows = {}
    for enum, name in sorted(names.items(), key=lambda x: x[1]):
        f = files.get(factory.get(enum, ""))
        text = f.read_text() if f else ""
        rows[name] = {"enum": enum, "file": str(f.relative_to(ROOT)) if f else None,
                      "expert_tensors": "_EXPS" in text, "recurrent_tensors": bool(re.search(r"SSM_|TIME_MIX", text))}
    return rows


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def carthage_status():
    sys.path.insert(0, str(ROOT))
    src = (ROOT / "runtime/engine.py").read_text()
    m = re.search(r"SUPPORTED_ARCHS = \{([^}]*)\}", src)
    if m is None:
        raise SystemExit("runtime/engine.py: SUPPORTED_ARCHS not found")
    certified = set(re.findall(r'"([a-z0-9_]+)"', m.group(1)))
    conv = json.loads((ROOT / "tools/ir/conventions.json").read_text())
    return certified, {k for k in conv if not k.startswith("_")}


def native_types():
    """The native engine's model-type allowlist (native/engine_load.cu kArchs): what the C++ runtime loads (N5 E13)."""
    src = (ROOT / "native/engine_load.cu").read_text()
    m = re.search(r"kArchs\[\] = \{([^}]*)\}", src)
    if m is None:
        raise SystemExit("native/engine_load.cu: kArchs not found")
    return set(re.findall(r'"([a-z0-9_]+)"', m.group(1)))


def llama_revision():
    import subprocess
    git = ["git", "-C", str(LLAMA_SRC.parent)]
    r = subprocess.run(git + ["rev-parse", "--short=7", "HEAD"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    dirty = subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "src"]).returncode != 0
    return r.stdout.strip() + ("-dirty" if dirty else "")  # modified sources are never the pinned revision


def build():
    tv, hf = hf_registry()
    lc = llama_registry()
    certified, ir_classes = carthage_status()
    native = native_types()
    by_norm = {norm(k): k for k in hf}
    out = {"pins": PIN, "transformers_found": tv, "llama_found": llama_revision(), "hf": {}, "llama": {}}
    for mt, r in hf.items():
        disp, why = hf_disposition(mt, r)
        status = ("certified" if mt in certified else "ir-path" if r["class"] in ir_classes else
                  "refused (not yet supported)")
        out["hf"][mt] = {"class": r["class"], "disposition": disp, "reason": why, "carthage": status,
                         "native": mt in native}
    for name, r in lc.items():
        mt = ALIASES.get(name) if ALIASES.get(name) in hf else by_norm.get(norm(name))
        if name in OVERRIDES_LLAMA:
            disp, why = OVERRIDES_LLAMA[name]
        elif mt is not None:
            disp, why = out["hf"][mt]["disposition"], f"as transformers `{mt}`"
            if disp == "dense" and r["recurrent_tensors"]:
                disp, why = "UNCLASSIFIED", f"transformers `{mt}` reads dense, llama.cpp creates SSM / time-mix tensors"
        elif r["recurrent_tensors"]:
            disp, why = "recurrent", "SSM / time-mix tensors"
        else:
            disp, why = "UNCLASSIFIED", ("expert tensors (MoE-capable)" if r["expert_tensors"] else
                                         "no transformers match and no override")
        if disp == "dense" and r["expert_tensors"]:  # e.g. llama.cpp's llama also loads Mixtral-style files
            why += "; this architecture also loads MoE variants (expert tensors): only the dense variant is in scope"
        out["llama"][name] = dict(r, hf_type=mt, disposition=disp, reason=why)
    return out


def render(inv):
    lines = ["# Architecture inventory (ROADMAP A0)", "",
             f"Generated by `tools/arch_inventory.py` from transformers {inv['pins']['transformers']} and llama.cpp "
             f"`{inv['pins']['llama.cpp']}`; do not edit by hand (dispositions come from evidence plus the reviewed "
             "override tables in the tool). Carthage status: `certified` = `SUPPORTED_ARCHS` (legacy certified path), "
             "`ir-path` = `tools/ir/conventions.json` only, `refused` = the converter stops with the reason. Native: the "
             "C++ engine loads the type (native/engine_load.cu's allowlist), whatever the Python path says.", ""]
    for side, title in (("hf", "transformers causal-LM types"), ("llama", "llama.cpp architectures")):
        rows = inv[side]
        counts = {}
        for r in rows.values():
            counts[r["disposition"]] = counts.get(r["disposition"], 0) + 1
        lines += [f"## {title} ({len(rows)})", "", "Counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), ""]
        if side == "hf":
            lines += ["| Type | Class | Disposition | Carthage | Native | Evidence / reason |",
                      "| --- | --- | --- | --- | --- | --- |"]
            lines += [f"| `{k}` | {r['class']} | {r['disposition']} | {r['carthage']} | {'yes' if r['native'] else '-'} | "
                      f"{r['reason']} |"
                      for k, r in sorted(rows.items(), key=lambda x: (x[1]["disposition"], x[0]))]
        else:
            lines += ["| Architecture | transformers type | Disposition | Experts / recurrent tensors | Reason |",
                      "| --- | --- | --- | --- | --- |"]
            lines += [f"| `{k}` | {('`' + r['hf_type'] + '`') if r['hf_type'] else '-'} | {r['disposition']} | "
                      f"{'E' if r['expert_tensors'] else '-'}{'R' if r['recurrent_tensors'] else '-'} | {r['reason']} |"
                      for k, r in sorted(rows.items(), key=lambda x: (x[1]["disposition"], x[0]))]
        lines.append("")
    return "\n".join(lines)


def main():
    inv = build()
    if "--check" not in sys.argv and (inv["transformers_found"], inv["llama_found"]) != (PIN["transformers"], PIN["llama.cpp"]):
        raise SystemExit(f"revisions found {inv['transformers_found']} / {inv['llama_found']}, pinned "
                         f"{PIN['transformers']} / {PIN['llama.cpp']}: the inventory is generated at the pins only")
    if "--check" in sys.argv:
        bad = [f"transformers {inv['transformers_found']} != pinned {PIN['transformers']}"] \
            if inv["transformers_found"] != PIN["transformers"] else []
        bad += [f"llama.cpp {inv['llama_found']} != pinned {PIN['llama.cpp']}"] if inv["llama_found"] != PIN["llama.cpp"] else []
        bad += [f"{s}:{k}" for s in ("hf", "llama") for k, r in inv[s].items() if r["disposition"] == "UNCLASSIFIED"]
        print("\n".join(bad) if bad else "inventory complete")
        sys.exit(1 if bad else 0)
    OUT_JSON.write_text(json.dumps(inv, indent=1, sort_keys=True) + "\n")
    OUT_MD.write_text(render(inv) + "\n")
    for s in ("hf", "llama"):
        c = {}
        for r in inv[s].values():
            c[r["disposition"]] = c.get(r["disposition"], 0) + 1
        print(s, dict(sorted(c.items())))


if __name__ == "__main__":
    main()
