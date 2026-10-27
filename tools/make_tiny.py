"""Tiny random-weight checkpoints of architectures we do not run yet, for probing the engine against transformers
(tools/family_check.py) without downloading real models. Random weights validate the wiring only: realistic
activation ranges still need one real model per family.

    python3 tools/make_tiny.py mixtral qwen3_moe deepseek_v2     # -> models/tiny/<arch>
"""
import argparse
import os
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = "HuggingFaceTB/SmolLM2-360M-Instruct"  # 49k vocab: a small embedding
COMMON: dict[str, Any] = dict(vocab_size=49152, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=1024, rms_norm_eps=1e-5, tie_word_embeddings=False,
              initializer_range=0.1)  # larger than the 0.02 default so the logits are peaked, not near-uniform;
# eps 1e-5, not the 1e-6 class default: a norm that silently uses the wrong one then shows up


def config(arch: str):
    import transformers as t
    if arch == "llama":  # controls: architectures already validated on real models
        return t.LlamaConfig(**COMMON)
    if arch == "llama_bias":  # o_proj + MLP biases (HF attention_bias / mlp_bias); biases set non-zero in main()
        return t.LlamaConfig(**COMMON, attention_bias=True, mlp_bias=True)
    if arch == "olmoe":
        return t.OlmoeConfig(**COMMON, num_experts=8, num_experts_per_tok=2)
    if arch == "mixtral":  # top-2 routing over 4 experts, softmax-then-topk renormalized
        return t.MixtralConfig(**COMMON, num_local_experts=4, num_experts_per_tok=2)
    if arch == "qwen3_moe":  # per-head q/k norm, top-k without renormalization, one dense layer via mlp_only_layers
        return t.Qwen3MoeConfig(**COMMON, head_dim=64, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=128,
                                norm_topk_prob=False, mlp_only_layers=[0], decoder_sparse_step=1)
    if arch == "mamba":  # Mamba-1: in_proj / causal conv / selective scan / out_proj, no attention
        return t.MambaConfig(vocab_size=COMMON["vocab_size"], hidden_size=256, num_hidden_layers=3, state_size=16,
                             conv_kernel=4, expand=2, layer_norm_epsilon=1e-5, initializer_range=0.1,
                             tie_word_embeddings=True)
    if arch == "mamba2":  # Mamba-2: heads, grouped B / C, conv over x / B / C, gated RMSNorm
        return t.Mamba2Config(vocab_size=COMMON["vocab_size"], hidden_size=256, num_hidden_layers=3, state_size=32,
                              num_heads=8, head_dim=64, n_groups=2, expand=2, conv_kernel=4, chunk_size=64,
                              layer_norm_epsilon=1e-5, initializer_range=0.1,
                              tie_word_embeddings=False)  # transformers cannot save Mamba-2's tied weights
    if arch == "qwen2_moe":  # routed experts + a sigmoid-gated shared expert, qkv bias
        return t.Qwen2MoeConfig(**COMMON, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=128,
                                shared_expert_intermediate_size=256, norm_topk_prob=False, decoder_sparse_step=1,
                                mlp_only_layers=[])
    if arch == "minicpm3":  # MLA (rotate-half rope, v = hidden / heads), muP multipliers; remote code from the hub
        c = t.AutoConfig.from_pretrained("openbmb/MiniCPM3-4B", trust_remote_code=True)
        for k, v in {**COMMON, "num_key_value_heads": 4, "q_lora_rank": 128, "kv_lora_rank": 64, "qk_nope_head_dim": 32,
                     "qk_rope_head_dim": 32, "scale_emb": 12, "dim_model_base": 64, "scale_depth": 1.4,
                     "tie_word_embeddings": False}.items():
            setattr(c, k, v)
        c.rope_scaling = dict(c.rope_scaling, original_max_position_embeddings=1024)
        return c
    if arch == "deepseek_v2_dense":  # MLA only (interleaved rope): every layer dense
        return t.DeepseekV2Config(**{**COMMON, "num_key_value_heads": 4}, q_lora_rank=128, kv_lora_rank=64,
                                  qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=64, n_routed_experts=8,
                                  n_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=128,
                                  first_k_dense_replace=3)
    if arch == "deepseek_v2":  # MLA (low-rank q and kv, decoupled rope dims) + shared experts, first layer dense
        return t.DeepseekV2Config(**{**COMMON, "num_key_value_heads": 4}, q_lora_rank=128, kv_lora_rank=64,
                                  qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=64, n_routed_experts=8,
                                  n_shared_experts=2, num_experts_per_tok=2, moe_intermediate_size=128,
                                  first_k_dense_replace=1, topk_method="greedy", norm_topk_prob=False,
                                  routed_scaling_factor=2.5)  # V2-Lite: 1.0; != 1 here so a dropped scale shows
    if arch == "deepseek_v2_lite_shape":  # DeepSeek-V2-Lite's per-layer shapes (no q_lora, latent 512, rope 64, 64 experts,
        # top-6, expert width 1408, 2 shared experts) at hidden 1024 / 3 layers: exercises the kernels' real-size paths
        return t.DeepseekV2Config(**{**COMMON, "hidden_size": 1024, "intermediate_size": 2816, "num_attention_heads": 16,
                                     "num_key_value_heads": 16},
                                  # V2-Lite has no q LoRA: None is valid, the annotation says int
                                  q_lora_rank=None,  # pyright: ignore[reportArgumentType]
                                  kv_lora_rank=512,
                                  qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, n_routed_experts=64,
                                  n_shared_experts=2, num_experts_per_tok=6, moe_intermediate_size=1408,
                                  first_k_dense_replace=1, topk_method="greedy", routed_scaling_factor=1.0)
    raise SystemExit(f"unknown arch {arch}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archs", nargs="+")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "models", "tiny"))
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for arch in a.archs:
        torch.manual_seed(0)
        m = AutoModelForCausalLM.from_config(config(arch), torch_dtype=torch.float32, trust_remote_code=True)
        if arch == "llama_bias":  # init leaves biases at zero, which would hide a dropped bias: make them non-zero
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if n.endswith(".bias"):
                        p.normal_(0.0, 0.1)
        out = os.path.join(a.out_dir, arch)
        m.save_pretrained(out)
        AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(out)
        print(f"{arch}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters -> {out}")


if __name__ == "__main__":
    main()
