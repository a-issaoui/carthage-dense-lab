"""X5 TD-0 (research/x5/PLAN.md): a CPU screen for temporal delta-GEMV (external idea, 2026-11-01): a_t = a_{t-1} +
W dq_t is an exact integer identity per 64-element chunk (Carthage's activation sums are per chunk with a per-chunk
scale), so a chunk's weights can be skipped only when all 64 of its quantised activations are unchanged between
consecutive tokens. Qwen3-0.6B fp32 (HF) on the CPU, teacher-forced on repository text; the inputs of the four linear
groups per layer (q/k/v: input_layernorm out; o: the attention output; gate/up: post_attention_layernorm out; down: the
SiLU product), quantised as the engine does (int8, symmetric absmax per 64-element chunk, per token; the Hadamard
rotation some layers use is not applied - it would only spread changes further). Per group: share of unchanged
int8 elements, share of entirely unchanged 64-chunks (= weight sectors a delta pass could skip), and the delta range.
Kill: if the skippable chunk share is < 30% for every group, no kernel is written.
  CUDA_VISIBLE_DEVICES= python3 research/x5/delta_gemv_screen.py
"""
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "models/hf/Qwen3-0.6B"
torch.set_num_threads(10)
tok = AutoTokenizer.from_pretrained(HF)
m = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32).eval()
ids = tok((ROOT / "docs/ROADMAP.md").read_text())["input_ids"][:320]
cap = {}


def hook(name):
    def f(mod, args, kwargs=None):
        x = args[0] if args else kwargs["hidden_states"]
        cap.setdefault(name, []).append(x[0].detach().numpy().astype(np.float32))
    return f


hs = []
for li, layer in enumerate(m.model.layers):
    hs.append(layer.self_attn.q_proj.register_forward_pre_hook(hook(f"qkv{li}")))
    hs.append(layer.self_attn.o_proj.register_forward_pre_hook(hook(f"o{li}")))
    hs.append(layer.mlp.gate_proj.register_forward_pre_hook(hook(f"gu{li}")))
    hs.append(layer.mlp.down_proj.register_forward_pre_hook(hook(f"down{li}")))
with torch.no_grad():
    m(torch.tensor([ids]))
for h in hs:
    h.remove()


def quant(x):  # [T, K] -> int8 per 64-element chunk, symmetric absmax
    T, K = x.shape
    c = x.reshape(T, K // 64, 64)
    s = np.abs(c).max(-1, keepdims=True) / 127.0
    return np.round(c / np.where(s == 0, 1, s)).astype(np.int32)  # [T, K/64, 64]


res = {}
for group in ("qkv", "o", "gu", "down"):
    el, ch, dmax = [], [], 0
    for name, xs in cap.items():
        if not name.startswith(group) or not name[len(group):].isdigit():
            continue
        q = quant(xs[0][64:])  # decode-like positions after the first 64
        d = q[1:] - q[:-1]
        el.append((d == 0).mean())
        ch.append((d == 0).all(-1).mean())
        dmax = max(dmax, int(np.abs(d).max()))
    res[group] = {"unchanged_elements": float(np.mean(el)), "unchanged_chunks": float(np.mean(ch)), "max_abs_delta": dmax}
    print(group, json.dumps(res[group]), flush=True)
(ROOT / "research/x5/results/delta_gemv_screen.json").write_text(json.dumps(res, indent=1) + "\n")
