#!/usr/bin/env python3
"""Reference outputs from the Python engine for testing the native runtime without torch (docs/NATIVE_RUNTIME.md).

The oracle prefills in chunks of 16 tokens, so every step runs the same row-wise kernels the native runtime uses
(DP4A GEMV, per-row attention, row-invariant RMSNorm): the native "exact" path must reproduce these logits BIT FOR
BIT. Writes <out>.json (cases: prompt ids, greedy tokens, where each logits vector lives) + <out>.f32 (raw logits).

    python3 tools/make_oracle.py Qwen/Qwen2.5-Coder-0.5B-Instruct models/cbin/qwen2.5-coder-0.5b-w4 --bits 4 --group 128
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runtime.engine import CarthageEngine, resolve_model_path  # noqa: E402

PROMPTS = ["Write a Python function that checks whether a number is prime.", "Explain why the sky is blue.",
           "What is 17 * 23?", "List three facts about the Moon."]
WIKI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "data",
                    "wikitext2-test.raw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--head-bits", type=int, default=8)
    ap.add_argument("--bits-overrides", default=None)
    ap.add_argument("--no-graph", action="store_true",
                    help="no CUDA graphs (their memory pools do not fit next to a ~2.6 GB model); outputs identical")
    ap.add_argument("--max-len", type=int, default=1024,
                    help="KV cache length (Phi-3.5 has no GQA: ~0.4 MB of KV per token -> use 512)")
    ap.add_argument("--prequant", default=None, help="pre-quantized W4 linears (scripts/gptq_dense.py output)")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--vram-budget-mb", type=float, default=None)
    ap.add_argument("--cpu-share", type=float, default=0.0)
    ap.add_argument("--cpu-max-rows", type=int, default=16)
    ap.add_argument("--no-wiki", action="store_true")
    ap.add_argument("--synthetic", action="store_true",
                    help="fixed-seed token-id prompts (lengths 5 / 16 / 37 / 120), no tokenizer: for tiny fixtures")
    ap.add_argument("--expert-policy", default="lru", help="MoE: 'cpu' = the native runtime's static placement")
    ap.add_argument("--expert-cache-mb", type=float, default=None)
    a = ap.parse_args()
    eng = CarthageEngine(a.model, bits=a.bits, group=a.group, head_bits=a.head_bits, max_len=a.max_len,
                         use_cuda_graph=not a.no_graph,
                         bits_overrides=json.loads(a.bits_overrides) if a.bits_overrides else None,
                         vram_budget_mb=a.vram_budget_mb, cpu_share=a.cpu_share, cpu_max_rows=a.cpu_max_rows,
                         expert_weights=a.prequant, expert_policy=a.expert_policy,
                         expert_cache_mb=a.expert_cache_mb)
    if a.synthetic:  # every length crosses or ends on a 16-row prefill chunk boundary differently
        g = torch.Generator().manual_seed(20261029)
        prompts = [torch.randint(3, eng.cfg.vocab, (n,), generator=g).tolist() for n in (5, 16, 37, 120)]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(resolve_model_path(a.model))
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True) for p in PROMPTS]
    if a.synthetic:
        pass
    elif not a.no_wiki and os.path.isfile(WIKI):
        prompts.append(tok(open(WIKI).read()[:3000], add_special_tokens=False).input_ids[:300])  # long, non-chat
    elif not a.no_wiki:
        print(f"warning: {WIKI} is absent; running the four built-in oracle prompts", file=sys.stderr)
    cases, blob = [], []
    with torch.inference_mode():
        for ids in prompts:
            eng.reset()
            logits = eng.prefill(ids, chunk=16).float()
            case = {"prompt": ids, "prefill_logits": len(blob), "step_logits": [], "tokens": []}
            blob.append(logits.cpu())
            for step in range(a.tokens):
                t = int(logits.argmax())
                case["tokens"].append(t)
                logits = eng.decode(t).float()
                if step < 4:
                    case["step_logits"].append(len(blob))
                    blob.append(logits.cpu())
            cases.append(case)
    V = eng.cfg.vocab
    torch.stack(blob).numpy().astype("float32").tofile(a.out + ".f32")
    json.dump({"model": a.model, "vocab": V, "cases": cases, "note": "prefill chunk=16 (row-wise kernels), greedy"},
              open(a.out + ".json", "w"))
    print(f"wrote {a.out}.json/.f32: {len(cases)} cases, {len(blob)} logit vectors")


if __name__ == "__main__":
    main()
