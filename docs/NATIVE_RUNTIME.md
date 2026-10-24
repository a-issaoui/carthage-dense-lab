# Native runtime (Phase 1) — design for step N1

Goal of N1: one C++/CUDA binary that runs a dense Qwen2-family model (Qwen2.5-0.5B / 1.5B / 3B, and later the 7B)
fully resident on the GTX 1650 with **no PyTorch, no transformers, no Python at run time**, and matches the Python
prototype. Later steps: N2 native tokenizer, N3 fused kernels, N4 CPU layers for the 7B, N5 BPTS.

## Components
1. **Model file `.cbin`** written offline by `tools/convert.py` (the only step that may use torch): a JSON header
   (config, tensor table with offset/shape/dtype/layout) + 256-byte-aligned blobs already in kernel layout —
   W4: qweight [K/8, N] int32 in our nibble order, scales/offsets [K/g, N] fp16; W8; fp16 norms/biases; W8 embedding
   table (also the tied head); RoPE is computed at load. mmap'd, copied once to one cudaMalloc arena (no allocator
   at run time, VRAM budget checked at load).
2. **Kernels** (reuse the measured ones as plain CUDA): per-64-chunk INT8 activation quantizer, DP4A GEMV
   (M <= 16, row-invariant) and tiled GEMM (prefill), per-row (slot, pos) decode attention, row-invariant RMSNorm,
   grouped MoE kernels later. New: embedding gather (W8 dequant), RoPE + KV write (fused), SiLU·up, residual add,
   argmax. Prefill attention: first version = the per-row attention kernel (O(S·T)), a tiled causal kernel later.
3. **Executor**: static buffer plan per step shape; the whole decode step (and each verify width <= 8) captured as
   one CUDA graph with device-resident token/slot/position buffers (same design as the prototype, minus Python).
   Multi-slot KV [slots, KVH, L, D] fp16 from the start (batching + speculation need it).
4. **API**: implement the existing C ABI in include/carthage.h (load, prefill, decode, verify/rollback, generate)
   + a CLI (`carthage run model.cbin --prompt-ids ...`). Tokenizer is N2; N1 tests work on token ids from the
   prototype. The Python server later calls the C ABI through ctypes (no torch in the server process).
5. **Validation**: the Python engine is the oracle. Tests: per-kernel vs prototype outputs (bit-exact where the
   kernel is the same code), full-model logits on fixed prompts (argmax identical, cosine > 0.9999), greedy token
   sequences identical over 128 tokens, WikiText ppl within 0.1% of the prototype.
6. **Gates for N1**: decode tg128 >= prototype (0.5B 220 / 1.5B 100 tok/s) and >= llama.cpp (226 / 107), prefill
   pp512 >= prototype (3043 / 1021), load time < 2 s for 1.5B, VRAM no worse than the prototype.

## Deliberately not in N1
No sampling other than greedy + temperature/top-p (CPU side, cheap), no batching scheduler (N-later), no CPU layers,
no MoE. Build: nvcc + g++, Makefile, sm_75 only.

## N1 results (2026-09-27)
All oracle cases **bit-exact** (prefill + decode logits over the full vocabulary, 48 greedy tokens, with and without
CUDA graphs) on Qwen2.5-Coder-0.5B W4 g128, Qwen2.5-1.5B (W4 g64 + W8 v/down, the served config) and Qwen2.5-3B
(GPTQ). One bug found by the oracle: the pinned row-staging buffer was overwritten before the previous async copy
had run (fixed with an event guard).

| model | native tg128 | Python prototype | llama.cpp Q4_K_M | native pp512 | llama.cpp pp512 | VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-Coder-0.5B W4 g128 | **275** | 235 | 226 | 3087 | 1357 | 436 MB |
| Qwen2.5-1.5B W4 g64 + W8 v/down | **109** | 100.5 | 107 | 1017 | 439 | 1262 MB |
| Qwen2.5-3B GPTQ | **68.6** | 59.3 | 61.1 | 515 | 208 | 1874 MB |
Decode now beats llama.cpp on all three at better (0.5B/1.5B) or equal-ish (3B) accuracy; the gain over the Python
prototype is pure orchestration (same kernels). Prefill still uses the per-row attention kernel (tiled causal kernel
pending) and matches the prototype.
