# Native runtime: `.cbin` format and design notes

The first sections are the original N1 design note (historical, kept for provenance). The current file format and
prefill control flow are at the end; the README describes the engine as it is now.

## Historical N1 design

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
   (M <= 16, row-invariant) and tiled GEMM (M > 16 prefill), per-row decode attention plus the default PA1 tiled
   causal prefill-attention path when its shape/window guards pass, row-invariant RMSNorm, grouped MoE kernels later.
   New: embedding gather (W8 dequant), RoPE + KV write (fused), SiLU·up, residual add, argmax.
3. **Executor**: static buffer plan per step shape; the whole decode step (and each verify width <= 8) captured as
   one CUDA graph with device-resident token/slot/position buffers (same design as the prototype, minus Python).
   Multi-slot KV [slots, KVH, L, D] fp16 from the start (batching + speculation need it). Prefill is eager and is
   not captured into a graph.
4. **API**: a C ABI + a CLI. As built in this tree the C ABI is `native/capi_dense.cpp` (`cdense_create`,
   `cdense_stream`, `cdense_prefill_logits`, reuse/draft setters; wrapped by `runtime/native_dense.py`) and the CLI is
   `build/carthage-native` (`native/carthage_native.cpp`). The `include/carthage.h` header named in the original
   design is not part of the standalone tree. Tokenization stays in Python (`tools/chat.py`).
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
prototype is pure orchestration (same kernels). This table is the historical N1 checkpoint, not the current
Qwen3-0.6B performance record. The current runtime defaults to PA1 tiled causal attention for supported prefill
shapes and falls back to the per-row kernel for windows or unsupported shapes.

## Current prefill control flow (2026-10-24)

- `Engine::prefill` partitions prompts into chunks (512 rows by default) and calls `forward(n, last_only=true)`
  eagerly; prefill does not use the decode graph.
- `qgemm2` handles linear projections when `M > 16`; `qgemv2` handles `M <= 16`. Chunk-16 and large-chunk paths
  have different floating-point association and are not claimed bit-identical.
- Only the last row of a chunk is normalized/projected by the vocabulary head, but historically every chunk still
  produced one vocabulary result. Non-final chunks now pass `produce_logits=false`, omitting that discarded
  projection.
- The accepted fused-down epilogue is not changed. Stage debugging and quant dumps force `produce_logits=true` on
  every chunk. `hg1_flush()` still joins any pending host-expert work before an early return.
- `CARTHAGE_PREFILL_SKIP_INTERMEDIATE_HEAD=0` restores the historical path for A/B tests. Production chunk-512
  timing is essentially neutral (+0.17% at 4K); see `reports/PREFILL_INTERMEDIATE_HEAD_REPORT.md`.

## `.cbin` file format (current)

Written by `tools/convert.py` (from a Hugging Face checkpoint) and `tools/make_hb_cbin.py` (recomposition of an
existing `.cbin` with calibrated tensors); read by `native/engine_load.cu`; inspected by `tools/inspect_cbin.py`.

```
offset 0      "CBIN0001"                     8-byte magic
offset 8      u64 little-endian header length H
offset 16     H bytes of UTF-8 JSON header
              zero padding to the next 256-byte boundary  -> blob base
blob base     tensor blobs, each at a 256-byte-aligned offset relative to the blob base
```

Header keys:

- `config`: dimensions (`hidden`, `heads`, `kv_heads`, `head_dim`, `intermediate`, `layers`, `vocab`), `eps`,
  `model_type`, `tied_embeddings`, `eos_token_ids`, and architecture options (`qk_norm` / `qk_head_norm`, `hadamard`,
  `act`, `embed_scale`, `residual_scale`, `attn_scale`, `logits_div`, `attn_softcap`, `final_softcap`, `windows`,
  MLA ranks, and for MoE `num_experts`, `experts_per_tok` and `moe` = {`slot_bytes`, `offs`[9], `inter`, `group`,
  `bits`}). Integers must be exact and fit `int`.
- `linears`: per linear (`lm_head`, `embed`, `layers.<i>.<q|k|v|o|gate|up|down|...>`) its `bits` (4/5/6/8), `group`
  (multiple of 64 dividing K), `n` (outputs), `k` (inputs), `has_offsets`, `has_bias`.
- `tensors`: per tensor `offset`, `nbytes`, `dtype` (`i32`, `f16`, ...), `shape`. The loader checks every tensor lies
  in the file, is 256-byte aligned, has exactly the size its linear's shape implies, and that every shape fits the
  statically planned activation buffers.
- Optional provenance: `format`, `source`, `ir` (converter), `recipe_5_2d` (make_hb_cbin: base file, recipe, input
  GPTQ files).

Linear tensors (`w[k, n] = scales[k // group, n] * q[k, n] + offsets[k // group, n]`):

| Tensor | Layout |
| --- | --- |
| `<name>.qweight` W4 | int32 `[K/8, N]`; nibble slot of k-offset 0..7 inside each word is `0,2,4,6,1,3,5,7` (`runtime/qlinear.py` `pack_w4`). Without `offsets`, codes are signed values + 8 and the offset is `-8 * scale`. |
| `<name>.qweight` W8 | int32 `[K/4, N]`; 4 consecutive k per word, little-endian signed bytes; symmetric (no offsets) |
| `<name>.qhigh` W5/W6 | int32 `[K/64 * HW, N]`: the high bits above the W4 low nibble (`tools/make_hb_cbin.py` `pack_high`) |
| `<name>.scales`, `<name>.offsets` | fp16 `[K/group, N]` |
| `<name>.bias` | fp16 `[N]` |

Norm weights are fp16 `[hidden]` (or `[head_dim]` for per-head q/k norms); `rope_cos` / `rope_sin` are fp16
`[rope_len, rotary_dim]` tables (and `*_local` for sliding-window layers); MoE layers store all experts of a layer as
one `[num_experts, slot_bytes]` blob in the slot layout given by `moe.offs`. Hadamard-rotated artifacts store weights
as `W·R` and the engine rotates each 64-wide activation block inside its quantizer.

