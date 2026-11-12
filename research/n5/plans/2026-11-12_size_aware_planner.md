# The size-aware load-time planner: every config derived from the model's config and the measured machine (plan, 2026-11-12)

User, 2026-11-12: "xb where x is a number and everything is calculated depend on x"; "there is even models smaller than
0.5b so the engine need to read the model config and choose the perfect config". The project rule it implements:
dynamic, never imposed (CLAUDE.md). Order: after G208 / GATE #1; it is the core of step 6 (every dense family).

## Inputs (all already available)
- Model: the .cbin header config (params x, layers L, heads, KV heads, head_dim D, hidden, vocab V, max positions,
  quant format per tensor).
- Machine: VRAM total / cap; GPU bandwidth, SMs, the dp4a / fp32 rate at the capped clock (50 W: ~1,600 MHz under
  load [measured 2026-11-12]); host RAM size and bandwidth (14.5-21 GB/s [measured, x5]); CPU cores / ISA; PCIe
  (6.28 GB/s H2D [measured, q63]). Per-GPU tables from hwtune / autotune.
- Request: target context, users.

## Decisions (a small finite space, every option scored by the cost model)
engine (dense in VRAM | BPTS planes) / bits on the GPU per layer / KV format (fp16 | KV8V | later K8) / the low-plane
RAM cache / prefill chunk rows / slots / graphs / the speculation K. Choices that need data the model cannot compute
(draft acceptance, a kernel's real speed) are measured once and stored per (GPU, model), like hwtune.

## Regimes the planner must recognise [calc, rough; the real numbers come from tools/vram_model_bpts.py]
| x (this GTX 1650, cap 3,600 MiB) | bound by | the plan |
|---|---|---|
| < ~0.5B | launch / fixed cost (a 4-bit 0.5B is ~250 MB: ~1.5 ms of reads vs ~200-400 launches); the vocab head is a large share (Qwen 152k x hidden = ~28% of 0.5B) | graphs, fused kernels, head format first; many users / long context |
| ~0.5-3B | GPU bandwidth (the 85-90% floor, D12) | dense in VRAM; spare VRAM to KV |
| ~7B | RAM + CPU residual + PCIe | planes, 3 bits on the GPU (measured cap 13,696 at LO 0) |
| ~14B | RAM bandwidth (4.95 GB / pass at 1 GPU bit: 236-341 ms) | only 1 bit fits uniformly: a per-layer 1 / 2-bit mix chosen by measured acceptance, or refuse |
| >= ~32B | does not fit | refuse with the reason and the predicted rate |
x alone is not enough: KV per token is L x KVH x D x bytes (0.6B 86 KiB vs 1.5B 21 KiB per KV8V token), so every
formula reads the full config.

## Steps and gates
1. The cost model reproduces today's measured configs within 15%: 0.5B / 0.6B / 1.5B / 3B dense, the 7B at LO 0 / 240,
   fp16 / KV8V (tok/s, TTFT, max context, VRAM). A miss is a model bug, explained before step 2.
2. Advisory: the planner prints its plan beside today's defaults; nothing changes.
3. Authoritative, one decision at a time, each through its own gates (numerics choices depend only on stable inputs:
   same host + model -> same tokens).
4. New sizes as the test: a < 0.5B model (launch-bound) and the 14B (RAM-bound; first the offline 1 / 2-bit draft
   acceptance study, CPU only).

## Findings to register (FIXES) at commit
- P1 (M): no load-time planner: engine, GPU bits, KV format, LO cache, chunk, slots are hand-picked or constexpr
  (H3 class). This plan.
- P2 (S): the 14B note in research/x5/PLAN.md:378 assumes "the same design with more planes in RAM"; the size formulas
  show only 1 GPU bit fits uniformly under the 3,600 MiB cap, so the design needs per-layer bits (record the
  correction).
