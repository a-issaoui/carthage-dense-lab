You are reviewing a single-GPU LLM inference engine ("Carthage") and I want BREAKTHROUGH ideas, not 1-2% polish. Read everything below, including the two attached CUDA files (the GEMV body and the long-context decode attention kernel). Every number is labelled [measured] (nsys/ncu/paired A/B on the real GPU) or [calc]. Be concrete and quantitative: for each idea give the mechanism, the expected gain with arithmetic from MY numbers, what it costs in quality (if anything), and the single cheapest measurement that would KILL it in < 30 minutes. Say plainly if you think an idea of mine is wrong.

## Hard constraints
- GPU: NVIDIA GTX 1650 (TU117, Turing sm_75): 14 SMs, 64K regs/SM, 64 KB shared/SM, 1 MB L2, no tensor cores, FP16 at 2x FP32 rate, FP32 peak ~3.2 TFLOP/s at 1.785 GHz, INT8 DP4A available. Measured DRAM ceiling 188.1 GB/s (GDDR6, 4 GB VRAM). Must stay portable (nothing hard-coded to this GPU; tables keyed by GPU with fallbacks).
- Batch 1 decode is the main workload (agents, chat, code), plus long context (4k-32k).
- Exact greedy decoding, deterministic; NO training/fine-tuning. Numerics changes only through quality gates (NLL, GSM8K must not regress beyond CI). Speculation must stay exact (verify == plain greedy).
- Models: dense Qwen2.5 0.5B/1.5B/3B, Qwen3-0.6B (every dense family is the goal). Weights W4 (group 64 with zero-point offsets; some V projections W8; GPTQ on the 0.6B), activations quantized to INT8 per 64-chunk, GEMV inner product = DP4A. KV cache FP16 by default (an INT8-V option exists).

## Where the time goes (decode, context 128) [measured, nsys, graph replay]
| | 0.6B | 1.5B | 3B |
|---|---|---|---|
| token time | 2.94 ms | 5.87 ms | 11.25 ms |
| weight bytes / token | 342 MB | 874 MB | 1,745 MB |
| bandwidth floor (bytes/188.1 GB/s) | 1.82 ms | 4.64 ms | 9.28 ms |
| % of floor achieved | 62% | 79% | 82% |
| GEMV kernels | 76% | 88% | 91% |
| attention | 10% | 4.5% | 3.8% |
| norm/SiLU/RoPE | 10% | 5.5% | 3.9% |
| inter-kernel gaps | 2.6% | 1.3% | 0.9% |
Biggest single class: gate+up GEMV = 42% (1.5B), 46% (3B). Large GEMVs (gate/up, down, LM head) stream at 89-98% of bandwidth; small ones (o-proj, qkv) at 67-80%.
llama.cpp (Q4_K_M, flash-attn on) reference on the same GPU: ~52% of the floor (older measurement).

Scoreboard (% of the 188 GB/s ceiling incl. KV bytes) [measured]: 0.6B 70-76%, 1.5B 77-80%, 3B 75-85% across 128 / 2k / 4k / 32k. Our gate is 85-90% everywhere.

## Long context: attention becomes the bottleneck [measured]
Long-class attention kernel (attached carthage_decode_tiled.cu, decode_tiled_quant_kernel, GQA group G=6 (1.5B) / G=8 (3B) query heads per KV head, one block of 256 threads per (KV head, part), 64-position tiles, K tile in shared memory, online softmax, PV with acc[G][8] per thread, last-arriving block merges parts):
- share of the token: 15-54% at 4k-32k (3B 32k: 54%).
- achieved bandwidth on KV bytes: 1.5B 50/71/74%, 3B 42/59/62% at 4k/16k/32k. Fit per layer: t = 16.5 us (1.5B) / 20.4 us (3B) fixed + slope at 79% / 67% of bandwidth.
- ncu (3B 32k): 1 block/SM (207 regs/thread, 48 KB static smem), occupancy 25%, issue slots 33% busy, stalls: wait 1294, short scoreboard 991 (shared memory), MIO 325, math pipe 280, barrier 243, long scoreboard only 64 -> instruction/latency-bound, NOT waiting on DRAM. Dynamic mix: FFMA 47.6% of 8.64M warp instr/launch, FMUL 8.8% (rescale), LDS 10.8%, half->float conversions 5.9%.
- physics [calc]: 2*G*128 FMA per position per KV head against 512 B of FP16 K+V = 4 FMA/byte at G=8; at 85% of 188 GB/s that is ~1.3 TFLOP/s of FMA alone, ~40% of FP32 peak, before softmax/conversions/smem.

## What I tried and REFUTED (all measured, reverted)
1. Split the GQA group over smaller blocks (more blocks, fewer regs): slower 1.006-1.52x (KV re-reads reach DRAM; L2 1 MB does not absorb them).
2. New PV layout (thread owns (head, 4 dims)): occupancy 25->49%, but L1/TEX saturates 69->89%, DRAM 56->40%: 1.05-1.24x SLOWER.
3. Bit-identical shared-memory traffic cut (-19% wavefronts): 1.002-1.013x slower (wavefronts not binding).
4. Half2 (HFMA2) score dot products, flushed to fp32 once per 32 dims: 3B token x0.951 at 32k, x0.989 at 4k, but attention error vs fp64 4-11x the fp32 kernel's (worst 20x). Rejected for quality.
5. L2 weight prefetch of the next GEMV (o-proj) on a side stream during attention: o-proj 10.30 -> 9.02 us (-12%) but the CUDA-graph fork/join made the token +3.5% slower; branch-free ceiling ~0.4%.
6. Persistent per-token kernel (megakernel) microbenchmark, 250 phases of 1.33 MB on 14 SMs x 4 blocks: graph-launched chain pays 1.44-1.75 us fixed per phase; cooperative grid barrier 0.90-1.15 us. Saving ~0.6 us x ~250 launches = ~5% (0.6B) / 2.5% (1.5B) / 1.7% (3B). Parked.
7. Fused add+norm+quant into GEMV tails: measured earlier ~0 gain (fused epilogues cost what the launch saved).

## Open finding (not yet fixed)
All GEMV classes except the LM head pay ~1.5-2.5 us per launch MORE than a plain streaming kernel moving the same bytes: engine GEMV t = 4.1 us + bytes/185 GB/s vs plain stream t = 1.5 us + bytes/182 GB/s. Not grid imbalance (plain stream insensitive to 28-56 blocks). Worth 6.6% / 3.6% / 4.1% of the 0.6B / 1.5B / 3B token. The GEMV (attached carthage_gemv_body.cuh): 32 columns x 8 k-slices (warps) per block, split-K over groups, weights layout qw[word][N] (word-major, 128 B per warp per word row), per (group, chunk) step: 8 x u32 weight words + fp16 scale + offset + 4 x int4 activations + xs/asum; DP4A; shared-memory reduce over the 8 k-slices; optional software-pipelined variant (PF ring) declined when it lowers resident blocks. Short-K GEMVs give each warp only ~3 steps (e.g. K=1536: 24 groups / 8 slices).

## Speculation (shipped, exact) [measured]
Prompt-lookup (n-gram 3) drafting on the CPU, adaptive K <= 8, exact multi-row verify (each verify row bit-identical to the one-row path), 10 agent-like prompts, 256 tokens:
- 1.5B: 171.5 -> 303.8 tok/s x1.77 (quote x3.87, code edit x2.73, refactor x2.43, summarise x2.34, agent trace x2.08, JSON x2.07, tool call x1.25, chat x1.01); 3B x1.51. On a held-out set: 1.5B x1.10, 3B hybrid x1.38.
- Verifier cost T(M), context 128, 1.5B: 5.77 / 6.93 / 7.29 / 7.72 / 8.85 / 9.55 / 10.27 / 9.61 / 11.64 ms for M = 1..9 (M=9 runs eager: graphs stop at 8 rows); 3B 11.16 ... 24.66 ms. ~0.73 ms (1.5B) / ~1.69 ms (3B) per extra row against my 0.24 / 0.48 ideal (weights read once + one row's DP4A). At M=8 the multi-row GEMVs hit 128 regs/thread, halving occupancy.
- Qwen2.5-0.5B as a draft model: T(1) 2.72 ms; teacher-forced agreement with the 1.5B: quote 171/171, agent trace 252/256, JSON 254/256, chat 174/256.
- Offline simulator (validated within ~3% of real runs): 1.5B S6 x1.80; longest-repeat x2.04; per-step K x2.11; draft model alone x1.32; hindsight optimum x2.14 (n-gram) / x2.35 (+longest) / x2.78 (+draft). 3B optimum up to x2.53.

## My current reading
Short context: we sit at 62-82% of the weight-read floor, so perfect kernels give +15-25% at most; the real multipliers are (a) fewer bytes per token and (b) more exact tokens per weight read (speculation/batching). Long context: attention is FMA/latency-bound on this GPU; the candidate is cheaper math on a quantized KV cache (INT8 K with DP4A dot products = 4 MAC/instruction) - a new quality tier.

## Questions
1. What would you do to get a step change (>= 1.3x end to end on agent workloads, or attention at long context to >= 85% of bandwidth), given everything refuted above? Rank your top 3-5 ideas by expected gain / effort.
2. Is my "+15-25% ceiling at short context" reasoning wrong anywhere (e.g. tricks that reduce bytes per token without quality loss, or reuse across tokens)?
3. The verify pass costs ~3x its ideal per extra row. Why, likely, and how would you restructure the multi-row GEMV on a no-tensor-core GPU (DP4A only) so verifying 8 tokens costs close to 1 weight read?
4. Long-context attention on this GPU: concrete kernel design (or KV format) that beats an FMA-bound 4 FMA/byte GQA-8 decode, without degrading NLL.
5. Anything in the attached code that looks wrong or wasteful.
