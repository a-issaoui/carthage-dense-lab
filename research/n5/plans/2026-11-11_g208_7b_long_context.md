# N5 G208: the 7B's context beyond 10k on the GTX 1650 (staged plan, 2026-11-11)

## Where it stands (measured unless marked)
- Ceiling today: **10,240 positions at LO 0** (low-plane cache off), 1 slot, VRAM cap 3,600 MiB: 3,567.8 MiB after load,
  exact K3 == K0, 20.8 tok/s (research/x5/PLAN.md:1898-1906, 1969-1976). The served LO 240 costs 272 MiB and does not fit
  8k under the cap (VRAM model: 3,715.9 MiB at 8,192).
- Fixed: the arena (high planes + head + embeddings on the device) 2,808 MiB; growing: the KV group, fp16 K and V,
  natural order, 56 KiB per token (28 layers x 2 x 4 KV heads x 128 x 2 B) [calc]; RoPE sidecars to 10,240 exist.
- Headroom for KV at LO 0 under the 3,600 cap: ~650 MiB [calc from the VRAM model] = ~11.6k tokens at fp16.

## Stages, cheapest and safest first (each its own gate; numbers [calc] from 56 KiB / token and ~650 MiB)
1. **KV8V (int8 V, fp16 K), the dense engine's passing scheme (G156: ppl +0.06%, GSM8K C +1.0 [-1.2, +3.2] on 0.6B):**
   42.9 KiB / token -> ~15.1k tokens at LO 0 (+48%). Work: the 7B main cache to the dense KV1 layout (so the dense
   writer launch_rope_kv8 and readers DT1 / DT1R / kv8 decode / PA2_kv8 apply); int8-V variants of the three draft
   attention kernels (gqa_part + merge, the one-row kernel, the rows kernel) or a fp16 ring next to an int8 main cache;
   O18b replaced by DT1R for verify (a different numerics path: precision tier, gated). Gates: exactness K3 == K0 on the
   new path; WikiText-2 ppl (583 chunks) vs the fp16 cache, CI upper bound <= 1.002; GSM8K D lower bound >= -2 points;
   decode tok/s at 4k / 8k / 15k.
2. **Per-channel int8 K (KIVI, arXiv 2402.02750):** per-token int8 K failed AG1-KVQ on this model (k_proj bias outliers
   up to 414), so K needs per-channel scales; with V8 -> 28 KiB / token -> ~23k tokens. A new quantizer and readers:
   its own plan after stage 1, quality-gated (tier: precision).
3. **32k needs ~4-bit KV (QuantSpec upper / lower split, arXiv 2502.10424) or host-resident old KV** (PCIe gen3 x8 here:
   ~7 GB/s theoretical, so every decode step reading 32k x 56 KiB from host is ~250 ms [calc] - only a 4-bit, mostly
   on-device cache is plausible). Research item, after stage 2.

## Order and cost
Stage 1 is the step-4 deliverable (largest gain per risk, reuses gated dense kernels); stages 2-3 are registered as
their own plans. Estimated stage 1 size: ~1-2 days of implementation + tests + one quality queue (ppl ~80 min, GSM8K D
~100 min) + a timing queue.

## Plan review, Codex round 1 (2026-11-11, research/n5/results/g208/codex_g208_plan1.txt): 8 P0 + 4 P1, all accepted
The stage-1 text above is an outline; these are requirements the detailed stage-1 design must meet before any code:
1. A byte ledger from measured allocations (the measured 3,567.8 MiB at 10,240 leaves ~592 MiB, i.e. ~14.1k tokens at
   42.9 KiB / token, not 15.1k), including scales, padding, the ring, the RoPE table, allocator rounding and peaks.
2. RoPE sidecars generated through the chosen maximum position (tools/rope_extend.py), in the ledger, and gated at
   10,239 / 10,240 / 10,241 and the last legal position against a reference.
3. A repository-derived writer / reader matrix for the cache (prefill, decode, draft writes, verify commit / rollback,
   ring, reset / reuse, every reader, every fallback and tail path), each row with its new-format owner and test.
4. One ring representation, decided with its write / read / commit / rollback / wrap semantics and VRAM.
5. DT1R in place of O18b with differential tests vs a reference (masks, row counts, partial blocks, acceptance, cache).
6. Multi-slot: capacity over the sum of rounded per-slot allocations, overcommit refused before mutation, isolation tests.
7. Prefill: cache-content and logit differential tests (one-token, tails, block boundaries, beyond 10,240).
8. Exactness defined against a pre-change fp16 oracle (within its range) and a memory-rich fp16 reference beyond it,
   comparing logits, acceptance traces and lengths, not tokens alone.
9. Quality gates with a frozen 7B fp16 baseline, paired statistic and CI, fixed decoding config, and a long-context
   corpus whose scored tokens lie beyond 10,240.
10. Pass / fail speed limits (prefill, K0, K3, verify latency) with the selected kernels and peak VRAM recorded; the 15k
    run must use the intended path.
11. One startup-selected cache-format mode covering the whole writer / reader set; mixed capability fails init; fp16
    stays the explicit rollback within its old limit.
12. Stage 1 is stated as an LO-0 capacity result; any served-LO (240) context claim needs its own measured VRAM result.
Next: the detailed stage-1 design (starting from items 3 and 1), then Codex round 2.
