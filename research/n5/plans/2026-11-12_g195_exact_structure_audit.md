# G195 extension: the exact-structure audit of the quantised weights (plan, 2026-11-12)

From the user's 2026-11-12 discussion ("cant we solve it mathematically", the alternative-computation program and its
corrections). Extends FIXES G195 (exact inference with less full-model work). Priority: after the Claude Code backend;
CPU only, offline, no training. Tracks B (behavioural reconstruction), C (algorithm extraction) and E (co-designed
training) need training: blocked by the standing no-training rule (the user's decision) and this hardware; on paper only.

## Foundation (user-corrected wording)
For general dense-model inference, exact computation has no known universal shortcut. The strongest practical
opportunities are sharing, reuse, amortisation, and exploiting special structure in the particular trained function.
("Every weight must be read per token" is a worst-case engineering assumption, not a theorem.)
T_decode ~ max(T_memory, T_compute): batch-1 decode is memory-bound (amortise weight reads: draft-and-verify, batching,
prefix reuse); prefill is compute-bound (q63 trace: GPU busy 99.8%, qgemm2 47%, attention 40%: fusion, kernel
efficiency, fewer redundant operations).

## Scope boundary (user review, 2026-11-12)
Arithmetic substitutions and fusion are **engine optimisation** (D12, the TTFT plan), never evidence for G195 or the
research tracks: their ceiling is a few percent end-to-end, the paradigm question's is unknown. Already in place
[measured by reading the kernels]: exp via __expf (= ex2.approx with log2e folded), online softmax with one division
per row (carthage_prefill_flash.cu:208 / 255), rsqrtf in the norms. Verification stays tiered: byte_identical against
Carthage's own reference build (same binary + inputs -> same bytes), reassociation (logit tolerance), precision
(distributional gates: ppl, GSM8K, long NLL) - an optimisation declares its tier and that tier's gate decides.
Contract additions (user review): (1) byte_identical preconditions, stated and tested, not inferred: fixed launch
geometry from stable inputs, no unordered atomic accumulation, no variable split-k, no library heuristics (Carthage
uses none); the DT1 merge's last-block counter is audited: release __threadfence() at
kernels/carthage_decode_tiled.cu:343 before the ticket atomicAdd(&cnt[grp], 1) == P - 1 at :346, acquire
__threadfence() at :352 before the last block reads the other parts' scratch, parts merged in a fixed order. Test it by
byte identity across geometries (part counts PS / PL, positions both sides of MINPOS, different occupancy), not
compute-sanitizer racecheck (it models shared memory, not this inter-block global-memory hand-off; racecheck stays in
the release gate for shared memory; no compute-sanitizer tool covers this pattern). Reset discipline: the last block
resets the ticket at :347 (atomicExch(&cnt[grp], 0)); each ticket is taken once per launch and the next launch is
stream-ordered, so it is safe; rule: one counter buffer per stream as a static allocation invariant (each stream gets its own buffer at
init, asserted once), with a runtime assert as a debug backstop.
Tests: (a) skew injection in a test-only build (a __nanosleep delay keyed by blockIdx, one run per part index, so each
block in turn arrives last) -> byte identical every run; (b) geometry variation across consecutive launches. (2) Per-kernel tiering: dispatch.json already gives each entry a numerics class; a run's tier is the
weakest tier on its kernel path (enforce from the runtime trace: tests/test_dispatch_kernels.py already asserts the kernels that
actually launch under nsys with 100% coverage; add: each executed kernel's class from its entry, the run's tier = the
minimum over the trace, so a stale config cannot hide a fallback; the name -> entry mapping must be unique: an ambiguous or
unmapped kernel is an error, never a default class). Corollary: a byte_identical claim is scoped to a
named kernel path, not a run; a run that mixes tiers is a precision-tier run, with the byte_identical sub-paths
reported separately (prefill after dp4a QK^T is mixed by construction). (3) Reassociation and precision gates include worst-case inputs: long context and
high-dynamic-range activations (e.g. the 7B's k_proj bias outliers up to 414 that sank per-token int8 K).

## Literature (searched 2026-11-12)
- Limits (conditional proofs): exact self-attention needs quadratic time unless SETH fails (Keles, Wijewardena, Hegde
  2022, arXiv 2209.04881); fast attention needs bounded entries, else even approximation is not truly subquadratic
  (Alman and Song, NeurIPS 2023, arXiv 2302.13214); arbitrary matrices: the Online Matrix-Vector conjecture
  (Henzinger et al., STOC 2015, arXiv 1511.06773). These are guardrails for the
  stated formulations and regimes (OMv is a conjecture, not a proof; Keles et al. and Alman-Song are conditional on
  SETH): no general exact subquadratic attention, but constants, special inputs, prefix reuse and structure stay open.
- Structure: Anand, van den Brand, McCarty (NeurIPS 2025, arXiv 2502.21240): faster M v after preprocessing for
  structured matrices (VC dimension), with real-world matrices often structured; the paper extends the Boolean result to
  non-Boolean matrices via Pollard pseudodimension, so it applies to real / quantised weights in principle; the bound
  depends on each matrix's pseudodimension, and its preprocessing / query model is not a GPU kernel: measure the
  structure first, then separately test whether the algorithm maps to our execution regime.
- An unused exact lever: lossless weight compression. DFloat11 (NeurIPS 2025, arXiv 2504.11651): bf16 30% smaller,
  bit-identical outputs; an ISCA 2026 entropy study (doi 10.1109/isca66397.2026.00024); ZipServ (arXiv 2603.17435)
  fixed-length encoding + fused decompression / GEMM. DFloat11 exploits bf16 exponents: its 30% does not
  transfer to integer codes; the ISCA study covers INT4 / AWQ and reports real redundancy; ZipServ's kernel is built on
  Tensor Cores (the GTX 1650 has none): its encoding may transfer, its speedups may not. Compression changes the
  representation, not the computation: same codes, same arithmetic, fewer bytes - unusually compatible with exactness.

## The audit: exact structure in our actual quantised weights (the 7B .cbin and the dense models)
| check | could unlock | main caveat |
|---|---|---|
| exact-zero codes per matrix / group | sparse execution | sparse indexing overhead at 4 bits needs very high sparsity |
| duplicate / exactly dependent rows | compute once, reuse | must preserve quantisation semantics (codes and group scales) |
| integer-exact low rank (A B = W_int exactly, not approximately) | a smaller exact product | the factorisation must be cheaper than the original GEMV / GEMM |
| entropy of the codes (lossless coding), **per bit plane on the 7B** (3 high planes in VRAM feed qgemm2; the low plane in RAM is read by the CPU residual at 14.5-21 GB/s, the slowest path) | fewer bytes per token, bit-identical (3.5 bits of information per 4-bit code = a 12.5% payload bound, before metadata) | decode cost is a mandatory kill criterion; the low plane's CPU decode may afford more work per byte than the GPU's |
| VC-dimension style structure (Anand et al.) | faster M v after preprocessing | results shown for structured / 0-1 matrices; extension unverified |
| Hadamard rotation applied as a dense matrix where a fast transform fits | O(n log n) instead of O(n^2) | preserve scaling, rounding and quantisation behaviour |

## The entropy audit, per matrix (and per plane)
- global symbol entropy H(X); local / tile entropy over the tiles the kernel actually consumes (global can hide
  incompressible regions); conditional entropy (neighbouring codes / groups predicting one another);
- the real encoded size: tile headers, tables, alignment, indexing, random access;
- the decode cost: cycles and memory traffic to rebuild the exact original codes in the layout qgemm2 (or the CPU
  residual) consumes, before the 64-element accumulation boundaries (the arithmetic path is untouched).
Performance test: T_compressed_read + T_decode + T_compute vs the current read + compute, as sustained end-to-end
decode tok/s on the GTX 1650 - not the Shannon bound, not a paper's Tensor Core speedup.

## Acceptance: three proofs, plus the cost of finding and using the structure
1. **Structural:** the identity holds.
2. **Numerical (execution-trace equivalence):** identical results under Carthage's real arithmetic. For qgemm2 /
   the GEMVs that means integer codes x per-group scales, with the int32 partial sum converted to float every 64
   K-elements (kernels/carthage_qlinear.cu:1421-1425) and accumulated in a fixed order. So:
   - the full dot product must match, AND every 64-element integer partial sum must match;
   - the factorisation must preserve the original K grouping (one that mixes values across 64-element groups cannot
     satisfy this automatically);
   - the FP32 conversion and accumulation sequence must be the original's.
   (int32 two's-complement addition is associative even with wrap, so integer order alone cannot differ; the chunk
   boundaries are the real constraint.) The kill test compares the original and factorised paths at every chunk
   boundary, not only the final outputs.
3. **Performance:** end-to-end tok/s / TTFT faster on the GTX 1650, including discovery and execution overhead.
Passing only 1 and 2 never merges. Every observation becomes a falsifiable hypothesis with a predicted cost before any
engine code (CLAUDE.md: predict -> trace -> explain a > 15% miss). A negative result is recorded as eliminating that
shortcut class for those weights.

## Steps
1. A CPU tool over the .cbin's codes and scales: the four checks per matrix, a JSON report with counts and the
   predicted saving per structure found [calc].
2. For any structure with a predicted saving >= the noise floor: a chunk-boundary differential test on CPU (bit-exact
   per 64-element partial sum), then a kernel microbenchmark, then an end-to-end A/B, each a kill point.
3. Record the result in FIXES G195 (found / killed with the evidence).

## Findings to register (FIXES) at commit
- G195 update: this audit, its acceptance rule and the corrected foundation wording.
