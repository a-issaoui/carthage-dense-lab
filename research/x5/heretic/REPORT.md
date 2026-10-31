> **Provenance.** Written by the heretical-research workflow (59 agents, run wf_2c7c1d47-480, 2026-10-31); the
> report agent could not write files, so its text was saved here by the main session, with three corrections:
> (1) the summary and F2 said H03's TTFT is "roughly equal" to llama.cpp; the step 0c measurement says llama.cpp's
> warm turn-N TTFT is 122-1577 ms (1.5B, fa off), and H03's 66-81 ms is calculated only, so no comparison is made;
> (2) "reuse covers floor128" corrected to 64-token alignment (step 0c reused 1024-1728 rows);
> (3) the F3 "[M]" batched rates (1.5B 502/794/967, 3B 268/383/473 tok/s at N=4/8/16) are this branch's step 0b
> runs, as is the llama.cpp -np comparison. Nothing in F1, F2 or H03 has run on the GPU.

SUMMARY (15 lines)
1. We tested 33 hypotheses and 6 combinations. Every idea for beating "one full weight read per novel token" died on measured evidence or arithmetic; plain decode already runs at 74-79% of the bandwidth floor [C].
2. What survives changes the shape of the work, not the model: rows per weight read (F1), never recomputing a prefix (F2/H03), and one weight scan shared by independent jobs (F3).
3. F1 (canonical GQA-batched attention, same results whatever the row count): static bound 84.6 µs/layer, conservative 129, hostile 213-243 (kill line 269) [C]. 0 spills [M]. Replay: code_edit B 5.50x vs 3.83x today [C]. Nothing has run on the GPU yet.
4. F1's main risk is single-row decode. The hostile estimate (17.0 / 46.8 µs) breaks both kill lines (13.5 / 42.4 µs). Reaching 8x on code_edit also needs a 16-row GEMV at about 0.49 ms/row, against 0.87 measured, and S5a already failed to get there.
5. F2: the bit-exact class-major qgemm2 is confirmed in emulation (0 of 9.96M outputs differ [M]), but it costs 174 registers and drops to 1 block/SM. The pre-registered rule redirects to H03 only.
6. H03 (idle-time re-prefill plus the validated 64-row reuse): 1.5B turn-N TTFT goes from 474 / 382 ms to 66 / 81 ms (sets A / B) [C], which is 87-96% of what full H29 would give. Against llama.cpp: see the correction note at the top.
7. F3 (continuous batching of independent jobs): GSM8K-D at N=16 gives 4.43x over plain and 3.77x over P1 on decode [C]. End-to-end it is 2.55x, or 4.02x if each item's prompt KV is shared [C]. Against llama.cpp -np 16 it is 3.2-3.6x [M]. The technique is established, not new.
8. RU1 (zero-weight fallback chains) is killed by its own rule: 1.5B json +2.5% and math +4.3% missed the bars, though 3B gained +26% / +10.5%. RU2 (fp16 attention chains) is inconclusive: only 1 of 8 rows finished, with 0 flips and a peak partial of 7.2k against a 16k kill line.
9. Novelty: F1 and F2 are variants of published work, and F3, RU1 and RU2 are established. H04, H06 and H08 already have published prior art.
10. Best credible decode ceilings [C]: code_edit about 5.5x (8x only with the GEMV fix), agent 2.7-3.4x, json about 2x, rag about 1.6x, math 1.3-1.45x, chat about 1.2x.
11. The hindsight copy oracle caps chat at 1.67-1.81 and math at 2.20-2.55 tokens per unit cost; 5x needs 2.96-3.33 [C]. There is no 5x for a single chat or math stream without training.
12. The 5-10x on chat and math content exists only as aggregate throughput over independent jobs (F3), not as latency for one answer.
13. Next step 1: ship H03 after a GPU byte-identity test against a cold prefill, and require TTFT ≤ 90 ms.
14. Next step 2: GPU microbenchmark of the F1 kernel against R16 ≤ 168 µs, the single-row kill lines and bitwise equality across row counts, with llama.cpp's flash-attention timed on the same card as a yardstick. Step 3 is the F3 batched eval runner, after a batch-1 vs batched invariance test.
15. Close the listed rejected items, and state plainly that single-stream chat and math stay at about 1.1-1.5x over plain under the current constraints.

---

# Heretical research run: final report (Carthage, GTX 1650, research/x5)

Audience: the project owner. The question is whether 5-10x faster local inference is possible on this machine without training and without losing quality.

Every number carries a label: **[M]** measured on this machine; **[C]** calculated from measured parts, with assumptions stated; **[H]** hypothesis.

Terms used throughout:
- **P1**: the shipped exact longest-suffix proposer.
- **plain**: one-row greedy decode.
- **c(R)**: cost of an R-row verify pass relative to one row.
- **S**: decode speedup.

Fixed facts:
- 1.5B decode: 5.90 ms at ctx 512, 6.71 ms at ctx 2048 [M].
- c(R) for 1.5B at ctx 512, R = 2/4/8/16: 1.23 / 1.40 / 1.79 / 3.04 [M]. At ctx 2048: 1.35 / 1.60 / 2.30 / 4.30 [M]. 3B at ctx 512: 1.14 / 1.37 / 1.95 / 3.25 [M].
- The R16 pass at ctx 2048 takes 28.85 ms: GEMV 13.97, attention 14.19, other about 0.7 [M, nsys].
- Weights read per pass: about 0.82-0.87 GB [C]. That puts the bandwidth floor at 4.36-4.64 ms, and plain decode runs at 74-79% of it [C].

## 1. Are we approaching the problem completely wrong?

Partly yes, though not the way the brief hoped. On this card, exact inference speed is set by how many useful rows share one weight read. That number is a property of the workload's redundancy, not of how the transformer is executed: copied text, independent sibling jobs, repeated prefixes, and idle time before a request.

We tested 33 hypotheses and 6 combinations. Every one that tried to escape "one full weight read per genuinely novel token" died on measured evidence or arithmetic. That list covers superposition, Strassen/Winograd, cross-layer folding, stale asynchronous layers, copy-twin deltas, certificates instead of compute, extra physical channels, fixed-function graphics units, entropy-gated bit-planes, calculators, templates, self-corpora, workspace corpora and Parareal. Plain decode already sits at 74-79% of the bandwidth floor [C], weights below 4 bits are closed, and with training ruled out the information needed for novel text exists only in the weights.

What survives changes the shape of the work:
- **F1**: make an exact verify row cost roughly its own MACs, so copy-heavy output becomes nearly as cheap as prefill.
- **F2/H03**: never recompute a prefix, and do the rest of the prefill in idle time.
- **F3**: give independent jobs one shared weight scan.

These give about 5.5x decode on code_edit [C, not measured], 5-7x turn-N TTFT [C], and 4.4x decode / 2.5-4x end-to-end on batches of independent jobs [C]. They give no credible 5x for a single chat or math stream: that stays at about 1.1-1.5x over plain [C], on top of the existing exact 1.7-2.8x lead over tuned llama.cpp [M]. None of the survivors is a new primitive: F1 and F2 are variants of published work, and F3 is established.

## 2. Hypothesis register

### 2a. What each hypothesis does

| ID | Idea | Assumption challenged | Eliminates | Work goes to | Exactness | Hardware |
|---|---|---|---|---|---|---|
| H01 | Long exact copy drafts verified at prefill rate | Multi-row verify is expensive, so drafts must be short | Per-row KV re-reads; R1 passes on copy runs | Idle DP4A capacity, shared-memory tiles, rejected tail rows | Only in a tier that is the same at every row count (qgemm2 ≠ qgemv2 order) | GPU |
| H02 | DP4A plus exact-integer FFMA in one GEMV | One pipe per quantized kernel | None | FP32 pipe | Bit-exact | sm_75 |
| H03 | Idle-time pre-prefill of streamed input and the previous answer | Prefill starts when the request is complete | Nothing; tail prefill moves off the critical path | Idle GPU, an append API | Exact via the existing aligned-reuse rule | Idle GPU, CPU |
| H04 | Decode before Enter, then verify the stale answer | The prompt is a finished object | Post-Enter decode, on a hit | Typing and pause time; wasted drafts | Exact only with aligned rollback and R ≤ 16 | Idle GPU, keystroke API |
| H05 | Model role-plays the next user turn or tool output | Generation is caused by input | As H04, on a hit | Reading time, mostly wasted | Exact | Idle GPU |
| H06 | Precompute answers to the top-k next turns | Generation starts after the request | Whole response, on a hit | Think time, k branches | Exact only for byte-identical requests | Idle GPU, sandbox |
| H07 | Sibling and lineage answers as drafts, plus an exact-repeat cache | Requests are independent | Weight sweeps for predicted tokens | Host store, CPU index | Exact | CPU, RAM |
| H08 | Cross-sample drafting for best-of-n, plus vote stopping | Samples are independent | Passes spent on shared phrases | Extra verify rows | Per-stream distribution exact | GPU |
| H09 | Context-keyed shared Gumbel noise | Independent samples need independent noise | Divergent rephrasing | Sampler; vote diversity | Each sample's marginal exact, joint not iid | Sampler |
| H10 | Idle-time self-corpus | Idle hours are worthless | Passes on stereotyped phrasing | Idle GPU, RAM | Exact | GPU, RAM |
| H11 | Workspace / repo / git as a corpus | Only the context is worth copying | Passes on workspace text | CPU index | Exact | CPU |
| H12 | Phase-locked template proposer | Drafts must be exact suffix copies | Re-sync passes | CPU DP, speculative rows | Exact | CPU |
| H13 | Calculator and closure proposers | Only the model predicts novel tokens | Passes on computable tokens | CPU | Exact | CPU |
| H14 | Use every channel (PCIe, CPU, iGPU, TMU, ROP) | Only GDDR and the SMs do work | Part of the bytes and MACs | Other channels, sync | Exact only for integer splits | Laptop |
| H15 | Superpose candidates in one row | Each candidate needs its own row | (Claimed) K-1 rows | Demodulation (impossible) | Impossible | GPU |
| H16 | Integer delta from the copy-source twin | Every row needs the full K×N product | MACs for zero deltas | VRAM memo | Only in a shared-scale tier | GPU |
| H17 | Logit Parareal with a zero-weight coarse model | Rejected rows are wasted | Surprise passes | Wide windows | Exact | GPU |
| H18 | Freivalds-certified activations | Checking costs as much as computing | R-1 rows of MACs | A prover (none exists) | Needs an exact prover | GPU |
| H19 | Strassen / Winograd over tokens | R rows need R·K·N multiplies | 1/8 to 1/2 of the multiplies | More bytes or adds | Strassen not exact; Winograd overflows int8 | GPU |
| H20 | Fold linear maps across RMSNorm | Layers must be applied separately | None | Merged matrices | Requantization not exact | GPU |
| H21 | RoPE-shifted KV reuse plus repair | KV depends on the whole prefix | (1-f) of prefill | KV store | Not exact | VRAM/RAM |
| H22 | Fork one user's work into batched streams | One user means one stream | (N-1)/N of weight reads | Private KV | Exact for independent branches | GPU |
| H23 | Draft on the CPU memory channel | Draft and verify share a channel | GPU draft time | CPU, DRAM | Exact | CPU |
| H24 | Layer-0 QKV table | Every layer is computed at runtime | Layer-0 QKV GEMV | 622 MB table | Exact | VRAM |
| H25 | TMU / BC4 / SASS immediates as weight decoders | Weights are fetched as data | Unpack and MAC instructions | TMUs, I-cache | (a)(b) not exact | TMU |
| H26 | Compression bound on proposers | More proposer engineering pays | Research cost | CPU | n/a | CPU |
| H27 | 1.5B answer first, then exact 3B | One request, one model | 3B passes where the models agree | 1.5B generation | Each tier exact | Both models |
| H28 | Entropy-gated bit-planes | Every token deserves the same bits | Low bit-planes | Refetches | Not exact | GPU |
| H29 | Batch-invariant content-addressed KV | KV is a by-product of the execution path | All re-prefill | Kernel slowdown | Exact in a new tier | GPU, RAM |
| H30 | Line / diff-aligned drafts | The token suffix is the key | Failed drafts at edits | CPU | Exact | CPU |
| H31 | Consume the unverified draft early | Nothing before verify | Perceived latency | Rollback | Only the final output is exact | CPU/GPU |
| H32 | Overclock plus ABFT | The hardware must stay in its safe envelope | None | Clocks | Not bit-certifiable | Clocks |
| H33 | Asynchronous stale layers | Lock-step layer execution | None | Reordering | Stale variant not exact | GPU |

### 2b. Ceilings, experiments, verdicts

| ID | Claimed | Reviewed ceiling | Smallest experiment (status) | Verdict | Fatal flaw |
|---|---|---|---|---|---|
| H01 | code_edit 5.8-7.4x [C] | Raising the draft cap from k15 to k255: -7% to +1% [C]. The kernel half is 8.6 / 8.2x only with GEMM at 0.49 ms/row and attention at 40% of peak [C] | Replay done; became F1 | weak | The long-draft half adds nothing. qgemm2 is not exact and clamps to 128-row tiles (~54 ms) |
| H02 | +11-31% [C] | ≤1.00x [C] | ncu pipe counters | reject | IDP4A and FFMA share the FMA pipe (Nsight guide). The kernel is limited by occupancy and L1 |
| H03 | 2.5-60x TTFT | TTFT 467 to 66-81 ms (5-7x) [C]; per turn 1.17-1.29x [C]; about 2.3x at 512 alignment | Replay done (F2) | weak, ship | No compute is removed. The tool leg has no data. Needs a 64-row validation record |
| H04 | 5-10x post-Enter | 1.0x throughput; at most 5.2x if the draft equals greedy; near miss about 1.06x [C] | C2 proxy | reject | Prior art: LiveKit, SSBD 2509.21740, LiveMind |
| H05 | 4-7x on hit | Different-input dreams +0-2% over P1; same-input 1.22-1.70x [C] | Replay done | reject | The next input cannot be guessed |
| H06 | 1/(1-h) | ≤1.19x at h=1 on approval turns [C] | Needs logs | reject | Hit rate and coverage are anti-correlated. Prior art: arXiv 2510.04371 |
| H07 | about 1.6x | +23% over P1 with one sibling (3B, 81 items, proxy); +14% on sampled regenerate; cap 4.92-5.26x [C] | Edited-prompt replay pending | weak | Above 5x only for exact repeats, which is just caching. Prior art: SuffixDecoding |
| H08 | near greedy wall | Drafting saves 2.4-2.9% of wall; a first-2-agree stop saves 12% with the vote unchanged on 70/70 items [C] | Done | reject | Stragglers are 5.1% of wall. Prior art: 2503.05330 |
| H09 | tau 3-5 [H] | 0.2% of passes fixable at θ=0.8; tau stays 2.08 [C] | Done | reject | The settings that help destroy vote diversity |
| H10 | chat +13-30% | math +3.4% / +4.5% (oracle +12.5%) at 107k tokens; chat f(4)=0.002 [C] | Done | reject | More matches, but no better selection |
| H11 | agent +25-51% | Coverage 0.8% / 0.3%; time +0.2% / -0.2% [C] | Done | reject | The missing tokens are novel text |
| H12 | json about 1.9x | Clean json +1.5-3.0%; 3B +0.6-1.4%; chat -3 to -12% with a loose lock [C] | Done | reject | Guessing where a value ends costs as much as it saves |
| H13 | math +7% | +3.4-4.6% tokens per pass, +1.0-3.9% time; oracle +11% [C] | Done | reject | Amdahl: result tokens are 7.3% of math output |
| H14 | about 1.1x | ≤1.125x memory-bound, ≤1.25x compute-bound; CPU split 0.50x [C] | None needed | reject | Even all channels together add ≤12% of GDDR bandwidth |
| H15 | K-fold | ≤1.0x; residual median 0.95 [M] | Done | reject | Counting argument |
| H16 | about 2x | 3.4% exact zeros (needs 90%) [M, 0.5B] | Done | reject | Copy twins diverge from layer 1 |
| H17 | 2.4x chat [H] | 1.06-1.34x [C]; G0 argmax equals the input token 100% of the time [M] | Partial | reject | Reduces to Jacobi |
| H18 | c≈1 | ≤1.0x [C] | None needed | reject | No cheaper exact prover exists |
| H19 | 0.59x MACs | 0.78-0.88x; Winograd wrong on 99.8% of int8 lanes [M] | Done | reject | Trades MACs for equal-cost bytes or adds |
| H20 | — | 0.55-0.76x; full unroll about 81x the bytes [C] | Arithmetic | reject | The residual must exist |
| H21 | 9x TTFT | rag shifted repeats 0%; mix 1.08-1.12x [C] | Done | reject | Not exact, and exact reuse dominates |
| H22 | 4.4-5.2x | N8 at ctx 2048: 2.80x over plain, 1.30x over P1 on agent [C] | f unmeasured | weak, became F3 | Unknown forkable share; straggler tail |
| H23 | about 1.75x | ≤0.66x on 1.5B, ≤1.27x on 3B [C] | None needed | reject | The CPU draft takes ≥9.0 ms per token |
| H24 | 1.002x | 1.002x [C] | None needed | reject | Touches 0.2% of bytes |
| H25 | ≤1.05x | ≤1.05x; BC4 2.19-2.29x the W4 MSE [M] | Done | reject | Not the bottleneck |
| H26 | formal closure | Copy oracle: chat 1.67-1.81, math 2.20-2.55 tokens per unit cost vs 2.96-3.33 needed [C] | Done | reject (bound kept) | Greedy output is a deterministic function of the prompt, so H(Y\|S)=0 |
| H27 | 1.24-1.38x | 1.02-1.18x; exact 3B at 0.66-0.80x; 1.5B scores -16.2 GSM8K points [M] | Done | reject | Almost no verbatim agreement between models |
| H28 | 1.37x | ≤1.38x; the exact version is ≤1.41x [C] | None needed | reject | Truncation error 15.2x W4 [M] |
| H29 | 50-300x resume | mix 1.07-1.08x, agent 1.22-1.24x [C] | F2(a) done | weak | Amdahl. Prior art: SGLang deterministic mode |
| H30 | — | +1% code_edit, +1.7-2.6% agent [C] | Done | reject | Drafting is already saturated |
| H31 | — | Drafted tail is 0-5% of cost; ≤2x structurally [C] | Done | reject | No compute removed |
| H32 | +5-15% | 1.04-1.09x; 1.00x vs llama.cpp [C] | Read-only query | reject | Against the user's stock-GPU decision |
| H33 | ≤1.34x | Stale variant agrees 0.6-5.7% of the time [M]; cap 1.21-1.25x [C] | Done | reject | Tokens per weight read unchanged |

## 3. Combinations

| ID | Combination | Reviewed | Verdict | Why |
|---|---|---|---|---|
| C1 | One canonical kernel family (H29+H01) | 8.4x needs attention at 40% of peak and GEMV at 0.49 ms/row. At the measured 15% attention: code_edit B 5.2-5.3x, mix 2.1x vs 1.82x [C]. Long drafts +0.5% / -1.4% | weak, became F1 | The gain rests on an attention speedup that has not been measured |
| C2 | Pre-prefill + stale answer + prefill-rate verify | Median longest common prefix after dropping the last word is 5 tokens (n=8); post-Enter speedup 1.06x [C] | reject | Answers diverge almost at once |
| C3 | Shared-prefix fork + straggler drafts | Drafts add 0-13%; agent vs P1 1.48-1.61x; code_edit 0.84-1.02x [C] | reject, became F3 | Attention is instruction-bound; the engine is already batch-invariant |
| C4 | Shallow-layer Parareal | Shallow logits agree with the next token 0.00-0.01 of the time; ≤ Jacobi + 2 points [M] | reject | No next-token information in shallow layers |
| C5 | Cheap-row arbitration | One longer chain beats several short ones in 4/4 json pairs [C] | weak, became RU1, killed | Width costs depth |
| C6 | Attention on the FP16x2 pipe, overlapped with GEMV | Pipe ceiling 1.33-1.6x; overlap impossible because the register file is full [M]; +2-11% [C] | weak, became RU2 | The costs add instead of cancelling |

## 4. Finalists

### F1: canonical GQA-batched attention that gives the same result at every row count (C1, attention first)

**Architecture.** One attention kernel serves R=1 decode, verify with R ≤ 16, and prefill:
- 64-position fp32 KV tiles in shared memory.
- All R×G query rows of a KV head form one SGEMM tile. G=6 for 1.5B and G=8 for 3B, so R16 gives 96-128 rows.
- 4×4 register microtiles with a sequential d-chain for QKᵀ, then PV.
- Online softmax in key order, with tiles merged in tile-index order.
- A fixed split size at R=1.
- The GEMV is left unchanged; for R ≤ 16 it is already invariant to row count [M].

Most of this exists already as PA2 (`kernels/carthage_prefill_flash.cu`), which rejects G=6 and M ≤ 16. F1 extends it to handle those cases, pins the split and merge order, and adds the verify and R1 paths.

**Mathematics.**
- S = A/c(R), with c(R) = (GEMV + attention + other)/pass(1).
- At R16 and ctx 2048, attention is 14.19 of 28.85 ms [M], and today's kernel runs at 13.3% of FP32 peak [M].
- In a register-blocked kernel each output's reduction is one sequential chain inside one thread, so it does not depend on R. Only the softmax merge order across tiles has to be pinned.
- Work: 172,032 FLOP per row-key over 28 layers, or 201 MFLOP per layer at R16/L2048 [C].

**Execution flow.**
1. QKV GEMV.
2. Canonical tiled attention.
3. O and FFN GEMVs.
4. Argmax per row, accept the longest matching prefix, truncate the KV pointer.

**Memory and bandwidth.**
- Weights: 0.82-0.87 GB per pass, read once [C].
- KV: 28,672 B per token on 1.5B, so 58.7 MB per pass at ctx 2048, read once per tile for all R×G rows [C].
- The kernel is bound by the FMA pipe: static bound 84.6 µs/layer, which is 79.6% of peak [C].

**Correctness.**
- This is a new numerics tier. R=1 attention changes too, so it needs perplexity and GSM8K set D non-inferiority.
- Inside the tier, results are bitwise identical across row counts. That is argued from the source code and has not been run.
- Prior art shows that bitwise-equal attention alone does not guarantee end-to-end equality (Phase-Scoped QB diverged at token 81). RMSNorm, RoPE, the KV store and the GEMV must also be pinned.

**Comparison with conventional kernels.** A conventional verify recomputes attention per row. llama.cpp's tile flash-attention packs GQA, but it varies config, splits and kernel with R and only packs power-of-2 G, so it is not invariant to row count.

**Minimal implementation.** `research/x5/heretic/F1 (C1, attention first)/cfa_probe.cu`, about 150 lines. It compiles; it has never been launched.

**CPU experiment: all pre-registered success conditions passed.**

| Metric | Value | Threshold |
|---|---|---|
| Registers / spills | 95 / 111 regs, 0 spills [M] | 0 spills |
| Static bound, R16 L2048 | 84.6 µs/layer [C] | ≤168 |
| Derate (measured/static): decode kernel / PA2 | 1.525 / 0.97-1.10 [C] | — |
| Conservative prediction | 129 µs [C] | ≤269 |
| Hostile prediction | 213-243 µs [C] | ≤269 |
| Replay code_edit B | 5.50x (k63) / 5.74x (k15), vs 3.83x today [C] | ≥5.0 |
| Replay agent B | 2.66-2.70x, vs 2.16x [C] | — |
| Hostile replay, code_edit B | 4.81-5.11x [C] | — |
| R1 at ctx 512 / 2048 | Static 2.1 / 7.8 µs; wave-quantized 13.3 / 33.1; with unoverlapped memory 17.0 / 46.8, which exceeds the kill lines (13.5 / 42.4) [C] | ≤13.5 / 42.4 |

**Verdict: alive, but calculated only.** Single-row decode is the main risk. The gain is attention-only: about +43% on code_edit.

**Prior art: variant.** Related work: llama.cpp tile flash-attention (PR #7314, #16492), Thinking Machines batch_invariant_ops, Vosti (2609.38981), SGLang deterministic mode, vLLM RFC #54506. I found no published fixed-order fp32 kernel that packs all R×G rows (including G=6) on a GPU without tensor cores and is the same kernel for R=1, verify and prefill. Hostile note: llama.cpp treats compute capability 7.5 as HMMA-capable, and the HMMA rate on TU117 is unverified, so llama.cpp's flash-attention should be benchmarked on this card.

**GPU gate.**
- Pass: R16 L2048 ≤168 µs; R1 ≤13.5 / 42.4 µs; bitwise equality for R ∈ {1, 16, 64} and the prefill tiling; c(16) at ctx 2048 ≤2.6; then the quality gate.
- Kill: >269 µs, any R1 time above its line, or any bit mismatch.

### F2: exact stateful session substrate (H29+H03), redirected to H03 only

**Architecture.**
- H29: qgemm2 visits groups class-major (g mod 8), keeps a running partial and a total, and uses a pinned `__fmaf_rn`. This reproduces qgemv2's cross-group fp32 order, so prefill KV equals decode KV.
- H03: in idle time, re-prefill prompt + answer through `prepare()` at the validated 64-row alignment, so the next turn prefills only a 24-87 token tail.

**Mathematics.**
- Causality makes a prefix's KV final the moment the prefix exists.
- DP4A group sums are exact int32, so only the fp32 sum over 24-140 groups depends on order.
- TTFT is about 100% tail prefill: slope 1.16 ms per token, intercept about 0 [M].
- Today reuse covers previous-prompt rows only, at 64-token alignment (step 0c: 1024-1728 rows reused); generated-token KV is discarded [M].
- The next prompt is the previous prompt + output + 24-30 tokens [M].

**Memory.** KV is 28,672 B per token (1.5B) and 36,864 (3B). A 2k session is about 59 MB [C]. Each idle re-prefill costs 0.3-0.6 s of GPU [C]. Decode is unchanged.

**Correctness.**
- H03 inherits the EC1 v1 exact rule (36/36 [M]).
- It needs the per-build 64-row validation record, which is absent on this checkout. Without it the gain falls back to about 2.3x.
- Needs canonical retokenization: 2 of 75 rows are non-canonical BPE [M].

**Comparison with conventional engines.** vLLM, SGLang and llama.cpp `cache_prompt` all reuse generated KV, but not bit-exactly; llama.cpp issue #28527 shows a greedy token flip. Measured llama.cpp warm turn-N TTFT on this card is 122-1577 ms for 1.5B (step 0c, fa off, its prefill settings not yet checked) [M]; H03's 66-81 ms is calculated, so no speed comparison is claimed until H03 runs.

**CPU experiment: the outcome was REDIRECT.**

| Metric | Value |
|---|---|
| Class-major vs qgemv2 emulation | 0 of 9.96M outputs differ [M] |
| Today's qgemm2 vs qgemv2 | 0.055-0.063% of fp16 outputs differ; down_proj 0.11% [M] (pre-set bar was 0.1%) |
| Kernel cost | 128 to 174 registers; 2 to 1 blocks/SM; forcing 2 blocks spills 216-288 B [M] |
| Calibration | 473.9 predicted vs 467 ms measured [C] |
| 1.5B median TTFT, today64 → H03@64 → H29, sets A / B | 473.9 / 381.6 → 66.4 / 81.3 → 35.6 ms [C] |
| 3B, H03@64 | 87-88 ms [C] |
| H03's share of H29's TTFT gain | 87-96% [C] |

**Prior art: variant.** vLLM batch-invariant mode, Thinking Machines, LLM-42, CachedAttention, LiveMind, TokTier.

**Gate.**
- Pass: byte-identical results against a cold prefill on EC1 and the 6 s0c turns, with 1.5B median TTFT ≤90 ms.
- Kill: any mismatch, or the 64-row alignment cannot be validated.

### F3: one weight scan for many exact independent streams

**Architecture.** Continuous batching with slot refill over a single user's queue of independent jobs: evals, best-of-n, map over files, tests. Each stream has private KV and no prefix sharing. Dependent forks are out of scope.

**Mathematics.** Aggregate speedup = N/c_N(ctx). Measured at short context:

| Model | 8 streams | 16 streams | Single stream |
|---|---|---|---|
| 1.5B | 794 tok/s (4.8x) | 967 tok/s (5.8x) | 166.9 tok/s |
| 3B | 4.4x | 5.45x | — |

All [M].

**Memory.**
- 3B with 16 jobs of 505 tokens: 2,439 MiB [C], within budget.
- Agent B traces at 2.9k context: 3,624 MiB [C], over the 3,400 cap. Needs paging or N=8.
- The KV-read correction is 4.3% of step time [C].

**Correctness.**
- Outputs are bit-identical across batch sizes 4, 8 and 16 and across duplicate slots [M].
- Batch-1 vs batched has not been tested; the 233/233 check compared two batch-1 paths [M].
- For contrast, llama.cpp is not batch-invariant [M].

**Comparison: established technique** (Orca, vLLM, SGLang, BatchLLM, ExLlamaV2). Against llama.cpp `-np 16`, measured decode aggregate is 3.2x for 3B and 3.6x for 1.5B [M]. End-to-end aggregate at N=16 is 316.5 tok/s (3B) and 643.4 tok/s (1.5B) [M].

**CPU experiment: alive.**

| Metric | Value |
|---|---|
| GSM8K-D, N=16, decode vs plain / P1 | 4.43x / 3.77x [C] (thresholds 4.0 / 3.0) |
| N=8 / N=4 vs plain | 3.78x / 2.78x [C] |
| Idle-slot P1 drafts | +0% [C] |
| End-to-end, each job prefills its own prompt | 2.55x / 2.25x; prefill is 55% of wall [C] |
| End-to-end, one prefill plus a KV copy per item | 4.02x / 3.44x [C]; assumes prefill is deterministic [H] |
| B traces, N=16 vs P1, decode / end-to-end | 1.62-1.82x / 1.40-1.51x [C] |
| Cost model vs measured | 5-11% pessimistic [C] |

**GPU gate.**
- Pass: zero mismatches between batch-1 and batched outputs, and GSM8K-D at N=16 ≥3.5x end-to-end over serial P1.
- Kill: any mismatch, or <2.5x.

## 5. Runners-up

**RU1 (C5): zero-weight fallback chains.**
- Prior art: established (llama.cpp ngram-cache, Hierarchy Drafting, SuffixDecoding, SAM, ToolSpec).
- Result, q15 with gate m4/L1: set B json +2.5% [90% CI -0.6, +7.9], math +4.3%; code_edit -1.36% and rag -1.48%.
- Result, q3b with gate m3/L2: json +26.2% and math +10.5% on C1a; +21.5% / +7.9% measured. GSM8K-D +5.6% measured, +8.5% on C1a [C].
- Verdict: killed by its own pre-registered rule, which required both models to pass.

**RU2 (C6): fp16 HFMA2 chains of 4 or 8 terms.**
- Prior art: established (FABsum, exllamav2, FasterTransformer, SageAttention). llama.cpp already uses fp16 P·V on Turing and backed off fp16 q·k after overflow problems.
- Result: 1 of 8 rows finished. 0 flips, though that row's minimum logit margin was 4.5, so it had little power to detect them. Perplexity ratio 1.0000004. Largest q·k partial 7,204, in layer 0, which is 2.27x below the kill line [M].
- Verdict: inconclusive.

## 6. Per workload class

| Class | Today, P1 vs plain [M] | Best credible single-stream decode | Other axes | Bound |
|---|---|---|---|---|
| code_edit | 3.80x | About 5.5x with F1 [C]; 8.0-8.4x only with the GEMV fix [C from H]; about 3.0-3.6x wall time | Batching gives no gain over P1 | 5.26x / 3.72x verify cap on today's curve |
| agent | 2.15x | 2.7-3.4x [C] | TTFT 5-7x via H03; per turn 1.2-1.3x; batched jobs 1.4-1.8x over P1 [C] | Half of the time is novel text |
| json | 1.59x | About 2.0-2.1x [C] | Batching | Template oracle +5-18% |
| rag | 1.31x | About 1.6x [C] | No shifted repeats | — |
| math | 1.17x | 1.3-1.45x [C] | Eval queues: 4.43x decode, 2.55-4.02x end-to-end [C] | Copy oracle 2.20-2.55 vs 2.96-3.33 needed |
| chat | 1.14x | 1.15-1.22x [C] | Batching of independent jobs only | Copy oracle 1.67-1.81 |

The 1.7-2.8x lead over llama.cpp holds [M]. 7B on 4 GB is not addressed here; the reference remains the old bit-plane self-draft (28.9 vs 10.6 tok/s [M]).

## 7. Next steps, in order, each with its gate

1. **Ship H03**: idle-time re-prefill, `tools/ec1v1_validate.py`, and canonical retokenization. Gate: identical bytes against a cold prefill on the 6 s0c turns and EC1 (1.5B and 3B), and TTFT ≤90 ms.
2. **F1 GPU microbenchmark**: extend PA2 to G=6, R ≤16 and R=1 with a fixed split, and time llama.cpp's flash-attention on the same card. Gate: ≤168 µs (kill above 269); R1 ≤13.5 / 42.4 µs; bitwise equality across R.
3. **F1 as a numerics tier**: pin norm, RoPE and KV. Gate: end-to-end greedy reproduction across R; c(16) at ctx 2048 ≤2.6; perplexity and set D non-inferiority; plain decode no worse than -2%. Then measure code_edit on the GPU, and claim 5x only if it is measured.
4. **F3 batched eval / best-of-n runner**, plus a KV-determinism test. Gate: zero batch-1 vs batched mismatches, and ≥3.5x end-to-end over serial P1. Report it against llama.cpp `-np 16`.
5. **16-row GEMV**, only after step 3. Gate: S5a stop line, ≤0.517 ms per row.
6. **Optional**: finish RU2's 8-row screen (about 85 minutes of CPU), but only if HMMA or FP16 turns out faster on TU117.
7. **Record as closed**: H02, H04-H06, H08-H21, H23-H28, H30-H33, C2, C3, C4 and RU1. State that no path to 5x exists for single-stream chat or math unless the no-training constraint, or the workload shape, changes.

Experiment artifacts are under `/home/anarchy/Dev/nvidia/research/x5/heretic/` (F1, F2, F3, RU1, RU2 subdirectories). Review scripts are in `/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/`.