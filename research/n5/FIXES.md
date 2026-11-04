# Every open issue, with its planned fix (register, 2026-11-03)
The user (2026-11-03): "don't miss any small issue, plan their fixes all". This file is the one register of what is
known and not yet fixed. It collects:
- the N5.1 audit findings (README.md, F1-F9);
- the issues recorded in the notes of research/n5/dispatch.json entries;
- the N1 / N5-Q gaps (research/n1/PLAN.md, QUALITY.md);
- the harness and process bugs I hit.

An item leaves the register only with its evidence: a test, a measurement, or a stated decision. Every engine change
follows the fundamental rule (CLAUDE.md): predict [calc] first, update dispatch.json and the VRAM model, trace, then
compare.

Columns:
- **tier:** the numerics tier: byte_identical / reassociation / precision / none (no engine numerics).
- **size:** S <= 1 h, M <= 1 day, L > 1 day.
- **gates:** what must pass before the fix ships (default on).

## A. Engine performance (ordered by measured or predicted value)

| # | issue | planned fix | prediction | tier | gates | size |
|---|---|---|---|---|---|---|
| A1 | **F2: fp16 one-row decode cost scales with G** (AS1 / kv1_quant, one block per query head). Measured: KV slope 0.56 G of the single read; decode loses to llama.cpp from 16k (3B) / 32k (1.5B). Step 0 (queue 06): O19, which loads each row once, gives 1.12-1.25x but still 0.41 G, so the cost is per-(row, head) reductions, not mainly DRAM. | Step 1: ncu of AS1 and O19 at 32k (queue 08). Then a tiled one-row reader: K / V tiles in shared memory, QK^T and PV as FMAs per (head, row), one reduction per tile, not per row; wired with the o-proj quantiser. Fallback: O19 as is (beats llama.cpp at 32k on the 1.5B, ties on the 3B). | [calc, after queue 08's ncu: AS1 L2-bound at 81%, O19 issue-bound at 72%] a lane-per-row tiled kernel, ~8.5 vs ~30 warp instructions per (row, head), DRAM-bound at ~190-230 us per layer: 32k decode ~75-85 (1.5B) / ~48-55 (3B) tok/s. One template for 1-16 rows covers A2. | reassociation | long-context decode NLL (long_nll.py, 16k / 32k, upper bound < +0.05); GSM8K A / B admissible; A2 lands with it so speculation stays exact | M |
| A2 | **F3: fp16 verify / multi-row passes read each KV row G·M times.** No DT1R / O18b analogue on the fp16 cache. Verify cost limits lookup speculation. | Grouped verify rows (DT1R's pattern), each row bit-identical to A1's one-row kernel. | [calc] verify attention bytes / G; at 16 rows and 32k, attention ~6x less DRAM. Measure lookup tok/s on the code prompts. | byte_identical to A1 | long_gates.py (spec == plain at 16k / 32k); test_dense_lookup.py | M |
| A3 | **Prefill at 32k is 2.2x its [calc] floor** (1.5B 66 s vs ~30 s; 9.2e13 FLOPs). Unexplained: a model bug by the rule. | ncu on PA2 at 16k / 32k: achieved FLOP/s, occupancy, smem / register limits. Then the explanation, or a tile change. | First a measurement, no prediction of gain. | reassociation if the tile changes | PA2's gates (LM NLL A / B, GSM8K) | S (trace), M (fix) |
| A4 | **F1: 7B prefill attention always PA1** (engine_bpts.cu:1003). PA2's plain variant accepts G = 7 since N1. | Route the 7B prefill through PA2 for M > 16. | [calc] from the 1.5B A/B: 0.45x attention time at 8k; 7B 9,900-token prefill 66 s -> ~40 s if attention is ~60% of it (to verify with nsys first). | reassociation | 7B quality gate; K3 == K0; the 7B suite | M |
| A5 | **F7: host-side embedding off for dense models.** Exact. | Enable it for the dense engine (as the 7B), measure decode cost (one row per token over PCIe). | [calc] frees 233 MB (1.5B) / 311 MB (3B), ~8k more fp16 KV positions on the 3B; decode cost one 4-6 KB copy per token (~10 us). | byte_identical | identity test (logits sha, greedy tokens); VRAM admission measures it | S |
| A6 | **F4: 0.6B LM head idles half of each GEMV block** (W4 g256, K = 1,024: 4 groups for 8 k-slice warps; qlinear.cu:491). The head is ~24% of the bytes per token. | KS = 4 instantiation for K / group = 4. | [estimate] head GEMV 0.6-0.8x its time, 0.6B decode +5-10%. | byte_identical except -0.0 + 0.0 -> +0.0 (argmax-neutral) | logits bit-compare excluding signed zero; greedy tokens identical; A/B paired | S |
| A7 | **F8: narrow multi-row GEMVs under-occupied** (the 2-blocks-per-SM rule only at M <= 2; the 1.5B / 3B v projection at 3-16 rows runs 4 blocks on 14 SMs). | Extend the occupancy rule to M <= 16 for narrow N. | [calc] v / k projection time ~0.3-0.5x at 3-16 rows; verify pass a few %. | byte_identical (launch shape) | logits bit-identical; A/B | S |
| A8 | **F5: dense CUDA graphs stop at 8 rows** (GRAPH_MAX_ROWS): lookup / prediction verify of 9-16 rows, K = 8 drafts and 9-16 slots run eagerly (ROADMAP S5(b)). | Capture 9-16 row classes (lazy, VRAM-bounded like the draft graphs). | [estimate] per-pass launch overhead ~0.3-0.6 ms saved on 9-16 row passes. | byte_identical | graph == eager bit-identity tests; VRAM model entry | M |
| A9 | **F6: 7B O18b verify sharing only up to 4 rows of one slot**; the batched draft uses the old per-head kernel (337 us / layer at 3k); multi-slot rounds copy full logits to the host. | Extend O18b to 8 rows and across slots; argmax on the device for multi-slot rounds. | [calc] per-round copy 2 slots x 152k x 2 B = 0.6 MB -> 8 B; to be traced first. | byte_identical (O18b) | K3 == K0; batched == solo | L |
| A10 | **O19 is not fused with the o-proj quantiser** (oq_done stays false), so opting in costs one launch + quantiser per layer. | Folded into A1 (the fused variant). | - | - | - | - |
| A11 | **A duplicate long-context graph:** with as1_ on, a model AS1 refuses (D != 128, softcap) still captured a second, identical long-rows graph. | **Built:** the graph key counts as1_ only when AS1 can accept the model (head_dim 128, no softcap); per-layer windows keep the key (conservative). AS1 is byte-identical to kv1_quant, so the key affects speed only. dispatch.json updated. **Done:** queue 09 on e37844d, release gate r1 --sanitize rc 0 (outputs byte-identical), suite 1,420 passed (the 4 failures are E7, a test bug). | byte_identical | graph tests; release gate r1 | S |
| A12 | **KV8 one-row decode for G in {3, 5}** has no DT1 instantiation (3.6x slower than DT1 at 4K). No shipped model; Llama-3.2-3B-like shapes. | Instantiate DT1 for G = 3 / 5 when such a family is added (N4). | - | reassociation (DT1) | DT1's tests at that G | S (with N4) |
| A13 | **fp16 DT1 never measured at G = 6 / 8** (only G = 2, where it ties AS1). Found while designing A1: fp16 DT1 (decode_tiled_quant_kernel<G, false, false>) already is the tiled design (K tiles in shared memory scored lane-per-position, one softmax per tile, the o-proj quantiser fused), accuracy-tested against fp64 at {12,2} and {16,2}; DT1R gives its rows bit-identical. So A1 + A2 are mainly wiring, not a new kernel. | **Done (queues 11 / 12, research/n5/results/q11, q12) [measured]:** DT1 accuracy 0 / 2688 outside tolerance, DT1R rows 0 / 216 differ. Per layer at 32k: AS1 609 / 798 us (12/2 / 16/2), DT1 at P 7 227 / 266 (2.7x / 3.0x); 16k AS1 304 / 397, DT1 125 / 146; 8k 148 / 190 vs 74 / 84. The fastest part count is 7 at every context (14 blocks = one per SM; blocks per SM = 1 for fp16, KV8 and KV8V at both shapes), which the engine's rule bps x SMs / KVH already picks; P 8 (a partial second wave) is 1.4-1.6x slower than P 7. | Prediction vs measured: AS1 in band (12/2) / -9% (16/2). DT1 12/2 227 in the 190-230 band; **16/2 266 is +27% vs the 210 midpoint, a model bug**: the DRAM-bound claim fails at G = 8. Explanation, tested in queue 12: the time is set by the SMs in use, not by DRAM (one block per SM cannot hide its latency): queue 11 had only P 6 / 8 for fp16, and P 7 = P 6 x 6/7 was predicted [calc] at 217 / 260 before queue 12 and measured 227 / 266 (+4.8% / +2.2%; KV8 P 7 / P 6 = 0.86 = 6/7 in queue 11 too). Recalibrated: t = 32.8 MB / BW_eff(G) at P 7, BW_eff 144 (G 6) / 123 (G 8) GB/s. DT1 / AS1 = 0.37 / 0.33 (predicted 0.3 / 0.25). | - | the bench only | S |

## B. Correctness guards and silent slow paths

| # | issue | planned fix | tier | gates | size |
|---|---|---|---|---|---|
| B1 | **A linear with N % 4 != 0 (other than W4 / W5 / W6) silently took the ~1.9x slower GEMM.** None shipped. | **Built:** the loader says so once at load (refusing a valid model would be wrong). No artifact can reach it (N changes every size check), so the evidence is the code and its dispatch anchor. | none | dispatch anchor | S |
| B2 | **A configured fusion that never ran:** the 0.6B QUALITY artifact set CARTHAGE_D_RESFUSE, but its W6 down projections refuse it (`!L.down.qh`). | **Fixed:** removed from its configuration. Byte-identical: the refused path is the unfused path, and the allocation keyed on O_RESFUSE is unchanged. tests/test_production_config.py fails without the fix. | none | config test | S |
| B3 | **NQ1 is reachable only with CARTHAGE_NQ_ILV=0** (the same refusal predicate as ILV). | **Decision:** kept, as the ILV=0 path of a registered knob, not dead code; recorded in dispatch.json. | none | - | S |
| B4 | **The library-only dense draft model was refused past its stored rows** (one CARTHAGE_ROPE_TABLE for target and draft, different head dims). | **Built:** CARTHAGE_ROPE_TABLE takes a ":"-separated list and each engine uses the first file that passes every check; one file keeps exactly the single-file refusals. Tests: tests/test_dense_rope_sidecar.py (list, refusals, bit-identity), tests/test_dense_draft.py at 16k. **Done:** both pass in queue 09 (batch and suite). | byte_identical | the two tests | S |
| B5 | **rope.trw1 only for S == 1**: verify / prefill rows on the 0.6B use the separate writer. No fusion cleared the +1% gate on the 1.5B / 3B. | No change. Recorded as measured-negative in dispatch.json; reopen only with a new hypothesis. | - | - | - |

## C. Evidence gaps (claims whose test is missing)

| # | issue | planned fix | size |
|---|---|---|---|
| C1 | native/capi_dense.cpp:210 cited tests/test_dense_draft.py, which did not exist. | **Written:** draft == plain greedy at K = 2 / 4 / 8 on code and WikiText-2 (Qwen2.5-1.5B with the 0.5B draft), and at 16k with the sidecar list. **Done:** 2 / 2 pass in queue 09; rope_extend reproduces the 0.5B's stored rows. | S |
| C2 | kernels/carthage_attention.cu:512 cites tests/test_o18b_ref, which is not in the repo (O18b is default on in the 7B; K3 == K0 covers it end to end). | **Done:** native/test_o18b_ref.cu (make test): O18b rows vs the M-row fallback and vs a one-row decode of each row, byte-identical, at 2 / 3 / 4 rows ending near 1K / 4K / 10K, D 64 / 128, GQA 28/4, 16/8, 12/2, plus the refusals (5 rows, D 96). 0 / 216 cases differ [measured]. The kernel and engine comments and dispatch.json cite it. Codex (research/n5/results/codex_batch2_review.txt) #4 fixed: the refusal probes use buffers sized for 5 rows at D 128, so a regressed refusal fails on its return value instead of reading out of bounds. Queue 10 reruns it. | S |
| C3 | The TRI1 test covered only the 0.6B shape. | **Done:** native/test_gemv_ref.cu runs TRI1 / TRI2 vs separate launches at the 0.6B, 1.5B and 3B q / k / v shapes (the 7B has no TRI). Queue 09: 0 / 6 cases differ. | S |
| C4 | 0.6B beyond its stored rows was tested only to position 16,383, not its native 40,960. fp16 KV is 112 KiB / position (4.4 GiB at 40,960); KV8V (int8 V, fp16 K) is 84 KiB (3.3 GiB), which does not fit under 3,400 MiB with the weights. | N1 item: 0.6B at its largest admitted max_len with KV8V. Fit [calc]: ~32k with KV8V, ~36k with A5's host embedding too (frees 311 MB). 40,960 would need a cheaper K, and full KV8 failed GSM8K: recorded as a limit, not planned. The admission check measures the real fit; then identity, long_gates.py, a speed row. | M |
| C5 | Coverage does not model host CPU time inside the listed stages, clocks or thermals (README coverage note). | N5.2: host-stage spans from the tracer, clocks / temperature in every trace record. | M |

## D. Models (N5) and their open bugs

| # | issue | planned fix | size |
|---|---|---|---|
| D1 | **Quality model over-predicts the r52d (6-bit) family** by 1.4-4.8 mnats (max +24%). | **Diagnosed (queue 09, the per-role restoration budget of r52d-v6d6k6h6, research/n5/results/q09/d1_*.json) [measured]:** the single restorations sum to 20.73 mnats vs a total of 19.59, so roles add within 6%. Per role, measured / predicted is q 0.32, k 5.0, v 0.94, o 0.72, gate 1.00, up 1.06, down 0.86, head 2.5, embed 0.32. Five roles are > 15% off, so the per-role fit is the model bug. The implied s of k is ~210 here and 42 on the fitted artifact: a role's sensitivity per unit E is not a constant, and E (input-side H only) does not carry the error direction. Pooling the two budgets cannot fix that. **Planned fix:** two tests on the two budgets: (a) D2's output-side e' (G-weighted); (b) layer location, k restored in three layer groups on both artifacts (6 cbin_sim runs). It passes if each role costing >= 1 mnat comes within 15% on both budgets and the rotated out-of-sample median does not get worse. | M |
| D2 | **Quality model under-predicts the unrotated gptq-w4 by 46%** (53.5 vs 98.2 mnats). Queue 07 refuted my "wrong reference" explanation: the unrotated reference is within 1 mnat of the rotated one. | Test the output-side hypothesis: G = covariance of the loss gradient at each linear output (backward passes on the calibration text), e' = tr(G dW H dW^T) / tr(G W H W^T); refit on the same artifact. It passes if gptq-w4 comes within 15% and the rotated median does not get worse. Until then the predictor is labelled valid for rotated recipes only. | M |
| D3 | The flip model's spread s is measured, not predicted. | **Fitted (CPU, quality_validate.py spread_law, test in tests/test_quality_model.py):** s = 0.0782 pred^0.569 on the 13 rotated artifacts with pred >= 5 mnats. Leave-one-out median 2.5%, max 15.1%; 17.5% (r52d-all6h6) without the -nonseq twin, so the low end is a model bug. Below 5 mnats (W8) s is under-predicted; a noise floor s0 was refuted (24-38% misses). **Still open:** (a) agreement end to end from E: store the reference's per-token margins (a new option of quality_model.py flips that saves them; one reference pass on the GPU), then predicted vs measured agreement, leave-one-out, target 15% of the flip rate; (b) the low-cost regime, together with D1 (the per-role fit). | S |
| D4 | The quality model covers Qwen3-0.6B only: cbin_sim does not emulate Qwen2.5 (biases, untied head). | Extend cbin_sim to Qwen2.5, validate on the 1.5B's artifacts (m0, m0h8, w4g64-v8). | M |
| D5 | **N5.2 cost model** not built: costs exist only as hand roofline estimates. | Cost annotations (bytes, FLOPs, launches) on every dispatch.json entry, from the tools/ir nodes; calibrated by nsys / ncu; predicted vs measured per kernel. | L |
| D6 | **N5.3:** validation and ranking of the findings by the cost model. | After D5: predict every A item's gain, rank, and compare with each A/B as it lands. | M |
| D7 | Decode 8k runs at ~70% of the bandwidth ceiling (1.5B). Unexplained remainder. | Part of D5: per-kernel bytes vs time at 8k. | - |

## E. Harness, scripts and docs

| # | issue | planned fix | size |
|---|---|---|---|
| E1 | bench/baselines/run.py keys run directories by workload type ("wlong"), not its length: the 16k / 32k rows collided with the 8k tags (refused, never overwritten). | **Done:** the layout stays (tier_claims.py and the gsm8k scoring read it, and history keeps its paths). The refusal now names the collision ("it holds wlong:8192, not wlong:16384: put the length in the tag"). Test tests/test_baselines_harness.py (GPU suite: run.py imports cudaprops), run in the batch queue. | S |
| E2 | A chained queue's output redirect pointed into a directory the queue itself creates, so queue 03 did not start. | **Done, as a rule (CLAUDE.md):** a queue script creates its results directory and writes its own logs; a chain never redirects into a directory the queue creates. A lint cannot see ad hoc chain commands. | S |
| E3 | research/n5/README.md says tests/test_dispatch_table.py has 139 cases; it has 181. | **Done:** the README says "one case per entry plus the schema and coverage checks". | S |
| E4 | hwtune prints "no tuning entry for carthage (model qwen2.5-1.5b-m0)" in the long runs: the dense Qwen2.5 artifacts run on L0 OpenMP defaults. | **Decided (code read):** the dense engine runs OpenMP only in host sampling (native/sampling.h, `parallel for ... if (V >= 32768)`); greedy decoding takes the device argmax, so no parallel region runs and every greedy measurement and gate is unaffected. The note is accurate and stays. **Still open:** sampled decoding at V 151,936 runs on L0 (10 of 12 threads, ACTIVE) untuned. Planned: one paired A/B of sampled decode tok/s, L0 vs 4 threads, on the 1.5B, in a later queue; add a tuning entry if they differ by > 2%. | S |
| E5 | The N5 code (quality_model.py, quality_validate.py, the dispatch tests) merged without its Codex review. | **Done (round 1, research/n5/results/codex_n5_review.txt), 9 findings:** P0 (rotated head) refuted: cbin_sim.py:124-127 keeps the head unrotated, and its e is 4.5e-5 in both a rotated and the unrotated artifact. Fixed: the transfer kinds are checked against the table (it lacked D2D: the MLA latent copy, now named); an empty nsys report fails; transfers are scanned in every source file; an unparsed `__global__` fails; findings must reference real entries; validator: no division by a zero cost, no crash with no cost >= 5 mnats, Spearman with tied ranks. The validator tests fail without the fix (2 / 2). The GPU test changes run in the batch queue. | S |
| E6 | release gate "check" rows were recorded "+dirty" when a queue log was modified during the run (gated.json, cdc8885+dirty). | **Done:** tools/release_gate.py dirty_files() ignores research/*/results/ and reports/, and the report lists the dirty files. It also parses porcelain by field: git() strips the first line's leading space. Test in tests/test_release_gate.py. | S |
| E7 | The transfer-coverage check I added for E5 required the word "memset"; the entries say "memsets", so test_dispatch_kernels failed 4 / 4 in queue 09 (a test bug: every engine memset is at load, which xfer.dense.load / xfer.bpts.load name). | **Fixed:** the check accepts the plural. Queue 10: 4 / 4 passed (research/n5/results/q10/dispatch_kernels.log). | S |
| E8 | build/carthage-server had no source stamp, and the release freeze (BINS) covers only carthage-native and the dense library: nothing refused a stale server, and EC1 recorded its sha256 as validated whatever source it came from. | **Fixed:** the Makefile rule stamps it (tools/src_stamp.py begin / commit), and tools/ec1v1_validate.py refuses an unstamped or stale server before running the suites. Test tests/test_ec1v1_validate.py (fails without the fix). Codex batch 2: #1 refuted (src_stamp's OBJ_SRC maps build/cpu_*_pic.o to their sources; the server's stamp lists kernels/cpu_moe.cpp and native/cpu_residual.cpp), #2 refuted (the fixture names the server "server"; the test passes), #3 fixed (queue 10 exits nonzero if any step fails). Queue 10: EC1 VALIDATED through the check (server 472feb707a9c, research/n5/results/q10/ec1v1.log). Still open: adding the server to the release BINS changes the frozen release layout, so it waits for the next release tag (r2). | S |

## F. Awaiting the user
- **F1. GSM8K gate design** (QUALITY.md level 3): the -3-point rule on 100 items gives ~26% false fails and ~67% false
  passes for recipe changes. The proposal is to judge recipe changes on A + B + C with a CI. The declared gates are
  unchanged until the user decides.

## Order
1. **Done:** N1 queue 06 (A1 step 0), N5 queue 07 (D2), Codex N5 (E5), queue 09 (the batch's GPU tests, D1's budget).
2. **Small items, one batch, one branch** (research/n6-fixes):
   - E1-E4, E6;
   - B1-B4;
   - C1-C3;
   - A11;
   - D1 / D3 (CPU only).
   Each one is tested; the GPU runs go through one queue.
3. **Then by value:**
   - A1 + A2 together, so speculation stays exact;
   - A5 (frees VRAM for N1 contexts);
   - A6, A7;
   - A3 (trace first);
   - A4 (7B);
   - C4 (0.6B at 40k);
   - A8, A9.
4. **N5.2 / N5.3** (D5, D6, D7, C5) are built alongside, per the fundamental rule: each A item adds its cost entries.
