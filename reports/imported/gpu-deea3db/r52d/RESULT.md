# Step 5.2d - Qwen3-0.6B Q1 recipe search (running log; pre-registration: ../PREREG_5_2d_q06_q1_recipe.md)

All numbers below are SIMULATOR perplexities (tools/recipe_sim.py) on the **dev** set unless marked; the native
engine on the test set decides. dev fp = 22.7995 (64 x 512 windows from token 32768).

## 0. Simulator validation (test set, before the search) - sim_validation.jsonl
| recipe | sim | native | sim / native |
|---|---|---|---|
| fp (no quantisation) | 19.4508 | ref 19.4499 | +0.005% |
| gptq-had-v8 | 20.184 | 20.219 | -0.17% |
| gptq-had (V + down W8) | 20.123 | 20.176 | -0.26% |
| gptq-mix (no rotation) | 20.556 | 20.576 | -0.10% |
| gptq-w4 | 21.453 | 21.446 | +0.03% |
fp16 storage of the dequantised weights changes nothing (19.45082 both).

## 1. Sensitivity (dev) - sens1_dev.jsonl
- int8 activations alone: +0.00%; + the W8 tied head / embedding: +0.15%. **The loss is the W4 weights.**
- gptq-had-v8: dev +3.11% (test sim +3.77%: dev is the easier set; ratio ~0.83).
- One TYPE back to fp (share of the had-v8 loss recovered): down 28.5%, gate 13.2%, k 12.0%, up 10.7%, o 7.8%,
  q 7.5%, V (W8 -> fp) 2.2%, head (W8 -> fp) 0.9%.
- One LAYER back to fp: no layer > 12.2% (20: 12.2, 2: 10.6, 0: 9.2, 27: 8.6, 23: 8.1, 25: 7.9); eight layers are
  NEGATIVE (-1 to -10%: restoring them to fp makes the model worse - errors cancel; per-layer effects are at the
  noise / interaction level, ~+-0.1 ppl).
- **P1 (loss concentrated in <= 6 layers or 2 types) - by layers: top 6 = 56.6% nominally, but with negatives
  summing to ~-33% the layer view is non-additive; by types: FALSIFIED (down + gate = 41.7%).** Consequence: greedy
  one-layer-at-a-time W8 promotion is unreliable; byte-free GPTQ improvements first (search step 2).

## 2. Byte-free GPTQ improvements (dev) - gptq_dev.jsonl
| GPTQ variant (all hadamard, g64, 128 x 512 calibration) | V W8, rest W4 | all W4 |
|---|---|---|
| baseline (non-sequential, as published) | +3.11% | +3.72% |
| act-order (static groups) + MSE group range | **+2.63%** | +3.65% |
| act-order + MSE + sequential (layers-per-pass 1) | +2.61% | **+3.21%** |
- act-order + MSE removes ~15% of the had-v8 loss at zero bytes. Sequential calibration adds a lot to all-W4
  (+3.65 -> +3.21%: later layers compensate the earlier layers' error) and nothing to the V-W8 recipe (+2.61%: the
  sequential pass calibrated against a W4 V; a final recipe must be calibrated sequentially WITH its own allocation).

## 3. Bit allocation (EC2) - bytes per decode token (weights; tied W8 head 160 MB incl. scales)
W4 0.5625 B / weight (g64 scale + offset), W5 0.6875, W6 0.8125, W8 1.031. had-v8 = 422 MB (matches the 5.8 count),
all-W4 408, V8 + down6 444, V6 + down6 438, V8 + down / gate / up W5 455, all-W5 463, V8 + down8 463, all-W6 518.

### 3a. Allocation results (dev; non-sequential act-order + MSE GPTQ at W4 / W5 / W6, W8 = engine RTN) - alloc_dev.jsonl
| recipe | MB / token | dev |
|---|---|---|
| had-v8 (baseline GPTQ) | 422 | +3.11% |
| had-v8 (act-order + MSE) | 422 | +2.63% |
| V8 + down5 | 433 | +2.10% |
| V6 + down6 | 438 | +1.96% |
| V8 + down6 | 444 | +2.02% |
| V8 + down6 + k6 | 451 | +1.64% |
| V8 + down / gate / up W5 | 455 | +1.69% |
| V6 + down6 + gate / up W5 | 460 | +1.49% |
| V8 + down8 (W4 / W8 only) | 463 | +2.15% |
| **all W5** | 463 | **+1.14%** |
| V6 + rest W5 | 467 | +0.89% |
| **all W6** | 518 | **+0.09%** |
- GPTQ W6 beats engine RTN W8 on down (+2.02 vs +2.15% at fewer bytes). Uniform W5 beats every W4-heavy mix at equal
  bytes: the loss is spread (section 1), so spreading the bits wins.
- **Head / embedding (one tied matrix):** fp-weights + head W8 +0.15%, W6 (RTN asymmetric g64) +0.27%, W5 +0.58%.
  W6 head saves 34 MB (160 -> 126 MB) for ~+0.12%: all5 + head6 = **429 MB +1.26%**, all6 + head6 = **484 MB +0.14%**,
  V6 + down6 + head6 = **404 MB +2.02%** (fewer bytes than today's had-v8).
- **EC2 falsifier (pre-registered): NOT triggered.** The cheapest W4 / W8-only recipe near the Q1 line on dev
  (V8 + down8, 463 MB, +2.15%) needs 6-15% more bytes than W5 / W6 allocations of equal or better dev loss
  (438 MB +1.96%; 404 MB +2.02% with the W6 head). -> W5 / W6 kernels are built in 5.2d.
- Running: sequential GPTQ calibrated WITH each finalist's own allocation (all5, all6, V6 + down6).

## 4. Kernels (EC2) - kernels/carthage_qlinear_hb.cu
- High-bit-plane W5 / W6: q = lo + 16 hi; lo = the W4 qweight, hi in a qhigh plane; DP4A operand = lo | hi << 4.
  Decode GEMV / prefill GEMM / embedding are copies of the certified kernels with only the unpack changed; registers
  equal the W8 instantiations, no spills. build/test_hb_ref: 1352 cases, 0 mismatches vs the certified W8 path on the
  same codes + the defined-order reference; mutation check (shifted hi slot): 132 M mismatches. Codex 1 round: 3 real
  (loader size checks, K % group, converter group) fixed, 1 test widening, 2 rejected (offsets are part of the
  format; host embedding cannot occur for tied heads).
- Native vs simulator (dev): had-v8 +3.23 vs +3.11%, all5 + head6 +1.20 vs +1.26%.
- The engine with W5 / W6 support reproduces gptq-had-v8's published test score to the last digit (20.219017951053306)
  and decodes at 1.0004x the certified pf2g engine on it (diagnostic, same session).

## 5. Finalists (native, TEST set - each scored once, order pre-registered) - native_test_finalists.jsonl
| finalist | MB / token | test ppl | vs ref | prediction | GSM8K B (vs had-v8 34%) |
|---|---|---|---|---|---|
| **F1 v6d6k6h6** (W4 q/o/gate/up, W6 V/down/k, W6 head) | 411 | 19.8808 | **+2.22%** | +1.7..+2.4 INSIDE | **47% (+13, CI [+2, +24])** |
| F2 all5h6 | 429 | 19.6631 | +1.10% | +1.2..+1.8 MISS (better by 0.1) | 43% (+9, CI [+1, +17]) |
| F3 all6h6 | 484 | 19.5344 | +0.43% | 0.0..+0.5 INSIDE | 45% (+11, CI [+1, +21]) |
| (gptq-had-v8, today's speed recipe) | 422 | 20.2190 | +3.95% | | 34% |
| (llama.cpp Q5_K_M) | 438 | | +2.55% | | |
- **Q1 PIN (pre-registered rule: cheapest finalist <= +3.00% and GSM8K-admissible): F1, 411 MB, +2.22%.**
  It reads FEWER bytes than the Q2 speed recipe had-v8 (422 MB) and llama.cpp Q5_K_M (438 MB), at better quality than
  both; GSM8K +13 pts over had-v8 (the old recipe was hurting multi-step reasoning).
- **P2 (a Q1 recipe at <= 470 MB) CONFIRMED** (411 MB). P1 falsified (section 1).
- Speed (diagnostic: the W5 / W6 engine is not yet gated): F1 / had-v8 decode 0.9895x, paired 95% CI [0.9891, 0.9898]
  (prediction 0.92-1.02 INSIDE): 2.6% fewer bytes, the W6 unpack's extra ALU costs ~3.6%. Absolute 251-254 tok/s in
  this session (thermalctl mode=gpu-active cap=3400MHz; the 283 tok/s harness figure was measured in another thermal
  state - same-session ratios only).
- Next: gate run 18 (W5 / W6 engine must leave every existing output byte-identical), then the 5.8 0.6B Q1 cell vs
  llama.cpp Q5_K_M with a pre-registered band.
