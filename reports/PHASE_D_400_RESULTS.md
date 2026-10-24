# Carthage Dense Lab — Phase D 400 tok/s screen

Date: 2026-10-22 (Africa/Tunis)  
Repository: `/home/anarchy/Dev/nvidia`  
Production checkout `/home/anarchy/Dev/gpu`: read-only and unchanged

## Decision

**NO-GO on promoting a new Phase D model or default kernel.** The current
quality-gated Qwen3-0.6B artifact remains:

`models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

Phase D found two small measured speed wins, but neither satisfies all gates:

- forcing the fused gate/up kernel from NC=2 to NC=1 improves paired full-model
  throughput by only **0.513%**, below the predeclared 1% integration gate;
- W4 group-128 head plus all W4 value projections improves paired throughput by
  **1.156%**, but fails the full quality gates at **+2.338% WikiText-2** and
  **+3.199% on the extended source/code set**.

The fixed-budget speculative-tree screen is also negative. Its best impossible
zero-draft-cost result is 354.9 tok/s, below the current R=1 engine. No tree CUDA
runtime was built for a failed offline hypothesis.

The final rebuilt executable SHA-256 is
`cd8e928943b31fd29e5012fd284842b2891ed584443b83af84c183cd19341e01`.
The default execution path is unchanged; the only CUDA-source addition is an
opt-in research override, `CARTHAGE_PAIR_NC=1|2`.

## D1 — exact whole-token gap accounting

`tools/analyze_nsys_gaps.py` parses CUPTI kernel intervals from an Nsys SQLite
export, rejects multi-stream/overlapping traces by default, divides iterations
at `argmax_final_kernel`, and accounts separately for kernel duration,
within-token gaps, and inter-token gaps. Three synthetic SQLite tests validate
the accounting and rejection paths.

Fresh final-binary context-128 profile (20 complete tokens):

| Component | Mean per token/pass | Covered-timeline share | Classification |
| --- | ---: | ---: | --- |
| CUDA kernels | 2,938.641 us | 95.514% | measured by Nsys |
| Within-token gaps | 94.090 us | 3.058% | measured by Nsys |
| Inter-token gap | 46.227 us | 1.427% | measured by Nsys |
| Start-to-start cycle | 3,078.793 us | — | measured by Nsys |

There are exactly 257 kernels/token on one CUDA stream. The largest individual
gap is 1.152 us and the median is 0.416 us. Thus the earlier 0.85–1.05 ms
“recoverable non-byte time” premise is false: it was a residual against an
impossible nominal-bandwidth floor, not measured GPU idle time. Eliminating
every measured timeline gap would be an impossible upper bound of about 4.5%
in this profiler run, not 30%.

Raw evidence:

- `profiles/phase_d/final_current_decode.nsys-rep`
- `profiles/phase_d/final_current_decode.sqlite`
- `profiles/phase_d/final_current_decode.metadata.json`
- `reports/performance/phase_d_final_gap_analysis.json`

## D2 — fused gate/up geometry

Both forced layouts replay the exact existing arithmetic. The fused
pair+SiLU+quant reference measured **0/360 differing cases** for NC=1 and NC=2.

| Metric | NC=2 current | NC=1 candidate | Result |
| --- | ---: | ---: | ---: |
| Grid | 96 CTAs | 192 CTAs | measured by NCU |
| Registers/thread | 64 | 64 | measured by NCU |
| Detailed duration | 24.99 us | **24.51 us** | -1.92% kernel |
| DRAM throughput | 84.42% | **87.79%** | +3.37 points |
| Achieved occupancy | 93.84% | 99.69% | +5.85 points |
| Paired decode | 349.274 tok/s | **351.065 tok/s** | **+0.513%** |

The extra blocks reduce the partial-wave effect, but the target kernel is only a
fraction of token time. The full-model result does not clear the locked 1% gate,
so NC=2 remains the default.

Raw evidence:

- `reports/performance/phase_d_pair_nc_ab.json`
- `profiles/phase_d/06b_pair_nc{1,2}.ncu-rep`
- `profiles/phase_d/06b_pair_nc{1,2}.details.csv`

## D3 — quality-aware W4 compositions

All candidates were deterministic `.cbin` artifacts built from already
calibrated real-weight W4 tensors. `inspect_cbin.py` reported zero structural
errors. The current executed-linear byte count is 329,817,120 bytes/token.

The only composition worth a paired performance test used the calibrated
group-128 head and converted every remaining `v_proj` to W4. It reduced exact
linear storage by 4,941,824 bytes, so its calculated executed traffic is
324,875,296 bytes/token.

| Artifact | Paired tok/s | Speed vs current | WT2 16K vs shipped | Source 4K vs shipped | Extended source 16K vs shipped | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Current `wide13`/head-g256 | 338.677 | baseline in paired run | +1.544% | +2.238% | +1.915% | retained |
| All V W4/head-g128 | **342.592** | **+1.156%** | **+2.338%** | +2.848% | **+3.199%** | quality fail |

The 4K screen alone would have accepted the candidate; the full held-out run
caught the failure. A bounded rescue retained W8 at layers 0 and 27, the two
clear reconstruction-error outliers. It still measured **+2.059% WikiText-2**,
above the +2% gate, so selection stopped rather than tuning on held-out data.
Its source/code 4K result was +2.416%.

The task-suite gate remains unrun because fixed task data is unavailable. No
candidate is described as quality-equivalent or promoted.

Raw evidence:

- `reports/performance/phase_d_v4all_head128_vs_current_paired.json`
- `reports/quality/phase_d_v4all_head128_wt2_16k.json`
- `reports/quality/phase_d_v4all_head128_source_16k.json`
- `reports/quality/phase_d_composition_{source4k,wt2_4k}.json`
- `reports/artifacts/phase_d_v4all_head128_inspect.json`
- `reports/artifacts/phase_d_v4wide26_head128_inspect.json`

## D4 — fixed-budget speculative trees

`research/mtp/eagle3_tree3_screen.py` reloads the exact saved proposer
checkpoint, replays the saved chain histogram as a hard correctness check, and
evaluates explicit one-, three-, and seven-draft-node trees. Every topology is
charged the measured R=2/R=4/R=8 verifier time. The reported ceiling assumes
an impossible zero-cost proposer and zero tree-runtime overhead.

| Domain | Best R=2 emitted / ceiling | Best R=4 emitted / ceiling | Best R=8 emitted / ceiling |
| --- | ---: | ---: | ---: |
| Source/code | 1.164 / 336.9 tok/s | 1.308 / 318.1 tok/s | 1.424 / 262.7 tok/s |
| WikiText-2 | 1.226 / **354.9 tok/s** | 1.353 / 329.2 tok/s | 1.435 / 264.8 tok/s |

Branching reallocates misses and modestly improves some fixed-budget acceptance
curves. It does not manufacture better conditional predictions. All optimistic
ceilings remain below the validated 359.6 tok/s engine, before paying any draft
or tree-attention cost. This proposer is closed.

Raw evidence:

- `research/mtp/eagle3/results/tree_fixed_docs80_v32k_w512_e5.json`
- `research/mtp/eagle3/results/chain_docs80_v32k_w512_e5.{json,pt}`
- `reports/performance/speculation/final_gu128all_rowcost_ctx128_20261021.txt`

## Final correctness and safety audit

- Full Python suite: **217 passed, 23 skipped**;
- fixed-tree unit/replay suite: **7 passed**;
- W4/W8 defined-order GEMV: **0/608 mismatches**;
- fused pair/SiLU/quant: **0/360 differences** under each forced NC layout;
- head/QKV/fusion reference suites: zero mismatches in the exercised cases;
- Compute Sanitizer low-level GEMV memcheck: **0 errors**;
- Compute Sanitizer end-to-end current model memcheck: **0 errors**.

Raw evidence:

- `reports/tests/phase_d_pytest.xml`
- `reports/debug/phase_d_test_gemv_memcheck.txt`
- `reports/debug/phase_d_final_model_memcheck.txt`

## Final bottleneck and next directions

> Scope update (2026-10-23): training, fine-tuning, recovery, distillation, and
> learned auxiliary models are no longer project candidates. The historical
> ranked list below is superseded by `docs/INFERENCE_ONLY_SCOPE.md`; it is kept
> only to preserve the decision record at the time Phase D closed.

NCU and Nsys agree: transformer-body dense qGEMVs are the bottleneck, and their
large launches are predominantly DRAM-bound. Whole-token graph gaps are only
4.5% of the profiled timeline, while the head is already near the memory bus.
Phase D therefore does not support a 400 tok/s claim, and 500 tok/s remains
unachieved.

Ranked next directions:

1. **Recovery-trained regular model reduction** (MLP width and/or depth), with
   shapes constrained to efficient DP4A tiles and full perplexity/task gates.
   This is the most direct way to remove body bytes every token.
2. **A materially stronger distilled target-conditioned proposer**, screened
   offline against the measured verifier break-even before any tree runtime.
   Reallocating the current proposer’s candidates is closed.
3. **Training-aware fixed-rate vector/block quantization**, only after an
   offline rate-distortion result reaches shipped-W4 quality on multiple
   projections. Scalar W3, W3-LUT, and post-training QTIP remain closed.

Incremental kernel work is still possible, but the measured NC experiment and
timeline accounting bound its likely effect to a few percent rather than a path
from 360 to 500 tok/s.
