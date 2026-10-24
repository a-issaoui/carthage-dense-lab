# Phase B stage-by-stage debug audit

Date: 2026-10-19. This audit was added after challenging whether an implementation error could be responsible for
the Phase-B NO-GO. The answer is: **two simulator inconsistencies were real and were fixed, but neither changes the
quality or speed decision.** The NO-GO remains limited to the formats actually tested; full cross-group GPTQ/act-order
and complete-model quality remain unrun.

## Errors found and corrected

1. `phaseb_prepare.py` originally generated ACT fixtures with Torch on the CPU. On five of six shapes this disagreed
   with the production CUDA activation quantizer at 2--3 exact rounding-boundary values per 8,192--16,384 values,
   despite bit-identical scales. ACT fixtures are now produced by the shipped `carthage_qlinear.quantize_per_token`
   extension. CUDA/Python q, scale, and activation-sum artifacts now agree bit for bit on all six shapes.
2. The quality script formerly simulated rotated activation quantization as `act_int8(rotate(X))`. That inserts an
   FP16 rounding *after* the Hadamard. Production instead converts the original input to FP16, performs the butterfly
   in FP32 registers, and quantizes without another FP16 rounding. Quality evaluation now calls the shipped CUDA
   quantizer in its `rotate=True` mode.
3. The covariance comment said FP64 accumulation without specifying that each per-sequence `x.T @ x` product is FP32
   and only the running sum is FP64. The diagnostic records the actual construction. Its diagonal differs from the
   separately accumulated FP64 second moments by at most `1.868e-7` (`1.435e-7` relative), so this is a labeling
   correction rather than an explanation for the W3 result.

The pre-correction result files are retained in `results/phaseB/pre_debug/`.

## Independent checks

`python3 -m pytest -q` executes 11 tests, including:

- every code 0--7 across all W3 word/bit boundaries;
- independent NumPy RTN after the FP16 metadata round-trip;
- dense-dequantized matmul versus the serialized group formula;
- dense Hadamard versus an independently written butterfly and involution;
- exhaustive 49-candidate calibrated range argmin for every toy group;
- NumPy/LAPACK replay of local GPTQ error feedback;
- mixed W3/W4 top-k block selection and exact physical byte accounting.

All 11 tests pass. Raw output: `results/phaseB/debug/pytest.txt`.

`python3 w3c/phaseb_debug.py --rows-per-domain 256 --seed 20261019` executes 14 real-data gates. All pass:

| stage | measured invariant |
|---|---|
| input weight | saved BF16 tensor equals the checkpoint tensor exactly |
| split provenance | zero calibration/evaluation document-ID overlap; zero stable-split rule mismatches |
| covariance | symmetric; diagonal agrees with independent second moments within `1.868e-7` |
| Hadamard | dense transform and CUDA-order butterfly agree within `7.451e-9` over all 3,145,728 real weights |
| rotated activation | production CUDA versus independent FP32 butterfly math: 1 half-way code/sum difference in 786,432 values; scale max delta `1.863e-9` |
| artifacts | all five W3 files rewrite byte-identically; physical sizes equal header declarations |
| RTN | fresh real-weight quantization has zero code/scale/offset mismatch with the artifact |
| packing | independent scalar decoder has zero mismatches on 100,000 sampled real codes |
| calibrated grid | zero code mismatches on reproduction; calibration objective is `0.6723x` RTN |
| local GPTQ | zero mismatches on 576 replayed real codes; local covariance objective is `0.9539x` calibrated |
| mixed format | exactly 1,474,560 bytes / 3.7500 bpw, including mask and header |
| activation files | q, FP32 scale bits, and sums match production CUDA on all six shapes |
| sampled held-out | expected ordering reproduces on 1,280 fresh rows using the production CUDA quantizer |

Raw structured output: `results/phaseB/debug/phaseb_debug.json`.

## CUDA stage trace

The diagnostic kernel intentionally does not reuse the optimized `w3_operand`/`W3Dot` implementation. It scalar
decodes one output column, emitting the integer dot and scaled contribution for every 64-value group before an ordered
sum. For columns `{0, N/2, N-1}` on all six real shapes:

- group integer-dot mismatches: **0**;
- maximum group contribution difference: **0** at printed FP32 precision;
- maximum ordered-sum difference: **0** at printed FP32 precision.

The optimized kernel is additionally checked across every output column and all eight activation rows. W3 CUDA versus
the serialized CPU formula is at most `2.219e-4` relative L2 with minimum cosine `0.999999976`; the remaining error is
dominated by FP16 output storage. Raw trace and paired timings:
`results/phaseB/w3a_real_bench_debugged.txt`.

`compute-sanitizer --tool memcheck --error-exitcode 99` was also run over the six-shape diagnostic benchmark and
reported `ERROR SUMMARY: 0 errors`. Timings produced under instrumentation are intentionally discarded.

## Effect on the quality conclusion

All 40,960 held-out rows were rerun with the production CUDA activation quantizer. The largest absolute change in any
reported aggregate energy was `1.576e-7` (the shipped W4 row). The corrected quality ratios remain:

- calibrated asymmetric W3: **5.31x** shipped-W4 squared output error;
- local group-GPTQ W3: **5.07x**;
- 3.75-bpw mixed W3/W4 blocks: **3.40x**.

The machine-readable before/after metric delta is `results/phaseB/debug/activation_fix_delta.json`.

Therefore an activation simulation or kernel arithmetic bug is not responsible for the measured NO-GO. What remains
uncertain is algorithmic, not a passed correctness claim: the core study still covers one projection for quality and
has no integrated perplexity/task/decode run.

As the final false-negative check, Carthage's existing full-Hessian GPTQ v2 was then run read-only with static-group
act-order, Hadamard, and MSE range search. It improves the ratio from 5.07x to **2.81x** shipped-W4 error, but does not
reach W4-like projection quality; a 3.75-bpw mixed block candidate is **2.98x**. See
`phaseB_full_gptq_L14_down.json`. This materially tightens the result: the local algorithm was conservative, but its
weakness was not enough to reverse the decision.
