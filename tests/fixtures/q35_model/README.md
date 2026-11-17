# qwen3_5_moe tiny-model fixtures (stage 4, package P2)

Plan: `research/n5/plans/2026-11-17_kat_stage4_native_decode.md`. Generator: `tools/make_q35_fixtures.py`.
Tests: `tests/test_q35_fixtures.py`.

The set is 12.2 MiB [measured] (the `.cbin` is 9.0 MiB), over the 2 MiB target, so it is **not committed**. Committed
here: `manifest.json` (sizes, hashes, array shapes) and `tolerance.json` (the measured study below). A test
regenerates the set in about a second on the CPU:

    python3 tools/make_q35_fixtures.py OUT_DIR            # tiny.cbin, p0.npz .. p3.npz, manifest.json
    python3 tools/make_q35_fixtures.py OUT_DIR --study    # also tolerance.json (16 weight seeds, about 30 s)

In a test: `mf.generate(tmp_path)` (`import make_q35_fixtures as mf`); `mf.Fixtures(dir).oracle(dtype)` gives the
oracle itself.

## The model

8 layers, attention at layers 3 and 7, Gated DeltaNet elsewhere. Hidden 256 (two groups of 128 per row), 4 heads over
2 KV heads, head dim 256 with 64 rotated (KAT's values), `q_proj` split into query and gate rows, 16 experts top 4,
intermediate 128, a sigmoid-gated shared expert, DeltaNet 2 key heads serving 4 value heads, key dim 32, value dim 64,
conv kernel 4, vocabulary 128, 64 positions. Widths are the converter's defaults (G516): embedding and attention v W8,
everything else W4 group 128 with offsets; routers, shared gates, norms, DeltaNet scalars and RoPE rows fp32.
Weights are seeded Gaussians (seed 3504); the four prompts are seeded ids of 4, 7, 12 and 40 tokens (the last crosses
the 16-row prefill cap twice: 16 + 16 + 8).

## The dumps (`p0.npz` .. `p3.npz`)

Rows = the prompt in one pass, then 7 single-token passes, each fed the argmax of the logits before it. No EOS stop.
`R` = prompt length + 7.

| array | shape | content |
|---|---|---|
| `ids` | [n] i32 | the prompt |
| `fed` | [R] i32 | every row fed: the prompt, then the first 7 greedy ids |
| `mix` | [8, R, 256] f32 | the residual stream after each layer's mixer |
| `moe` | [8, R, 256] f32 | the residual stream after each layer's MoE block (the layer's output) |
| `route_ids` | [8, R, 4] i32 | routed expert ids, descending weight |
| `route_w` | [8, R, 4] f32 | their weights, renormalised over the four |
| `route_margin` | [8, R] f32 | probability of the last routed expert minus the first unrouted one |
| `dn_S`, `dn_conv` | [6, 4, 32, 64], [6, 384, 3] f32 | DeltaNet state and conv window (oldest first) after the last row; layers 0, 1, 2, 4, 5, 6 |
| `dn_S_prompt`, `dn_conv_prompt` | as above | the same after the prompt's last row |
| `logits` | [8, 128] f32 | the logits that gave each greedy id |
| `greedy` | [8] i32 | the greedy ids |

## Tier of each dump

The oracle is `FloatOracle` (`runtime/engine.py`): torch fp32 arithmetic on the **dequantised** weights of the file
(BLAS dot products, glibc exp / softplus / sigmoid, torch's attention).

- `tiny.cbin`: byte_identical. Its sha256 is in `manifest.json` and is host-independent (elementwise quantisation).
- `ids`, `fed`: inputs, exact.
- Every float dump (`mix`, `moe`, `route_w`, `route_margin`, `dn_S`, `dn_conv`, `dn_S_prompt`, `dn_conv_prompt`,
  `logits`): **precision tier**. Never byte_identical against a CUDA kernel, and not against this generator on another
  torch build or CPU either (the manifest's dump hashes hold only for the `environment` it records).
- `route_ids`, `greedy`: equal to the fp64 oracle in all 64 study runs [measured], but they are the argmax / top-k of
  precision-tier values: require equality only where the margin exceeds the comparison's tolerance (`route_margin`
  goes down to 8e-7 [measured]; the smallest top-1 minus top-2 logit gap is 9.7e-4 [measured]).

The byte_identical gate of stage 4 (level A in the plan's section 0) is native against the kernel-backed Python
reference, which does not exist yet. These dumps are level B only.

## Tolerances [measured], `tolerance.json`

fp32 oracle against fp64 oracle over the same file and the same rows; 16 weight seeds x 4 prompts = 64 runs; one
torch thread, torch 2.11.0, AVX2. "rel" = largest |fp32 - fp64| divided by the largest |element| of the fp64 dump (of
that layer). Proposed tolerance = 2 x the largest value over the 64 runs. The factor 2 is an [estimate]: the largest
run is 1.9 to 5.3 times the median run, so one more draw can exceed the observed maximum, and two fp32 results each
within the maximum of fp64 differ by at most twice it.

| layer | `mix` rel max | tolerance | `moe` rel max | tolerance | `route_w` abs max | tolerance |
|---|---|---|---|---|---|---|
| 0 | 1.57e-06 | 3.14e-06 | 3.20e-06 | 6.41e-06 | 1.69e-06 | 3.37e-06 |
| 1 | 3.32e-06 | 6.64e-06 | 4.72e-06 | 9.43e-06 | 3.00e-06 | 5.99e-06 |
| 2 | 4.65e-06 | 9.31e-06 | 5.63e-06 | 1.13e-05 | 5.20e-06 | 1.04e-05 |
| 3 | 7.73e-06 | 1.55e-05 | 8.31e-06 | 1.66e-05 | 6.19e-06 | 1.24e-05 |
| 4 | 8.27e-06 | 1.65e-05 | 9.34e-06 | 1.87e-05 | 8.53e-06 | 1.71e-05 |
| 5 | 9.49e-06 | 1.90e-05 | 1.35e-05 | 2.71e-05 | 9.43e-06 | 1.89e-05 |
| 6 | 1.38e-05 | 2.77e-05 | 1.79e-05 | 3.58e-05 | 1.18e-05 | 2.37e-05 |
| 7 | 1.53e-05 | 3.05e-05 | 1.58e-05 | 3.17e-05 | 1.66e-05 | 3.31e-05 |

| dump | rel max | rel median | tolerance |
|---|---|---|---|
| `dn_S` | 1.23e-05 | 2.32e-06 | 2.45e-05 |
| `dn_conv` | 5.84e-06 | 2.30e-06 | 1.17e-05 |
| `dn_S_prompt` | 8.27e-06 | 4.41e-06 | 1.65e-05 |
| `dn_conv_prompt` | 1.58e-05 | 3.86e-06 | 3.16e-05 |
| `logits` | 1.38e-05 | 4.93e-06 | 2.76e-05 |

What these tolerances are, and are not:

- They are the reference's own arithmetic floor: the bound for an fp32 or fp64 re-expression of the same math (the
  CPU tests of P5 to P9, the split-independence tests here), and a lower limit for any other comparison.
- They are **not** the native kernels' bound. The engine's convention (fp16 residual stream, INT8 activations into
  the GEMVs) adds an error these numbers do not contain; P3 measures it and fixes those thresholds (Q1, Q2).
- The existing fp32 rule (`tests/q35_blocks_ref.py`, G488: layers x C x 2^-24 x S, C = 15.9 here) does **not** bound
  this model: the stream differences are 1.98 to 3.39 times it [measured, `over_g488_rule`]. The rule was fitted on
  single layers of the real model; here the stream grows about tenfold through layer 0's MoE block, so an error made
  at the small scale is amplified by the next norm. It is not used above.
- The differences grow with depth (about 2e-6 per layer, relative); a 40-layer model needs its own study.
