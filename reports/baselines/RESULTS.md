# Carthage vs llama.cpp vs vLLM: Qwen3-0.6B on a GTX 1650

Measured 2026-10-25/26 with `bench/baselines` (the Phase 3 harness from the historical repository, copied and
hardened here). Everything below comes from the run directories under `reports/baselines/runs`, the perplexity files
under `reports/baselines/ppl`, `gsm8k/results*.json` and `tier_claims.json`; `python3 bench/baselines/analyze.py`
reprints the speed and perplexity rows. Hardware: GTX 1650 (sm_75, 4 GB), VRAM cap 3,400 MiB (rows above it are
rejected), measuring lock held, cool-down between runs.

## Engines and artifacts

| Row | Engine | Weights | File MB | KV cache |
| --- | --- | --- | --- | --- |
| `carthage` | Carthage (recommended `gu128safe13`) | mixed W4/W8, INT8 activations | 498 | fp16; `kv8v` = INT8 V (the `CARTHAGE_KV8V=auto` choice at ≥ 2,048) |
| `carthage-down6` | Carthage quality option | W6 down projections | 520 | fp16 |
| `carthage-all5h6` | r52d recipe | W5 everywhere, W6 head | 434 | fp16 |
| `carthage-v6d6k6h6` | r52d recipe | W6 v/down/k, W6 head | 415 | fp16 |
| `carthage-all6h6` | r52d recipe | W6 everywhere, W6 head | 489 | fp16 |
| `llamacpp-q4km` / `q5km` / `q8_0` | llama.cpp (pinned build) | GGUF K-quants | 397 / 444 / — | fp16 |
| `vllm` | vLLM 0.32 (0.30 for W1 cross-check) | fp16 | — | fp16 |

The fp32 reference (`reference/qwen3-0.6b`) runs the HF checkpoint in fp32: perplexity 19.4499 on the 40 × 512
WikiText-2 chunks (second half of each chunk scored, 10,200 tokens).

## Speed (decode tok/s, 128 generated tokens; ranges are min-max over runs)

Greedy unless marked; "sampled" = temperature 0.7, top-p 0.9 at 512 tokens (`w1s`; Carthage through its C library,
the only sampled path, with the faster sampler of 2026-10-28). Prompt lengths 128 (`w128`: the first 128 tokens of
each W1 passage), 512 (W1), 2,048 and 4,096 (fp16 KV cache unless marked).

| Row | 128 prompt | 512 | 2,048 | 4,096 | sampled 512 | 4 users | 8 users | Peak MiB (W1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| carthage | **369.4** | **333.1** | 246.1 (kv8v **259.6**) | 178.4 (kv8v **202.6**) | **250.6** | **742** | **1,000** | 695 |
| carthage-down6 | 346.1 | 313.5 | 234.4 | 172.0 | — | 725 | 979 | 715 |
| carthage-c4a5 | 295.3 | 271.6 | 213.0 | 161.2 | 214.7 | 658 | 923 | 747 |
| carthage-all5h6 | 274.1 | 252.6 | 202.3 | 154.8 | — | 630 | 915 | 637 |
| carthage-v6d6k6h6 | 295.2 | 271.6 | 212.5 | 160.5 | — | 668 | 940 | 615 |
| carthage-all6h6 | 253.9 | 236.1 | 190.7 | 148.0 | 192.1 | 606 | 886 | 689 |
| llamacpp-q4km | 166.5 | 152.1 | 109.8 | 80.1 | 112.8 | 248 | 292 | 595 |
| llamacpp-q5km | 160.9 | 148.0 | 107.8 | 79.3 | 110.8 | 220 | 253 | 641 |
| llamacpp-q8_0 | 129.0 | 120.0 | 92.9 | 70.7 | 94.8 | 223 | 257 | 827 |
| vllm | — | 84.1 | 46.3 | 28.9 | — | 15.7 | 29.3 | 2,671 |

### TTFT (ms, median, host arrival of the first token after submit)

| Row | 128 | 512 | 2,048 | 4,096 | sampled 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| carthage | **31.5** | **111** | **654** | **1,833** | 112 |
| carthage-c4a5 | 32.3 | 114 | 657 | 1,832 | 114 |
| carthage-all6h6 | 33.1 | 117 | 663 | 1,848 | 116 |
| llamacpp-q4km | 402.7 | 526 | 2,527 | 6,714 | 871 |
| llamacpp-q5km | 405.9 | 527 | 2,533 | 6,726 | 869 |
| llamacpp-q8_0 | 412.2 | 532 | 2,548 | 6,755 | 880 |

**Speed matrix against the matched tier (ROADMAP section 0, Phase 3 classes: WIN = outside ±3% with
non-overlapping ranges).** Every measured single-user and closed-batch cell is a WIN for each claimed tier:
`c4a5` vs Q4_K_M 1.77x / 1.79x / 1.94x / 2.01x decode at 128 / 512 / 2,048 / 4,096, 1.90x sampled, 2.7x / 3.2x at
4 / 8 users, TTFT 12.5x / 4.6x / 3.8x / 3.7x lower; `all6h6` vs Q5_K_M 1.58x / 1.60x / 1.77x / 1.87x, 1.73x sampled,
2.8x / 3.5x batched, TTFT 12.3x / 4.5x / 3.8x / 3.6x lower. The under-load cells (P8) need the server and are open,
so "faster" is not yet claimed for any tier.

- The 128-token TTFT of llama.cpp (~400 ms for 128 tokens against ~526 ms for 512) is mostly fixed per-request cost
  through llama-server's HTTP stream; it is what a client of that server sees, measured the same way as every row.
- Sampled decode: the CPU sampler cost ~1.9 ms / token (exp over 151,936 logits and a partial sort). The 2026-10-28
  sampler (exp terms in parallel, z summed in order; only the >= 1e-3 head sorted when it holds the nucleus) is
  draw-identical (the 27 fixed-seed runs give the same tokens before and after) and took sampled decode from 199.5 /
  175.4 / 160.2 to 250.6 / 214.7 / 192.1 tok/s (x1.20-1.26). Greedy through the library matches the session
  (c4a5 271.3 vs 271.6).
- Three w128 r1 cells ran beside CPU microbenchmarks; the rerun (r2, decided as the record before reading r1) is
  within 0.2% of r1 (`bench/baselines/speed_matrix.sh.note`).
- Every Carthage row is faster than every llama.cpp row at 512 tokens: 2.2x Q4_K_M for the default, 1.7x Q5_K_M for
  `all5h6`, 2.0x Q8_0 for `all6h6`. TTFT is 4.7x lower than llama.cpp.
- The 333 tok/s here against Phase 3's 192 is the artifact, not the harness: Phase 3 measured the older
  `gptq-had-v8` artifact; the historical tree had already reached 313 on this one.
- vLLM batching on sm_75: one sequence runs at 9.7 ms/step, two or more at about 240 ms/step, which is why its
  4/8-user aggregate is below its single-user rate. That is a vLLM slow path on this GPU, not a harness fault; an
  `enforce_eager` probe is still to be run, so the vLLM batch rows are reported but not used for any claim.
- The r52d tiers' long-context and batch cells (`bench/baselines/tiers_cells.sh`, 2026-10-27, gated binary, fp16 KV
  cache, same workloads and repeats as the default row) keep every tier ahead of every llama.cpp cell: `all6h6` at
  4,096 tokens decodes at 148.0 tok/s vs Q8_0's 70.7 (2.1x), `all5h6` at 154.8 vs Q5_K_M's 79.3 (2.0x); with 8 users
  `all5h6` aggregates 915 tok/s vs Q4_K_M's 292.

## Bits per weight (ISO1)

`python3 tools/bpw.py FILE...` (`reports/baselines/bpw.jsonl`), one definition for every engine's file. **matmul**:
8 x the bytes of every matrix a decode step multiplies (each layer's seven linears and the LM head, with their scales,
offsets or K-quant super-block metadata) / their 596.0M weights; this is what the decode step streams. **stored**:
8 x every tensor's bytes in the file / the model's 596.0M parameters (tied embedding counted once).

| Row | matmul bpw | stored bpw | note |
| --- | ---: | ---: | --- |
| carthage | **4.467** | 6.678 | stores a W4 head and a separate W8 embedding table (lookup only) |
| carthage-down6 | 4.762 | 6.973 | same, W6 down |
| carthage-v6d6k6h6 | 5.515 | 5.572 | tied: the W6 head is also the lookup table |
| carthage-all5h6 | 5.761 | 5.818 | tied |
| carthage-all6h6 | 6.500 | 6.557 | tied |
| carthage-c4a5 | 5.141 | 7.352 | all W5; the default's W4 head and separate W8 embedding table |
| llamacpp-q4km | 5.242 | 5.245 | Qwen's file: Q6_K for the tied head and 14 of 28 `attn_v` / `ffn_down`, Q4_K elsewhere |
| llamacpp-q5km | 5.882 | 5.885 | |
| llamacpp-q8_0 | 8.500 | 10.721 | stores `output.weight` beside `token_embd` |

- The default row streams **15% fewer bytes per decode step than Q4_K_M** (4.47 vs 5.24 bpw) at +3.90% vs +4.30%
  perplexity: it is ahead on both axes, so its speed lead is not bought with extra bytes.
- `all5h6` (5.76) streams 2% fewer bytes than Q5_K_M (5.88) and is at or below it on perplexity; `all6h6` (6.50)
  streams 24% fewer than Q8_0 (8.50) and is +0.40% where Q8_0 is -0.22%.
- The nominal "~4.85" for Q4_K_M quoted earlier was the format's nominal rate; Qwen's file measures 5.24.

## Quality

### Perplexity (harness tokens; llama.cpp rows use llama-perplexity's own figure on the same chunks)

| Row | ppl | vs fp32 |
| --- | --- | --- |
| vllm (fp16) | 19.4500 | +0.00% |
| llamacpp-q8_0 | 19.4075 | −0.22% |
| carthage-all6h6 | 19.5286 | **+0.40%** |
| carthage-all5h6 | 19.6687 | **+1.13%** |
| carthage-c4a5 | 19.7486 | **+1.54%** (5.14 bpw) |
| carthage-v6d6k6h6 | 19.8670 | +2.14% |
| llamacpp-q5km | 19.9381 | +2.51% |
| carthage-down6 | 20.0643 | +3.16% |
| carthage | 20.2075 | +3.90% (kv8v +3.97%) |
| llamacpp-q4km | 20.2872 | +4.30% |

fp16 vs bf16: the checkpoint is bf16, sm_75 has no bf16 arithmetic, and the fp16 vLLM row lands on the fp32
reference to four digits, so fp16 compute is the right base on this GPU and costs nothing measurable.

### GSM8K (set C, 500 items, 4-shot, greedy, 256 tokens; Δ and 95% paired bootstrap CI)

| Row | Accuracy | vs vLLM fp16 | vs Carthage default |
| --- | --- | --- | --- |
| vllm r2 (in cap, 2,317 MiB) | 41.4% | — | |
| llamacpp-q8_0 | 41.0% | −0.4 [−2.8, +1.8] | +6.6 [+2.4, +10.8] |
| llamacpp-q5km | 41.0% | −0.4 [−4.0, +3.2] | +6.6 [+2.6, +10.6] |
| carthage-all5h6 | 39.6% | −1.8 [−5.6, +2.0] | **+5.2 [+1.2, +9.4]** |
| carthage-all6h6 | 39.0% | −2.4 [−5.4, +0.6] | **+4.6 [+0.6, +8.6]** |
| carthage-v6d6k6h6 | 38.4% | −3.0 [−7.0, +1.0] | +4.0 [−0.2, +8.2] |
| carthage-down6 | 35.0% | −6.4 [−10.2, −2.4] | +0.6 [−3.0, +4.2] |
| llamacpp-q4km | 35.0% | −6.4 [−10.8, −2.4] | +0.6 [−3.6, +5.0] |
| carthage (default) | 34.4% | −7.0 [−10.8, −3.2] | |
| carthage fp16 activations | 33.4% | −8.0 [−12.0, −4.0] | |

vLLM r1 (41.4%) went over the cap (3,709 MiB at gpu util 0.75) and is rejected; r2 at util 0.65 stayed at 2,317 MiB
and produced the same 207 / 500 answers.

### GSM8K set D (619 items, the confirmatory set; same protocol; Δ = Carthage − llama.cpp)

Set D is every GSM8K test item not in A, B or C, preregistered before any run on it (docs/GATES.md amendment
2026-10-27). Runs tagged `d1`; `bench/baselines/gsm8k_d.sh` is the exact sequence.

| Row | Accuracy (D) |
| --- | --- |
| llamacpp-q8_0 | 38.8% (240 / 619) |
| carthage-all6h6 | 38.6% (239) |
| llamacpp-q5km | 37.5% (232) |
| carthage-all5h6 | 37.3% (231) |
| carthage-v6d6k6h6 | 36.5% (226) |
| carthage (default) | 34.2% (212) |
| carthage-down6 | 33.1% (205) |
| llamacpp-q4km | 32.1% (199) |

### Tier claims against llama.cpp (docs/GATES.md section 3, `tier_claims.json`)

Perplexity: paired per-chunk bootstrap of Δ mean NLL (Carthage − llama.cpp); a tier is "at or below" when the upper
CI is ≤ +0.005 nats. llama.cpp's per-chunk NLL is its own unclipped estimate (amendment 2026-10-27b, below); the
clipped column is the method the verdicts were first published with. GSM8K: lower CI of Δ ≥ −3.0 points, decided on
set D alone; set C is shown for reference and is never pooled. `python3 bench/baselines/tier_claims.py` recomputes
the table (no GPU).

| Carthage | llama.cpp | Δ NLL unclipped [95% CI] | Δ NLL clipped (as first published) | Δ GSM8K D [95% CI] | Δ GSM8K C (descriptive) | Tier |
| --- | --- | --- | --- | --- | --- | --- |
| carthage | Q4_K_M | −0.0039 [−0.0178, +0.0093] | +0.0045 [−0.0098, +0.0182] | **+2.1 [−1.6, +6.0]** | −0.6 [−5.0, +3.6] | not claimed (ppl) |
| carthage-down6 | Q4_K_M | **−0.0110 [−0.0243, +0.0019]** | −0.0026 [−0.0161, +0.0103] | **+1.0 [−2.7, +4.7]** | +0.0 [−4.0, +4.2] | not claimed (held-out miss) |
| carthage-all5h6 | Q5_K_M | **−0.0136 [−0.0210, −0.0065]** | **−0.0053 [−0.0141, +0.0032]** | −0.2 [−3.7, +3.4] | −1.4 [−5.4, +2.4] | not claimed (GSM8K) |
| carthage-v6d6k6h6 | Q5_K_M | −0.0036 [−0.0122, +0.0055] | +0.0047 [−0.0051, +0.0153] | −1.0 [−4.8, +2.7] | −2.6 [−6.6, +1.6] | not claimed |
| carthage-all6h6 | Q5_K_M | **−0.0208 [−0.0276, −0.0142]** | **−0.0125 [−0.0208, −0.0045]** | **+1.1 [−2.1, +4.4]** | −2.0 [−5.4, +1.4] | **claimed** |
| carthage-all6h6 | Q8_0 | +0.0062 [+0.0023, +0.0103] | +0.0148 [+0.0093, +0.0205] | **−0.2 [−2.7, +2.4]** | −2.0 [−5.0, +1.0] | not claimed (ppl, worse) |
| carthage-c4a5 | Q4_K_M | **−0.0269 [−0.0392, −0.0151]** | **−0.0185 [−0.0309, −0.0062]** | **+4.7 [+1.0, +8.4]** | +3.2 [−1.2, +7.6] | **claimed** (held-out required, met) |

Bold = that rule met.

**The clipping defect (amendment 2026-10-27b).** llama.cpp's per-token NLL here came from its `--kl-divergence-base`
file, which stores log-probabilities as uint16 in a 16-nat window; the 27-34 targets below the window are clipped, so
the mean runs low. Measured after the set-D results: the F16 GGUF reads 19.2915 (−0.82% vs the fp32 reference)
through the clipped values and 19.4579 (+0.04%) through llama-perplexity's own estimate, a bias of about 8.5 mnats
toward llama.cpp, larger than the 5-mnat threshold. The fix takes per-chunk NLL from llama-perplexity's running
estimates (checked against its final value; the per-token file is byte-identical on rescoring). Since it was found
after the results and moves every pair toward Carthage, the verdicts published with the clipped values stand as the
record, and the one verdict it flips, `down6` vs Q4_K_M, was provisional until the same rule ran on the
preregistered held-out text. It **missed there** and is not claimed (below).

### Held-out perplexity (WikiText-2 validation, amendment 2026-10-27b)

Same chunking, scoring and bootstrap on the first 40 × 512 tokens of the validation split (`ppl_wt2val/`, cell
`qwen3-0.6b-wt2val`; fp32 reference 16.3436, reproduced exactly). Decisive only for `down6` vs Q4_K_M; descriptive for
the rest.

| Carthage | llama.cpp | Δ NLL unclipped [95% CI] | Δ NLL clipped |
| --- | --- | --- | --- |
| carthage | Q4_K_M | +0.0082 [−0.0038, +0.0196] | +0.0121 |
| carthage-down6 | Q4_K_M | −0.0023 [−0.0149, +0.0093] (miss) | +0.0016 |
| carthage-all5h6 | Q5_K_M | **−0.0144 [−0.0221, −0.0064]** | −0.0097 |
| carthage-v6d6k6h6 | Q5_K_M | **−0.0117 [−0.0199, −0.0042]** | −0.0071 |
| carthage-all6h6 | Q5_K_M | **−0.0243 [−0.0313, −0.0172]** | −0.0197 |
| carthage-all6h6 | Q8_0 | +0.0043 [+0.0007, +0.0081] | +0.0087 |
| carthage-c4a5 | Q4_K_M | **−0.0207 [−0.0325, −0.0087]** (decisive, amendment 2026-10-28) | — |

Perplexity vs the fp32 reference here: Q8_0 +0.09%, all6h6 +0.52%, all5h6 +1.52%, v6d6k6h6 +1.79%, Q5_K_M +2.99%,
down6 +4.53%, Q4_K_M +4.77%, default +5.63%. The clipping bias is smaller on this text (about 4 mnats).

What this supports, and no more:

- **`c4a5` is at or below Q4_K_M** (GATES amendment 2026-10-28, preregistered with its recipe before the artifact
  existed; claimed only if test perplexity, held-out perplexity and GSM8K D all pass). Every rule passes with margin
  and every CI excludes 0 in Carthage's favour: Δ NLL −0.027 test and −0.021 held-out, GSM8K D +4.7 [+1.0, +8.4]
  (36.8% vs 32.1%). It streams **fewer** bytes than Q4_K_M (5.14 vs 5.24 matmul bpw), so this is an iso-bits quality
  win, at 1.79x Q4_K_M's decode at 512 tokens (271.6 vs 152.1 tok/s) and a 4.6x lower TTFT (114 vs 526 ms).
  Perplexity vs the fp32 reference: +1.54% test (Q4_K_M +4.30%), +2.63% held-out (Q4_K_M +4.77%). Recipe: every
  layer linear W5 g64 act-order + MSE GPTQ (regenerated here, `models/gptq/Qwen3-0.6B-w5g64-had-ao-mse.safetensors`
  sha256 `d1b40823...`; not bit-identical to the historical file: 193 of 588 tensors differ by at most 6 codes), the
  default's production W4 g256 head and W8 lookup table byte for byte (`tools/make_hb_cbin.py`). Simulator vs native
  on the Q1 items: 21.418 vs 21.423 (−0.025%). It is the third candidate decided against Q4_K_M on set D; the
  held-out condition was added for that reason. Long-context and batch cells are not measured yet.

- **`all6h6` is at or below Q5_K_M** on both perplexity (CI excludes 0 in Carthage's favour,
  under either NLL) and GSM8K, at 1.6x Q5_K_M's single-user decode at 512 tokens (236.1 vs 148.0 tok/s), 1.9x at
  4,096 (148.0 vs 79.3) and a 4.5x lower TTFT at 512 (117 vs 527 ms). It does so at 6.50 matmul bpw against
  Q5_K_M's 5.88, so it is not an iso-bits win; it is a quality-and-speed tier.
- `all6h6`'s perplexity lead over Q5_K_M holds on the held-out text (−0.024 nats, CI excludes 0).
- `down6` vs Q4_K_M: not claimed. It met both rules on the test text only after the clipping fix and then missed
  the preregistered held-out check (upper CI +0.0093). It is level with Q4_K_M at 4.76 matmul bpw against 5.24 and
  2.1x the decode speed at 512 tokens (313.5 vs 152.1 tok/s), which is a speed claim, not a quality tier.
- `all5h6` (5.76 bpw, below Q5_K_M's 5.88) meets the perplexity rule under either NLL but misses GSM8K by 0.7 points
  of CI (Δ −0.2): unresolved, not a loss, and per the amendment it is not retried on more items.
- The default meets the GSM8K rule against Q4_K_M; on perplexity it is level (−0.0039 test, +0.0082 held-out, CIs
  about ±0.013), not shown below.
- `all6h6` stays measurably worse than Q8_0 on perplexity (+0.006 nats unclipped, +0.015 clipped) although level on
  GSM8K; Carthage still has no Q8_0-quality tier.
- C and D disagree in direction for the Q4_K_M pairs (C −0.6, D +2.1) by less than either CI's half-width; that is
  the sampling noise the larger confirmatory set was chosen to cut.

## Q8_0-class candidate: all-W8 (2026-10-28, not claimed)

`carthage-w8gh` (`models/cbin/qwen3-0.6b-w8g128-had-gptq2dh.cbin`): every linear and the tied head symmetric W8,
group 128, Hadamard-rotated; 8.125 matmul bpw against Q8_0's 8.50. Built with `tools/convert.py --bits 8 --group 128
--head-bits 8 --hadamard`, then two tensors re-quantized with GPTQ at the same format and size
(`scripts/gptq_dense.py --stream --head --bits 8 --group 128 --w8 "" --hadamard`, WikiText-2 train calibration;
`tools/patch_w8_cbin.py --only layers.2.down,lm_head`).

How the two tensors were chosen (`tools/cbin_sim.py` on the Q1 items, WikiText-2 test windows): the round-to-nearest
W8 artifact lost 2.2 mnats to fp16, and restoring **layer 2's down projection alone** recovered all of it. Its input
carries Qwen3's attention-sink activation (one token per window at about 2,600, against a median token peak of 1.7);
W8 rounding there is costly in proportion, and GPTQ, whose Hessian that token dominates, removes it. GPTQ on every
matrix was *worse* (21.027 vs 21.000 native on the Q1 items): it fixes layer 2 and costs elsewhere, so only layer 2
is taken from it. The head (0.6 mnats in the budget) was added after the layer-2-only artifact missed the test-text
rule by 0.3 mnats; the validation text had already been looked at for the earlier W8 variants, so neither text is
untouched for this artifact. GSM8K set D was.

| | Test ppl (vs fp32) | Δ NLL vs Q8_0, test [95% CI] | Δ NLL vs Q8_0, validation | Δ GSM8K D vs Q8_0 | Decode 512 / 4,096 | TTFT 512 |
| --- | --- | --- | --- | --- | --- | --- |
| W8 round-to-nearest | +0.21% | +0.0043 [+0.0021, +0.0067] | +0.0034 [+0.0005, +0.0064] | — | — | — |
| + layer 2 down GPTQ | +0.04% | +0.0026 [−0.0001, +0.0053] | +0.0010 [−0.0014, +0.0035] | — | — | — |
| **+ head GPTQ (`w8gh`)** | **−0.03%** | **+0.0019 [−0.0006, +0.0043]** | **+0.0001 [−0.0023, +0.0026]** | −1.1 [−3.6, +1.3] | 221.2 / 141.7 tok/s | 112 ms |
| llamacpp-q8_0 | −0.22% | | | | 120.0 / 70.7 tok/s | 532 ms |

- **Not claimed as a Q8_0 tier:** it meets the perplexity rule on both texts but misses the GSM8K rule (lower CI
  −3.6; Δ −1.1, so unresolved, not a loss). Per the set-D amendment it is not retried on more items.
- Its perplexity is at the fp32 reference on the test text and level with llama.cpp's own F16 GGUF (Δ −0.0007
  [−0.0025, +0.0011]): W8 here is effectively lossless, at 1.84x Q8_0's decode (2.0x at 4,096 tokens) and 4.8x
  lower TTFT.
- The smoke row (`smoke/s2`) has the reference's first 8 greedy tokens (8 / 8) but is rejected by the harness's
  fail-closed guard: the engine's GPU process ran for less than the watcher's 1 s poll and stayed unattributed.
- The finding transfers in part: on the W4 production artifact, layer 2's down holds 1.5 of the 49.7 mnats.

## Qwen2.5-1.5B and 3B (ROADMAP M0 / M0b, 2026-10-28/29)

Both preregistered before their artifacts existed (GATES amendments 2026-10-28b, -28c, -28d), against Qwen's official
Q4_K_M files on the same 40 x 512 WikiText-2 chunks (test and validation) and GSM8K set D (decisive) / C (descriptive),
the prompts tokenizing to exactly the pinned Qwen3 ids (checked by `tests/test_m0_harness.py`). The Q4_K_M files are not
uniform 4-bit: a separate Q6_K head, a Q4_K embedding and one Q6_K body tensor per layer. M0: GPTQ + Hadamard W4 g64,
V W8, GPTQ W4 head, W8 embedding lookup. M0b: the same body, the tied head and lookup as one W8 table; decided at
97.5% intervals as the second candidate on the same cells. RTN rows (`qwen2.5-1.5b-w4g64-v8-vdown-head8`,
`qwen2.5-3b-w4g64-head8-rtn`) are superseded by these.

| Row | File MB | Perplexity test / held-out | Δ NLL vs Q4_K_M test (CI) | held-out (CI) | GSM8K D | Δ D (CI) | Decode tok/s | TTFT ms | % of ceiling | Tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5B llama.cpp Q4_K_M | 1,117 | 9.581 / 8.516 | | | 54.9% | | 98.6 | 1,169 | 52% | |
| 1.5B `carthage-m0` | 1,119 | 9.315 / 8.367 | −0.0282 [−0.0379, −0.0184] | −0.0177 [−0.0250, −0.0102] | 52.8% | −2.1 [−6.1, +1.9] | **166.9** | **288** | 79% | not claimed (D) |
| 1.5B `carthage-m0h8` | **987** | **9.246 / 8.317** | −0.0356 [−0.0465, −0.0249] | −0.0237 [−0.0321, −0.0151] | 55.6% | +0.6 [−3.7, +5.2] | 152.3 | 289 | 81% | not claimed (D, 97.5%) |
| 3B llama.cpp Q4_K_M | 2,105 | 8.378 / 7.587 | | | 66.1% | | 58.0 | 2,410 | 60% | |
| 3B `carthage-m0` | 2,070 | 8.269 / 7.560 | −0.0131 [−0.0206, −0.0052] | −0.0036 [−0.0107, +0.0035] | 69.1% | **+3.1 [−0.3, +6.6]** | **86.8** | **503** | 81% | **C4 claimed** |
| 3B `carthage-m0h8` | **1,895** | **8.224 / 7.484** | −0.0185 [−0.0269, −0.0099] | −0.0137 [−0.0205, −0.0066] | 68.5% | **+2.4 [−1.8, +6.6]** | 81.3 | 507 | 83% | **C4 claimed** (97.5%) |

Perplexity: llama.cpp's own (unclipped) figure; Carthage the harness llscore. Decode / TTFT: 512-token prompts (W1), 128
generated, median of 3 runs x 3 passages; % of ceiling from `tools/roofline.py` (188.1 GB/s). Reading:

- **3B: the C4 tier is claimed twice** (and `carthage-m0`, decided at its preregistered 95%, also passes at 97.5%:
  held-out upper +0.0046, D lower −0.81): `carthage-m0` is the speed option (1.50x llama.cpp's decode, 4.8x lower TTFT);
  `carthage-m0h8` the quality option (better on both texts than M0, a file 10% smaller than Q4_K_M, 1.40x the decode).
- **1.5B: not claimed.** Both recipes are better than Q4_K_M on perplexity by a wide margin and faster (1.69x / 1.54x
  decode, 4.1x lower TTFT); the W8 head moved GSM8K D from −2.1 to +0.6 points, but neither lower bound reaches −3.0.
  Set D allows no further Qwen2.5 candidate (amendment 2026-10-28c); a new claim needs a new held-out GSM8K set.
- `carthage-m0h8` 1.5B and Q4_K_M read the same bytes per token (1,000 vs 997 MB): the 1.54x is kernel efficiency
  alone (81% vs 52% of the bandwidth ceiling).

### Equal-speed view: the next model size at about the same speed (X5 PLAN step 1, 2026-10-31)

The same measured rows read the other way: what quality a user gets at about llama.cpp's speed. Nothing below was
re-measured; every number comes from the table above (W1 decode / TTFT: 512-token prompts, 128 generated, median of 3
runs x 3 passages; perplexity on the same 40 x 512 WikiText-2 test chunks; GSM8K set D, 619 items, greedy, the
pinned prompts). Both models share one tokenizer, so the perplexities score the same tokens. GSM8K differences are paired
item bootstraps (10,000 resamples, seed 0, 95%) over the same 619 items (`python3 bench/baselines/gsm8k.py score --set D
OUT reports/baselines/runs/llamacpp-q4km-q25-1.5b/qwen2.5-1.5b/gsm8k/d1 reports/baselines/runs/<row>/gsm8k/d1`).

| Row | Decode tok/s (vs llama.cpp 1.5B) | TTFT ms | Perplexity test | GSM8K D | Δ D vs llama.cpp 1.5B (95% CI) |
| --- | --- | --- | --- | --- | --- |
| llama.cpp 1.5B Q4_K_M | 98.6 (1.00x) | 1,169 | 9.581 | 54.9% | |
| llama.cpp 3B Q4_K_M | 58.0 (0.59x) | 2,410 | 8.378 | 66.1% | +11.1 [+6.8, +15.5] |
| Carthage 3B `carthage-m0` (C4 claimed) | 86.8 (0.88x) | 503 | 8.269 | 69.1% | +14.2 [+9.9, +18.6] |
| Carthage 3B `carthage-m0h8` (C4 claimed) | 81.3 (0.82x) | 507 | 8.224 | 68.5% | +13.6 [+9.2, +18.1] |

Reading (measured): at 0.88x llama.cpp's 1.5B decode speed and 2.3x lower TTFT, Carthage runs the 3B, which scores
+14.2 GSM8K points and 13.7% lower perplexity. Most of that quality is the larger model's (llama.cpp's own 3B: +11.1),
so the engine's contribution is the speed: llama.cpp runs that 3B at 0.59x. Single-user W1 workload only; the
comparison is not a tier claim (the tier rule compares the same model).

## Reproducing

`bench/baselines/README.md` has the commands; `campaign.sh`, `gsm8k_rest.sh`, `down6.sh`, `tiers.sh` and
`gsm8k_d.sh` are the exact sequences used. `python3 bench/baselines/gsm8k.py score [--set D] OUT RUN...` rescoring,
`tier_claims.py` and `analyze.py` need no GPU.
