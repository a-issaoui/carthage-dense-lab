# N1: full native context on the dense engine (branch research/n1-context, from master 1ddbc8f)

Goal (user, 2026-11-03): agents drive Carthage with contexts that grow and vary between runs; the dense engine must run
each model to its native length (Qwen2.5-1.5B / 3B: 32,768; Qwen3-0.6B: 40,960) exactly, on the GPU, and fast.
Rules unchanged: exact greedy decoding, no training, numerics changes only through their gates, serialized GPU queue,
Codex review, the full suite on the exact tree before merging.

## 1. The ceiling: an 8,192-row RoPE table (BUILT)
- **Gap:** every dense artifact stores rope_cos / rope_sin for the converter's max_len (8,192; the 0.6B gptq-had
  4,096), and native/engine_load.cu refused a longer max_len.
- **Change:** the 7B's verified sidecar (X5 L4) in the dense loader.
  - tools/rope_extend.py computes the extension with the engine's own torch formula and the model's rope_scaling,
    only up to max_position_embeddings (read from the header's raw config, its source directory or CONFIG_DIR), and
    writes it only if every stored row is reproduced bit for bit. MLA and a second (local) table are refused.
  - The loader (CARTHAGE_ROPE_TABLE) re-checks the stored rows against the file's and uploads only max_len rows
    (fp16 cos + sin: 32,768 x 128 x 4 bytes = 16 MiB at 32k). The post-load VRAM admission measures it.
- **Measured (research/n1/results/identity_*.txt):** below the stored rows, prefill logits and 24 greedy tokens at
  max_len = stored rows without the sidecar and at the long max_len with it are bit-identical (1.5B and 3B at 17 /
  1,000 / 4,096 / 8,167 tokens, 0.6B at 17 / 1,000 / 2,048 / 4,071); beyond them all three load, prefill and decode
  coherent text to position 32,767 (1.5B, 3B) / 16,383 (0.6B).
- **Tests:** tests/test_rope_extend.py (CPU, 6), tests/test_dense_rope_sidecar.py (GPU).

## 2. Long prompts were slow on the 1.5B: PA2 for G = 6 (BUILT, gates passed)
- **Found:** a 16k prompt took 55 s on the 1.5B and 36.5 s on the twice larger 3B. nsys: 88% in PA1
  (prefill_attention_kv1_kernel). PA2 (the tiled flash prefill, default on) required 64 % G == 0; the 1.5B has G = 12 / 2
  = 6.
- **Change:** a block owns floor(64 / G) rows and its remaining vectors are padding (every score masked, which leaves
  them inert); G <= 64. For every G dividing 64 nothing changes: the 3B's logits are byte-identical after the change.
- **Kernel test:** native/test_prefill_flash.cu adds G = 6 (KV1 and plain) and G = 7: error vs fp64 equal to PA1's
  (0.000974), chunk-independent, repeatable.
- **Measured:** 1.5B prefill 8,192 tokens 6.6 s (1,241 tok/s), 16,384 19.8 s (was 55.0), 32,700 67.0 s (was ~206).
- **Gate (PA2's own, on the 1.5B, PA1 vs PA2, same artifact):** quality.py LM NLL set A +0.0018 [-0.0038, +0.0076],
  set B +0.0002 [-0.0039, +0.0042] nats (limit +0.05 on the upper bound): pass. The Qwen2 sets have no tasks, so
  GSM8K A / B is added (queue 02).
- **Paired prefill A/B, PA1 vs PA2 on the 1.5B (queue 01, tools/bench_prefill.py, 5 rounds, measured):**

  | prompt tokens | PA1 | PA2 | time ratio [95% CI] |
  |---:|---:|---:|---|
  | 128 | 67.4 ms | 64.0 ms | 0.950 [0.947, 0.954] |
  | 512 | 283.6 ms | 246.5 ms | 0.869 [0.866, 0.870] |
  | 2,048 | 1,696.8 ms | 1,139.7 ms | 0.672 [0.670, 0.673] |
  | 4,096 | 4,898.9 ms | 2,701.5 ms | 0.552 [0.551, 0.553] |
  | 8,192 | 15,841.4 ms | 7,092.2 ms | 0.448 [0.447, 0.449] |
  | 16,384 | 55,861.2 ms | 20,984.7 ms | 0.376 [0.375, 0.377] |

- **Long-context NLL at 16k, PA1 vs PA2 (research/n1/long_nll.py, 6 windows per corpus, last 256 tokens decoded):**
  wt2 -0.0002 [-0.0033, +0.0026], src +0.0004 [-0.0011, +0.0021] nats; greedy agreement 97.7% / 99.0% (teacher-forced
  argmax, reassociation flips near-ties).
- **Queue 01's 32k "long context helps" runs were refused by the engine, correctly:** the script asked for max_len =
  window + 8 = 32,776 > the sidecar's 32,768 rows. The script now uses max_len = window; rerun in queue 02.

## 3. Long context works, and helps (queue 02, measured)
**Full 32k prefix vs only the last 3,840 tokens, the same 256 scored tokens** (research/n1/long_nll.py, 4 windows per
corpus). A broken extension past 8,192 would raise the NLL.

| model | wt2 delta [95% CI] | src delta [95% CI] |
|---|---|---|
| 1.5B | -0.033 [-0.077, -0.004] | -0.025 [-0.085, +0.029] |
| 3B | -0.049 [-0.106, -0.016] | -0.021 [-0.077, +0.029] |

**GSM8K, PA1 vs PA2 on the 1.5B:**
- set A: 65 -> 62, -3.0 [-8.0, +1.0];
- set B: 57 -> 59, +2.0 [-3.0, +7.0];
- pooled: -0.5 points.

Both sets are admissible under the declared rule. research/n5/QUALITY.md shows that ~5% of the items flip between the
arms, which is what a pure reassociation looks like. **PA2 stays the default for G = 6.**

## 4. Speed against llama.cpp at long context (queues 02 / 02b, measured)
128 greedy tokens after the prompt, 3 runs each (medians), 3,400 MiB cap, bench/baselines/run.py wlong:N. llama.cpp is
Q4_K_M at its best setting here (fa on; fa off and -ub 2048 are slower or equal). Peak = total device MiB.

| model | prompt | Carthage TTFT | llama.cpp TTFT | Carthage decode | llama.cpp decode | Carthage / llama.cpp peak |
|---|---:|---:|---:|---:|---:|---:|
| 1.5B | 8,192 | 7.09 s | 30.33 s | 99.7 tok/s | 77.0 tok/s | 1,524 / 1,320 |
| 1.5B | 16,384 | 20.78 s | 86.33 s | 69.0 tok/s | 61.1 tok/s | 1,752 / 1,552 |
| 1.5B | 32,000 | 66.39 s | 263.36 s | 42.5 tok/s | **44.4** tok/s | 2,092 / 1,994 |
| 3B | 8,192 | 13.07 s | 54.66 s | 56.3 tok/s | 48.2 tok/s | 2,540 / 2,304 |
| 3B | 16,384 | 37.31 s | 141.97 s | 39.1 tok/s | **40.9** tok/s | 2,832 / 2,600 |
| 3B | 32,000 | 113.83 s | 399.06 s | 24.3 tok/s | **30.8** tok/s | 3,268 / 3,164 |

- **TTFT:** Carthage is 3.5-4.3x faster at every length; end to end (TTFT + 128 tokens) it wins every row.
- **Decode:** Carthage wins at 8k and loses from 16k (3B) / 32k (1.5B): -4%, -4%, -21%. Not done: the goal is every
  axis.
- **llama.cpp with flash attention off** (the GTX 1650 has no tensor cores, so it was re-screened): equal TTFT, decode
  2-3x slower (1.5B 42.3 / 26.4 / 15.1 tok/s at 8k / 16k / 32k), and the 3B at 32k does not fit: out of memory
  allocating its 1,092 MiB compute buffer.
- **Model check (the fundamental rule).** Decode time per token is linear in the context: fit residuals <= 0.18 ms.
  - The fit [measured]: Carthage 1.5B 5.30 ms + 0.568 ms per 1k positions, 3B 9.62 + 0.982; llama.cpp 1.5B 9.76 +
    0.399, 3B 16.57 + 0.493.
  - The prediction [calc] was each KV byte read once at ~170 GB/s: 0.169 (1.5B) / 0.217 (3B) ms per 1k positions. It
    is off by 3.37x and 4.53x, a model bug.
  - **The first explanation was wrong, and queue 06 refuted it.** It said the excess (0.562 G, 0.566 G) was the fp16
    one-row kernels re-reading the group's KV G times from DRAM, about 44% of the re-reads hitting L2.
  - **Queue 06 [measured], CARTHAGE_O19=1:** the grouped reader loads each K / V row once per KV head and computes all
    G heads from registers. Same binary and harness, 3 runs each; the runs agree to ~0.1%. Some CPU work of mine
    overlapped these rows, but the spread shows no effect.

    | model | prompt | default decode | O19 decode | ratio |
    |---|---:|---:|---:|---:|
    | 1.5B | 8,192 | 99.7 | 111.8 | 1.12 |
    | 1.5B | 16,384 | 69.0 | 81.5 | 1.18 |
    | 1.5B | 32,000 | 42.5 | 53.0 | 1.25 |
    | 3B | 8,192 | 56.3 | 60.8 | 1.08 |
    | 3B | 16,384 | 39.1 | 45.3 | 1.16 |
    | 3B | 32,000 | 24.3 | 30.4 | 1.25 |

  - **The fit:** O19's slope is 0.418 (1.5B) / 0.694 (3B) ms per 1k positions = 0.413 G / 0.400 G times the
    single-read cost. It still scales with G although each byte is loaded once.
  - **Against the prediction:** 56-93 / 39-60 tok/s at 32k were predicted [calc]; 53.0 / 30.4 were measured. A model
    bug by the rule: the G-proportional cost is not mainly DRAM traffic.
  - **The new hypothesis:** per-(row, head) work makes both kernels issue- or latency-bound: a 5-step warp-shuffle
    reduction and two exps per row per head (o19_part_kernel: one warp per row, G dot products reduced across 32
    lanes). llama.cpp's slope (~2.3x, the same at G = 6 and 8) fits a tiled kernel without per-row reductions.
  - **Test (queue 08):** ncu on decode_attention_as1_quant_kernel and o19_part_kernel at 32k. The prediction is in
    the script.
  - **Queue 08, ncu at 32k on the 1.5B, 28 launches each (replay durations, not timings) [measured]:**

    | metric | AS1 (default) | O19 |
    |---|---:|---:|
    | duration per layer | 662 us | 327 us |
    | grid | 24 blocks (14 SMs) | 1,024 blocks |
    | achieved occupancy | 21.6% | 60.9% |
    | L2 throughput / hit rate | **80.9%** / 61% | 31.1% / 12% |
    | DRAM throughput | 58.9% | 57.7% |
    | issue slots busy | 43.3% | **72.3%** |

    - AS1 is L2-bandwidth bound: the G re-reads mostly hit L2 and saturate it, on too few blocks. The first
      explanation was right about the re-reads and wrong about where they land.
    - O19 is issue-bound: per-(row, head) shuffles, exps and FMAs, ~30 warp instructions per (row, head) by count.
    - Against the queue 08 prediction: "issue / latency bound" holds for O19, not for AS1; "DRAM < 50%" was wrong
      (58-59%).
  - **The fix design [calc]:** a lane-per-row tiled kernel.
    - K tiles in padded shared memory, QK^T as FMAs, one reduction per 32-row chunk, PV lane-per-dimension: ~8.5
      warp instructions per (row, head).
    - Issue time ~0.28x O19's, so the kernel is DRAM-bound at ~190-230 us per layer (32.8 MB of KV per layer at 32k).
    - Decode at 32k: ~75-85 tok/s (1.5B), ~48-55 (3B).
    - One template for 1-16 rows, so verify rows are bit-identical to one-row decode by construction (A2).
  - **Consequence for the fix (A1, research/n5/FIXES.md):** grouping the loads is not enough. The kernel must take
    per-row reductions off the critical path, with K / V tiles in shared memory and QK^T / PV as plain FMAs per
    (head, row). O19 as it stands already beats llama.cpp at 32k on the 1.5B (53.0 vs 44.4), not on the 3B (30.4 vs
    30.8). It is tier 2 and not yet gated.
- **A harness bug of mine:** bench/baselines/run.py keys results by workload type, not length, so queue 02's 16k / 32k
  rows collided with the 8k tags and were refused. Queue 02b uses length-specific tags.

## 4b. Long-context exactness and retrieval (queue 05, gates declared in research/n1/long_gates.py, measured)
- **Exactness, 1.5B and 3B at max_len 32,768, 128 tokens after 16,000- and 32,000-token prompts (code, WikiText-2):**
  - every speculative run gives plain greedy's tokens: lookup (-8, ngram 3), longest suffix (-16, ngram 0), predicted
    outputs (the true output; an edited copy). That is 40 runs: PASS.
  - The verify path ran past the stored rows: lookup passes on the code prompts 38 / 72 (1.5B), 38 / 35 (3B).
- **Needle, a pass key at depths 10 / 50 / 90% of 16k and 32k haystacks:**
  - 1.5B: 6 / 6;
  - 3B: 5 / 6. Its miss answered "70,000." for 70000, which the declared rule counts as a miss.
  - Both PASS (>= 5).
- Results: research/n1/results/q05_long_gates_{1.5b,3b}.txt.
- **Known gap:** the library-only dense draft model (cdense_set_draft, not served) loads at the target's max_len
  under the same CARTHAGE_ROPE_TABLE, so a draft with another head dimension is refused past its stored rows (explicitly,
  "not an extension"). It is not a served path; it is recorded for N3.

## 5. Review
- **Codex round 1** (research/n1/results/codex_n1_review.txt): two findings in tools/rope_extend.py, both fixed with
  tests.
  - **P1:** several cached HF snapshots, ordered by name, could select a stale config with a larger native length. The
    tool now resolves refs/main and refuses several snapshots without it.
  - **P2:** a file holding local RoPE tables without local_rope_theta would pass. It is now refused on the tensors.
- **Codex round 2** (codex_n1_review2.txt): one finding, refuted. It claimed a VRAM leak if the second sidecar
  allocation throws. The constructor's Cleanup guard (native/engine_load.cu:19) calls release() on any throw, and
  release() frees rope_ext_cos_ / rope_ext_sin_; the first allocation is stored in the member before the second is made.
