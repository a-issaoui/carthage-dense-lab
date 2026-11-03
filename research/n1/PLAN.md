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

## 2. Long prompts were slow on the 1.5B: PA2 for G = 6 (BUILT, gates running)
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

## 4. Speed against llama.cpp at long context (queue 02 for 8k; queue 02b for 16k / 32k, measured)
1.5B, 8,192-token prompt, 128 greedy tokens, 3 runs, 3,400 MiB cap:

| engine | TTFT median | decode median |
|---|---:|---:|
| Carthage M0 | 7.09 s | 99.7 tok/s |
| llama.cpp Q4_K_M, fa on | 30.33 s | 77.0 tok/s |
| llama.cpp Q4_K_M, fa on, -ub 2048 | 29.72 s | 76.4 tok/s |

- **Model check [calc]:** the decode ceiling at 8k is ~140 tok/s (KV 224 MiB + ~1 GB of weights per token at ~170
  GB/s). Carthage is at ~70% of it.
- **The opponent:** llama.cpp's 270 tok/s prefill is low; the GTX 1650 has no tensor cores, so its flash attention is
  re-screened OFF in queue 02b.
- **A harness bug of mine:** bench/baselines/run.py keys results by workload type, not length, so queue 02's 16k / 32k
  rows collided with the 8k tags and were refused. Queue 02b uses length-specific tags.

## 5. Review
- **Codex round 1** (research/n1/results/codex_n1_review.txt): two findings in tools/rope_extend.py, both fixed with
  tests.
  - **P1:** several cached HF snapshots, ordered by name, could select a stale config with a larger native length. The
    tool now resolves refs/main and refuses several snapshots without it.
  - **P2:** a file holding local RoPE tables without local_rope_theta would pass. It is now refused on the tensors.
- **Codex round 2** (codex_n1_review2.txt): one finding, refuted. It claimed a VRAM leak if the second sidecar
  allocation throws. The constructor's Cleanup guard (native/engine_load.cu:19) calls release() on any throw, and
  release() frees rope_ext_cos_ / rope_ext_sin_; the first allocation is stored in the member before the second is made.
