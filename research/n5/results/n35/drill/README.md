# N35 KAT: drill-down of P12's misses G604 and G605 by kernel time (prediction written 2026-11-18, before any run)

P12 (`../p12/`) found two misses on the real KAT file (`kat-dev.cbin`, `CARTHAGE_Q35_LAYOUT=1`, max_len 24,576, the
fitted expert cache):

- **G604:** decode at context 24,576 ran at 21.76 tok/s against 29.2 [calc]. The "GPU before sync" part of the per-token split
  rose from 8.0 ms at 4,096 to 17.5 ms [measured].
- **G605:** TTFT was 21.3 s at 4,031 rows and 208.4 s at 24,447 rows, against 15.5 s and 105.0 s [calc, G574's record].

This queue attributes both to kernels.

    python3 tools/measuring_lock.py run -- python3 -P research/n5/results/n35/drill/q35_drill_queue.py --scratch <scratch>
    python3 -P research/n5/results/n35/drill/q35_drill_queue.py --dry-run --scratch <scratch>
    python3 -P research/n5/results/n35/drill/q35_drill_queue.py --predict

The queue creates `results/` beside this file (`queue.log`, `q35_drill.json`). Traces stay in `<scratch>`. It
reuses P12's queue by import: its Runner, preflight, scrub, session and split parsers, and nsys commands. The tests are
in `tests/test_q35_drill_queue.py`.

## Method

- **Four traced loads:** `nsys profile --trace=cuda` of `session`, each with one command: `G 9` and `G 33` of P12's real
  prompt (`../route/routes10.npz`), cut to 4,031 and 24,447 rows.
- **Warm cache first:** one untraced load writes the GEMV choice cache, and a traced load that tunes is refused (G589).
  On a warm cache the load launches no kernel [measured, P12].
- **A decoded token:** (G 33 - G 9) / 24 per kernel, from the `cuda_gpu_kern_sum` totals (P11's method). Its positions
  average 4,051 and 24,467.
- **The prompt pass:** G 9 less 8 decoded tokens, per kernel. It is cross-checked against the trace's own window: the
  kernels up to the first `argmax_final_kernel`, less one token. The prompt pass's own token comes from the host's
  argmax of the logits.
- **Busy and idle:** busy is the union of the kernel intervals (sqlite export) and idle is the span less busy. The part
  of idle that an H2D copy covers (the expert ring's stream) is kept apart from the host gaps. `wait_flag_kernel`, the
  GPU spinning while the CPU experts run (HG1), is kept apart from GPU work.
- **CPU experts:**
  - Decode: from the per-token split lines `session` prints (G572), by the same difference.
  - Prompt pass: none. Every piece has at least 48 rows (`moe_batch_min_`), so `moe_block_batch` runs the experts on the
    GPU from the PCIe ring.
  - `CARTHAGE_MOE_PROF` stays off: it adds an event wait per batched MoE layer.
- **Stamps:** each step logs the load average and the CPU seconds of processes outside the queue's tree (from /proc:
  machine busy ticks less the tree's ticks, N5 G606).

## Predictions

### Decode, per token, from 4,096 to 24,576

| Quantity | Predicted | Label |
|---|---|---|
| KV read of the 10 attention layers, 4,096 / 24,576 (83.0 / 501.1 MB at 159.9 GB/s) | 0.52 / 3.13 ms | calc (moe.mixers, G570 a) |
| Added by context: the model's only growing term | +2.6 ms | calc |
| Attention-group kernels' share of the measured +9.5 ms "GPU before sync" | at least 6 ms | estimate |
| `wait_flag` (the GPU waiting on the CPU experts) | grows with the CPU part (+4.8 ms) and is not GPU work | estimate |

Why the attention kernel is the suspect: `decode_attention_kv1_kernel<8, 2>` runs one block per query head (16 blocks
of 8 warps on 14 SMs) with no split over positions. Each of the 16 blocks reads its KV head's whole history, and 8
query heads share each KV head. It is latency-bound and relies on L2 for the 8x reuse.

### Prompt pass

From `moe.prefill` / `moe.ttft` at R = 512, share 3, 1,348 resident blocks [measured at load by P12], with the measured
touched-expert table:

| Quantity | 4,031 rows | 24,447 rows | Label |
|---|---|---|---|
| TTFT, the model | 15.0 s | 101.7 s | calc |
| TTFT, G574's record (4,096 / 24,576 rows, g 2, 1,066 blocks) | 15.5 s | 105.0 s | calc |
| Attention scores and values, MACs / at gpu_macs 1.75e12 | 0.67e12 / 0.38 s | 24.5e12 / 14.0 s | calc |
| DeltaNet step, MACs / at gpu_macs | 0.13e12 / 0.07 s | 0.77e12 / 0.44 s | calc |
| Expert stream (PCIe at 6.32 GB/s) | 7.1 s | 37.6 s | calc |
| Launches, at 6 us each | 0.90 M, 5.4 s | 5.35 M, 32.1 s | calc |
| P12's miss, fitted as a n + b n^2 | a = 0.89 ms/row, b = 1.36e-7 s/row^2 | 81 s of the 103 s miss is the n^2 term | calc from P12's measurements |
| Attention kernels, measured: a scalar FP32 kernel at about 0.35e12 MAC/s (about a quarter of the GTX 1650's FP32 peak) | about 1.9 s | about 70 s | estimate |
| `dn_step` with a serial walk at about 20 us per row and layer | about 2.4 s | about 15 s | estimate |

The hypothesis to test is that the attention prefill holds the quadratic part, priced at 1.75e12 MAC/s (a rate fitted
on the 30B's int8 GEMMs) when it runs at a fraction of that. The serial DeltaNet step and the host's launch gaps hold the
linear part. A miss of more than 15% on any [calc] row above is a model bug, written `"miss": true` in the record.

## Steps and budget [estimate]

| Step | What | Budget |
|---|---|---|
| preflight | P12's refusals by name | 1 min |
| warm | one untraced load: the GEMV choice cache | 1 min |
| trace_4096 | `G 9` and `G 33` of 4,031 rows, traced; their stats and sqlite | 3 min |
| trace_24576 | the same at 24,447 rows (two prompt passes of about 3.5 min each) | 11 min |
| analysis | the difference tables, the windows, the model's terms | 3 min |
| verdict | `q35_drill.json`, scrubbed | 1 min |

Total 20 minutes.

## Results (run 2026-11-18 18:17 to 18:36, `results/q35_drill.json`)

- **Run conditions:**
  - Commit 10d79380, binary d327a4b3, its source stamp matching.
  - Host quiet at the start: no build or test running, load 0.77, 23.5 GiB of RAM available.
  - Load average per step 0.77 to 1.61, peak 2.12.
  - Other processes' CPU: 0.28 cores during the untraced load, and 1.1 to 1.5 cores during the traced loads (of 12).
    The difference follows nsys, so its helper processes are probably outside the queue's tree (register candidate).
- **Time:** 19.0 minutes in all, within the 20-minute budget. The 4,096 pair took 215 s against 3 minutes, and the
  24,576 pair 869 s against 11 minutes.
- **The nsys overhead:** the traced TTFT is 21.54 / 209.46 s against P12's untraced 21.28 / 208.43 s (+1.2% / +0.5%).
  Host-timed decode figures are inflated under the trace: 46.2 ms per token at 4,096 against 31.2 ms. The kernel times
  are GPU-side.
- **Noise:** prompt-pass kernels that leak into the per-token difference (0 instances per token) amount to about
  ±0.6 ms per token at 24,576 [measured]. That is the noise floor of the difference.

### G604, decode: ms per token, (G 33 - G 9) / 24 [measured]

| Kernel | 4,096 (mean pos 4,051) | 24,576 (mean pos 24,467) | Added |
|---|---|---|---|
| `decode_attention_kv1_kernel<8, 2>` (10 layers) | 1.86 | 11.74 | **+9.88** |
| `qgemm2_kernel<4, 64>` (prompt-pass noise, 0 per token) | -0.08 | 0.56 | +0.64 |
| `dn_step_kernel` (30 layers) | 1.99 | 1.70 | -0.30 |
| `ne1_routed_gemv_kernel` | 2.69 | 2.42 | -0.27 |
| Attention group | 2.00 | 11.48 | +9.48 |
| GPU work without `wait_flag` | 14.96 | 24.67 | +9.71 |
| `wait_flag` (the GPU waiting on the CPU experts) | 19.02 | 19.01 | 0.0 |

- **The kernel:** the one decode attention kernel holds the whole +9.5 ms. Its effective read rate is 41.6 / 43.7 GB/s
  on the KV bytes (83.0 / 501.1 MB), flat with context: about 47 ns per position and attention layer. The model charges
  159.9 GB/s.
- **The miss:** the added time is +9.48 ms against +2.62 [calc], 262% over: **a model bug**. The term is underpriced
  3.7x.
- **Correction [calc]:** charge the decode attention at the measured 43 GB/s until the kernel changes. The plan's
  construction C becomes:
  - 4,096: 30.96 + 1.34 = 32.30 ms, 30.96 tok/s against 32.04 measured (-3.4%);
  - 24,576: 34.25 + 8.61 = 42.86 ms, 23.3 tok/s against 21.76 (+7.2%).

  Both are within 15%. The rest of the 24,576 gap is the CPU experts' +4.8 ms (P12): the cache shrinks from 1,348 to
  1,060 blocks as the KV grows.

### G605, the prompt pass [measured]

| | 4,031 rows | 24,447 rows | Growth per row |
|---|---|---|---|
| TTFT (traced) / model | 21.54 / 15.02 s | 209.46 / 101.71 s | |
| Kernel busy / GPU span | 20.46 / 21.47 s | 203.69 / 209.37 s | |
| Idle (TTFT - busy) | 1.08 s | 5.77 s | 0.88 |
| of which under an H2D copy (the expert stream) | 0.83 s | 4.70 s | |
| of which host gaps | 0.25 s | 1.08 s | |
| H2D copy time (overlapped with the kernels) | 7.14 s | 39.22 s | |
| CPU experts | 0 (batched path) | 0 | |
| `prefill_attention_kv1_kernel<8>` | 2.77 s | 99.39 s | **5.87** |
| `dn_step_kernel` | 4.33 s | 26.29 s | 1.00 |
| Linears (`qgemm2` and `qgemv2`) | 7.44 s | 43.83 s | 0.97 |
| MoE (`cpu_to_gpu_w4` conversion, router logits, gather, scatter) | 4.76 s | 27.38 s | 0.95 |
| Launches | 0.79 M | 4.55 M | |

The window cross-check agrees with the difference to within 0.06 s per kernel.

What grows faster than the rows is the attention over the history alone. Every other part, the serial DeltaNet step
and the idle gaps included, is linear. The prompt pass is kernel-bound: idle is 5% of TTFT, and the expert stream and
the launches are hidden behind the kernels.

Against the model's terms [calc vs measured]:

| Term | Model, 4,031 / 24,447 | Measured | Error |
|---|---|---|---|
| Attention scores and values | 0.38 / 13.99 s | 2.80 / 99.60 s | 7.3x: runs at 0.24e12 MAC/s against 1.75e12 |
| DeltaNet step | 0.07 / 0.44 s (MACs only) | 4.33 / 26.29 s | 60x: 35.8 us per row and layer, serial, not a term |
| Launches | 5.40 / 32.12 s, charged serially | host gaps 0.25 / 1.08 s | over-charged 22 / 30x: launches overlap the kernels (about 1.3 us exposed per launch) |
| Everything else | 9.17 / 55.16 s | 14.41 / 83.57 s (TTFT less attention and dn_step) | 1.57 / 1.52x, the same per row: 3.4 ms per row |

Structure check: the 4,031-row rates (attention per MAC, everything else per row) predict 216.6 s at 24,447 rows
against 209.5 s measured (+3.4%).

The correction [calc] has four parts:

1. Price the prefill attention at a measured `attn_prefill_macs` of 0.24e12 MAC/s, which applies to this kernel only.
2. Add a `dn_step_serial` term of 35.8 us x rows x DeltaNet layers.
3. Charge only the exposed launch gap, about 1.3 us per launch, in place of 6 us serial.
4. Recalibrate `gpu_macs` for KAT's GEMMs and expert conversion, which run about 1.55x slower than the 30B's rate.

With 1 to 3 alone the model gives 17.4 / 186.8 s (-19% / -11%). With 4 as well it gives about 21.5 / 207 s, within 15%.

### Levers [estimate]

- **Decode:** route `gated_attention` through the split-part decode attention that the dense chain already has (as1 is
  byte-identical, dt1 is a reassociation). Both are excluded by `!cfg_.attn_gate` (G433).
  - At 85% of the read ceiling, the 10 layers' attention at 24,576 goes from 11.7 to about 3.4 ms with the merge.
  - The token would go from 45.9 to about 37.6 ms: 21.8 to about 26.6 tok/s (+22%).
  - At 4,096: about +1.3 ms, 32.0 to about 33.4 tok/s.
- **Prefill:**
  - Route it through the flash prefill PA2 (`kernels/carthage_prefill_flash.cu`, also behind `!cfg_.attn_gate`). If PA2
    reaches about 3x PA1's rate here, attention at 24,447 goes from 99.6 to about 35 s, and TTFT from 209 to about
    145 s.
  - A chunked (WY) DeltaNet step would take most of the 26.3 s serial walk, to about 5 s, and TTFT to about 125 s.
