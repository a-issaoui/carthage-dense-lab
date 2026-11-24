# Carthage — project overview

*A guided tour of what this repository is, how it was built, and what it demonstrates. For the engine's
operational reference (build, flags, kernels), see the top-level [README.md](../README.md).*

---

## In one paragraph

**Carthage is a from-scratch CUDA inference engine for decoder-only transformers, built for a deliberately hard
target: the NVIDIA GTX 1650 — 4 GB of VRAM, compute capability 7.5, and no Tensor Cores.** It stores weights as
4- or 8-bit integers, quantizes activations to INT8, and runs every matrix projection as an integer DP4A dot
product; decode executes as a captured CUDA graph and prompt processing as a tiled attention kernel. There is no
PyTorch at run time — only a native executable, a C ABI shared library, and a thin Python `ctypes` wrapper. On top
of the engine sits a quantization toolchain and an agent-evaluation harness. Every change in the repository is held
to the same rule: **predict the effect in writing, measure it, and explain any miss over 15%.**

## What this project demonstrates

This project is meant to show ML-systems engineering ability on a hard, concrete target. The honest claims:

1. **Low-level GPU kernel engineering.** A competitive W4A8 integer-DP4A linear algebra core (split-K GEMV for
   decode, tiled GEMM for prefill), online-softmax tiled attention, an INT8 KV cache, and CUDA-graph capture —
   written for a GPU with no Tensor Cores, where the usual libraries do not help.
2. **It beats a strong baseline on the metric that matters on this hardware.** The dense engine decodes **+17%
   faster** than the shipped reference at a **+1.0% perplexity** cost; the MoE coding-agent path decodes **~1.8×
   faster than llama.cpp** on the same card.
3. **A real, falsifiable engineering method.** Predict-then-measure with a 15% error budget, a three-tier numerics
   discipline with statistical (bootstrap-CI) gates, a 137-entry dispatch table at 100% kernel coverage enforced by
   tests, and a register in which *every* finding — including the failures — is written down with its evidence.
4. **Intellectual honesty under pressure.** The repository records its own losses as plainly as its wins: the
   coding agent currently scores **below** llama.cpp end-to-end, a promising prompt trick **did not generalize** to
   the held-out set, and two throughput targets are marked **closed** with no surviving candidate. None of this is
   hidden.

## The problem and its constraints

The target device is fixed and small: **4 GB VRAM, SM 7.5, no Tensor Cores.** Everything follows from that.

- **Fit before speed.** A useful model and its KV cache must live in 4 GB. This forces 4-bit weights, an INT8 KV
  cache option, and — for the MoE agent — keeping experts in CPU RAM and streaming them.
- **Integer math, not Tensor Cores.** Without Tensor Cores, the fast path is `dp4a` (4-way INT8 dot product). The
  engine is designed around it: INT8 activations with one FP32 scale per 64-element chunk.
- **Inference only, defined order, deterministic.** No training. Fusions are bit-exact for a fixed reduction order,
  so the same host and model produce the same tokens every run — a precondition for the whole measurement regime.

## Architecture

| Component | What it does | Where |
| --- | --- | --- |
| **W4A8 / DP4A linear** | INT8 activations, 1 FP32 scale per 64-element chunk (+ code sums for asymmetric weights); `qgemv2` split-K GEMV for decode, `qgemm2` tiled GEMM for prefill | `kernels/carthage_qlinear*.cu` |
| **CUDA-graph decode** | One captured graph serves every decode position; ids/slots/positions pushed via device buffers, one H2D copy per pass | `native/engine_forward.cu` |
| **Tiled-attention prefill (PA2)** | Causal attention as tiled FP32-core matmuls with online softmax per 64-key tile | `kernels/carthage_prefill_flash.cu` |
| **Long-context decode split + INT8 KV cache** | AS1 decode split; KV8/KV8V storage with the DT1 reader | `kernels/carthage_attention.cu`, `kernels/carthage_kv8.cu` |
| **C ABI + Python wrapper + server** | `native/capi_dense.cpp`, `runtime/native_dense.py`, OpenAI-compatible `build/carthage-server` | `native/`, `runtime/`, `serving/` |
| **Dispatch table** | 137 entries, 100% kernel coverage; which kernel runs for which shape/model, with its numerics class | `research/n5/dispatch.json` (+ `tests/test_dispatch_*.py`) |
| **VRAM cost model** | Predicts device memory per model/context; the server enforces a cap (3,400 MiB on the reference card) and refuses to start without one | `research/n5/`, `tools/carthage_cost/` |
| **Quantization toolchain** | GPTQ + Hadamard-rotated, per-layer mixed-width (W4/W6) recipes; reproducible byte-for-byte artifact builder | `tools/convert.py`, `tools/calibrate_gptq_w4_*.py`, `tools/make_hb_cbin.py` |

## The method (the part that is hardest to fake)

The working method, recorded in [`research/n5/README.md`](../research/n5/README.md) and the project's engineering rules:

- **Predict → measure → compare.** Every engine change ships a written prediction tagged `[calc]` — bytes moved
  (DRAM / L2 / PCIe), FLOPs, kernel launches, the roofline ceiling, VRAM, and the numerics tier — and a matched
  measurement tagged `[measured]`. **A prediction off by more than 15% is treated as a model bug** and explained
  before the result is claimed.
- **Three numerics tiers.** `byte_identical` / `reassociation` / `precision`. Any change that can alter output must
  pass its tier's gate, judged on bootstrap confidence intervals, not point estimates.
- **Dispatch in lockstep.** A new or changed kernel-selection rule updates `dispatch.json` in the *same commit*;
  tests fail on any unrecorded change, and separately check which kernels actually launch.
- **Everything is registered.** Every issue, however small — a slow path, a missing test, doc drift, an idea for
  later — goes into `research/n5/FIXES.md` the moment it is found, with its planned fix, prediction and evidence.
  A row only leaves with its evidence.
- **Dynamic, not imposed.** Every threshold, tile size, chunk and cap is either derived from the hardware and the
  model config through the cost model, or measured per GPU (autotune) — never an arbitrary constant.
- **Tiered validation under a lock.** Cheap per-lever checks first (~20–30 min), the full gate once per batch; all
  GPU work is serialized through `tools/measuring_lock.py` so timed rows are never disturbed.

## Results

All numbers measured on the GTX 1650 with the stated build. Point estimates below have confidence intervals and raw
files behind them (see the cited reports / result directories).

### Dense engine — Qwen3-0.6B (W4A8)

| Metric | Result | Baseline |
| --- | --- | --- |
| Decode, short context (128) | **357.4 tok/s** (+17.2%) | 305.0 tok/s shipped |
| Decode at context 1,024 / 4,096 | 297.9 / 177.0 tok/s | 259.8 / 163.6 |
| Prompt processing | 4,072 tok/s @128 … 2,139 tok/s @4,096; TTFT 31.6 ms → 1.92 s | — |
| Peak VRAM @128 (1K / 4K) | **638 MiB** (808 / 1,144) | 570 MiB shipped |
| Quality vs shipped | WikiText-2 ppl **+1.01%**, code/source +1.77%, task acc −0.53 / −0.07 pts, GSM8K −0.6 pts | all inside the gates |

Sources: [`README.md`](../README.md) status table and [`reports/CLAUDE_QUALITY_AUDIT.md`](../reports/CLAUDE_QUALITY_AUDIT.md),
`reports/performance/*`. A faster artifact exists (+0.6%) but fails the task-accuracy CI gate; a quality artifact
(W6 down-projections) is level-or-better on every gate at 341.6 tok/s.

### Coding agent — KAT-Coder-V2.5-Dev (256-expert MoE)

A `qwen3_5_moe` mixture-of-experts (Gated DeltaNet + gated attention, head_dim 256), served at a **32,768-token**
window with CPU-resident experts, driven end-to-end by the agent harness and scored by E2E-2's hidden tests.

| Metric | Native Carthage | llama.cpp (same GPU & tasks) |
| --- | --- | --- |
| Decode throughput | **32.5 / 32.3 tok/s** | 18.3 tok/s (**~1.8× slower**) |
| Peak VRAM @ 32,768 ctx | **3,588 MiB** (under the 3,600 cap, on 4 GB) | 3,136 MiB |
| E2E-2 tasks solved | **20 / 32** (both runs, deterministic) | **26 / 32** (band 23.6 ± 1.6, 8 rows) |
| First request vs reference | byte-identical on 32 / 32 | — |

Sources: `research/n5/results/n35/stage7/`, commits `883aec73`, `f8cc64f7`. Thinking is off in both arms.

## What is open or unresolved (stated plainly)

- **The agent runs faster but scores lower.** Native KAT at **20/32** trails llama.cpp's **26/32**. The deficit is
  behavioural — repeated identical tool calls and loops causing 5–6 timeouts — not numerics or infrastructure. Only
  two native rows exist; the project's own rule wants ≥3 per side before a firm ranking, so the ranking is
  **provisional**.
- **A prompt trick that did not generalize.** Putting the server's own requirement list in the first message raised
  the dev score to 25/32 but the held-out set read only **7 / 34** (12 timeouts). By its pre-registered rule, "the
  gain does not carry over" — recorded as no gain, not quietly dropped.
- **Throughput ceilings.** Short-context dense decode is near its memory-bandwidth floor: **400 tok/s has no
  surviving candidate and 500 tok/s is closed** for the representations tested.
- **Scope honesty.** The INT8 full KV cache is faster but fails the GSM8K gate (−3.4 pts), so it is opt-in only.
  Larger dense models (1.5B/3B) are speed-measured but not locally quality-validated; most other supported
  architectures are verified bit-exact only on tiny random-weight checkpoints.

## Timeline

| When | Milestone |
| --- | --- |
| 2026-10-24 | Standalone dense lab imported from a read-only production tree (see [`PROVENANCE.md`](../PROVENANCE.md)) |
| late Oct → early Nov | Dense Qwen3-0.6B W4A8 engine: PA2 prefill, KV8/KV8V, quality gating |
| 2026-11-03 → | N5 cost model, dispatch table, quality model |
| 2026-11-14 → 11-19 | KAT-Coder-V2.5: converter (`qwen3_5_moe`), native `--engine kat`, prefix reuse, Stage-7 E2E-2 evaluation |
| 2026-11-20 → 11-23 | Agent-harness experiments (requirement lists, end gate), held-out and multi-language rows |

## Where to look

```
kernels/     CUDA kernels (qlinear, prefill flash attention, kv8, attention)
native/      engine core, forward pass, CUDA-graph capture, C ABI
runtime/     Python ctypes wrapper
serving/     OpenAI-compatible server (build/carthage-server)
tools/       converter, calibrators, cost model, measuring lock
research/n5/ the cost model, dispatch.json, FIXES.md register, QUALITY.md, results/
tests/       dispatch + kernel + harness tests
docs/        this overview, RESEARCH_LOG.md
```

Build and run instructions, kernel details and launch flags are in the [README](../README.md#quick-start).

## Provenance

The engine code was copied on 2026-10-19 from a read-only production tree; the lineage and the exact source commit
are recorded in [`PROVENANCE.md`](../PROVENANCE.md). The research trail — including the many rejected experiments —
is in [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md) and the `research/n5/FIXES.md` register.
