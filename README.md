# Carthage Dense W4A8 — standalone

Carthage is a native CUDA inference engine for decoder-only transformers, tuned for one GPU class: the
NVIDIA GTX 1650 (TU117, SM 7.5, 4 GB, no Tensor Cores). Weights are stored per tensor as W4 or W8 (W5/W6
supported). Activations are quantized to INT8 with **one FP32 scale per 64-element chunk** (plus per-chunk code
sums for asymmetric weights), and every projection is an integer DP4A dot product. Decode runs as captured CUDA
graphs; prompt processing runs in eager chunks with a tiled attention kernel. There is no PyTorch at run time: a
native executable, a C ABI library and a small Python ctypes wrapper.

The repository also contains the research that produced the current Qwen3-0.6B artifacts, including many rejected
experiments. That history is in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md); this README documents the engine.

## What this project demonstrates

Carthage is a from-scratch systems-ML project — an INT8/DP4A inference engine, a quantization toolchain, and an
agent-evaluation harness — built for a deliberately hard target (a **4 GB, Tensor-Core-less GTX 1650**) and held to a
falsifiable, predict-then-measure discipline. Two milestones:

- **A dense W4A8 engine for Qwen3-0.6B** that decodes **+17% faster** than the shipped baseline at a **+1.0%
  perplexity** cost — every number measured on the card and gated by bootstrap confidence intervals (see
  [Status at a glance](#status-at-a-glance) below).
- **A native path for a 256-expert MoE coding agent (KAT-Coder-V2.5)** that runs a **32,768-token** agent workload in
  **3.6 GB** and decodes **~1.8× faster than llama.cpp** on the same GPU — while its current end-to-end task score
  (20/32) still trails llama.cpp (26/32), a gap tracked openly (see **Coding agent: KAT-Coder-V2.5** below).

The method is as much the point as the numbers: every change ships a written prediction (`[calc]`) and a matched
measurement (`[measured]`), a >15% miss is a bug to explain; numerics changes pass tiered statistical gates; a
137-entry dispatch table at 100% kernel coverage is enforced by tests; and **every finding, losses included, is
registered with evidence.** A guided tour for readers is in **[docs/OVERVIEW.md](docs/OVERVIEW.md)**.

## Status at a glance

Recommended artifact: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin`
(SHA-256 `d96a9ab98c0a51caab958323dad4689ee6747cd928f5a5ca31d3a937941b7755`), with its measured launch flags
([below](#launch-flags)). All numbers are measured on the GTX 1650 with the current build unless labelled otherwise.

| Area | Result | How it was measured |
| --- | --- | --- |
| Decode, short context | **357.4 tok/s** vs 305.0 tok/s shipped (+17.2%) | `decodebench`, context 128, 256 tokens, 5 interleaved process pairs ([raw](reports/performance/quality_ladder_speed.json)) |
| Decode at real context | 297.9 / 177.0 tok/s at context 1,024 / 4,096 (shipped 259.8 / 163.6) | same method ([raw](reports/performance/safe13_vs_shipped_ctx1024.json)) |
| Prompt processing | 4,072 tok/s at 128 tokens, 4,454 at 512, 3,866 at 1,024, 3,041 at 2,048, 2,139 at 4,096; TTFT 31.6 ms … 1.92 s; PA2b then cut 1–4% (4K: 1.84 s) | `prefillprof`, 512-row chunks, median of 5 ([raw](reports/performance/safe13_prefill.jsonl), [PA2b A/B](reports/performance/pa2b_prefill_ab.json)) |
| Peak VRAM | 638 MiB at context 128 (808 / 1,144 MiB at 1,024 / 4,096; shipped 570 MiB) | `decodebench` |
| Quality vs shipped | WikiText-2 ppl **+1.01%**, source/code **+1.77%**, task accuracy −0.53 / −0.07 points (CIs inside the −2 gate), GSM8K −0.6 points (500 items) | [quality audit](reports/CLAUDE_QUALITY_AUDIT.md) |

The earlier headline artifact `…-gu128all.cbin` decodes 0.6% faster (359.5 tok/s in the same paired run; 359.6 tok/s
in its original legacy-mode measurement). However, it fails the task-accuracy gate judged on its 95% CI (−1.80 / −1.60
points, lower bounds −3.20 / −2.87), so it remains configured only as the maximum-speed option.

A **quality option** is configured too: `…-gu128safe13-down6.cbin`, the recommended artifact with W6 down projections.
It is level with or above shipped on every gate (GSM8K +1.0 points, source perplexity −0.06%) and decodes at
341.6 tok/s: 6% slower than the recommended artifact, 12% faster than shipped ([quality audit §5](reports/CLAUDE_QUALITY_AUDIT.md)).

Under the project's inference-only, defined-order constraints, 400 tok/s short-context decode has no surviving measured
candidate and 500 tok/s is closed for the tested representations; see [Limits](#limits-and-research-summary).

## Coding agent: KAT-Coder-V2.5

Beyond the dense engine, Carthage gained a native path for a **coding agent**: KAT-Coder-V2.5-Dev, a `qwen3_5_moe`
256-expert mixture-of-experts (Gated DeltaNet + gated attention, head_dim 256), served at a **32,768-token** window
with group-64 weights and CPU-resident experts (AVX2). It is driven end-to-end by the agent harness and scored by
E2E-2's hidden tests — the same way a plain agent run is. All numbers measured on the GTX 1650; raw rows in
`research/n5/results/n35/stage7/` (commits `883aec73`, `f8cc64f7`).

| Area | Native Carthage | llama.cpp (same GPU, same tasks) |
| --- | --- | --- |
| Decode throughput | **32.5 / 32.3 tok/s** | 18.3 tok/s (**~1.8× slower**) |
| Peak VRAM @ 32,768 ctx | **3,588 MiB** (under the 3,600 cap, on 4 GB) | 3,136 MiB |
| E2E-2 tasks solved | **20 / 32** (both runs, deterministic) | **26 / 32** (band 23.6 ± 1.6, 8 rows) |
| Thinking | off | off |
| First request vs reference | byte-identical on 32 / 32 | — |

**Read this honestly:** the engine runs the agent **faster and inside the 4 GB budget**, but its current **task score
(20/32) trails llama.cpp (26/32)**. The deficit is behavioural — repeated identical tool calls and loops causing 5–6
timeouts — not a numerics or infrastructure failure, and only two native rows exist (the project's rule wants ≥3 per
side before a firm ranking, so the ranking is provisional). Closing that gap via server-side recovery, loop-breaking
and requirement-list experiments is the current frontier; one such experiment (the server's own requirement list)
raised the dev score to 25/32 but **did not carry to the held-out set (7/34)**, and was recorded as "no gain" by its
pre-registered rule. The full story is in [docs/OVERVIEW.md](docs/OVERVIEW.md).

## Quick start

Requirements: CUDA 13.2, a C++17 compiler, OpenMP, an x86 CPU with AVX2/FMA/F16C (used by the optional CPU expert
path), Python 3.12 for the tools.

```bash
make -j4 native CUDA_ARCH=sm_75     # build/carthage-native, build/libcarthage_dense.so, build/cudaprops
make test CUDA_ARCH=sm_75           # make lint, then native defined-order reference binaries + selected Python suites
make lint                           # static analysis only (no GPU)
python3 -m pytest -q                # full Python suite (GPU tests take tools/measuring_lock.py themselves)
ln -sf ../../scripts/pre-commit .git/hooks/pre-commit   # fast tests + static analysis before each commit
```

Static analysis (`make lint`, ~4 min, most of it clang-tidy on torch's headers; the pre-commit hook runs the parts the staged files touch) needs ruff, pyright,
clang-tidy, cppcheck, [Bear](https://github.com/rizsotto/Bear) and the GCC ASan / UBSan runtimes
(`libasan`, `libubsan`):

- Python (`runtime/ tools/ tests/ bench/ scripts/ w3c/`; not `research/`): `ruff check` with pyflakes, bugbear and
  pylint errors (`ruff.toml`), and pyright in basic mode (`pyrightconfig.json`; any error or warning fails). Both
  are at zero; a suppression needs the verified reason on its line.
- C++: every host and nvcc compile has `-Wall -Wextra -Wshadow=local` as errors; clang-tidy (`clang-analyzer-*`,
  `bugprone-*`; `.clang-tidy`) and cppcheck on the host C++ through a `compile_commands.json` that Bear records
  from host-only compiles; `test_sampling` and `test_json` rebuilt and run under ASan + UBSan.

The CUDA architecture is auto-detected when exactly one GPU is installed; `CUDA_ARCH` overrides it.

Interactive use and Python:

```bash
./tools/chat.py                     # the recommended artifact with its measured launch flags
```

```python
from runtime.native_dense import NativeDense

engine = NativeDense("models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin", max_len=4096)
n, stats = engine.stream([1, 2, 3], max_new=128, on_token=lambda t: print(t) or True)
engine.close()
```

`NativeDense` applies the measured launch flags of a known artifact before it creates the engine; caller-set
`CARTHAGE_*` variables win, so A/B tests stay explicit. Greedy streams take the token from an on-GPU argmax;
`temperature > 0` samples on the host with nucleus (`top_p`) sampling and a seed.

Benchmarking (each driver re-executes itself under the GPU lock and records the effective flags, binary/model hashes
and per-process GPU telemetry):

```bash
# decode at a real starting context, paired and thermally interleaved
python3 tools/bench_models.py MODEL_A.cbin MODEL_B.cbin --mode decodebench --prompt 128 --tokens 256 --runs 5 \
  --out reports/performance/my_run.json
# prompt processing / TTFT, paired across flag variants
python3 tools/bench_prefill.py MODEL.cbin --variant pa1:CARTHAGE_PA2=0 --variant pa2:CARTHAGE_PA2=1 \
  --out reports/performance/my_prefill.json
```

Serving (OpenAI-compatible, no Python at serving time; `build/carthage-server`, built by `make native`):

```bash
./build/carthage-server --model-dir models/hf/Qwen3-0.6B --cbin MODEL.cbin --insecure-local --port 8000
# 7B on GPU + CPU with continuous batching, from a measured plan validated at launch (research/x5/PLAN.md):
python3 tools/serve_plan.py --cbin models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin --preset general -o plan.json
./build/carthage-server --model-dir models/hf/Qwen2.5-1.5B-Instruct --cbin models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin \
  --bpts --plan plan.json --insecure-local --port 8000
```

The server enforces a device-wide VRAM cap and refuses to start without one: `--vram-cap-mib N`, else
`VRAM_KILL_MB`, else the matching `tools/hardware_profiles/*.v2.json` (3,400 MiB on the reference GTX 1650, which leaves
200 MiB to other GPU processes below its watchdog line). On another GPU pass `--vram-cap-mib N`, or `0` to serve
without a cap. It prints one `carthage-server: startup {json}` line with the decision and the measured allocation.

A bare `./build/carthage-native …` call does **not** apply the artifact's measured flags; export them yourself
(below) or use the Python drivers. Run `./build/carthage-native` without arguments for every CLI mode.

## How the engine works

### One forward pass

`Engine::forward` ([native/engine_forward.cu](native/engine_forward.cu)) runs S rows (tokens of one or more
slots) through the model:

1. **Embedding** gather from the W8 table (dequantized to FP16); tied models reuse it as the head.
2. Per layer:
   - RMSNorm fused with activation quantization (INT8 codes, per-64 FP32 scales and code sums);
     Hadamard-rotated models rotate inside the same launch;
   - **Q/K/V** in one launch (`TRI1/TRI2`, a W4 or W8 V), else a Q/K pair plus V;
   - per-head q/k norm (Qwen3) fused with **RoPE and the KV-cache write**; with `CARTHAGE_TRW1=1` a one-row pass
     runs that writer inside the Q/K/V launch, per head, as soon as the head's columns are done;
   - **attention**, chosen by pass shape:
     - one row: a per-row decode kernel fused with the O projection's quantizer, split across 2 blocks per head
       from position 1,024 (`AS1`);
     - more than 16 rows of one prompt: the tiled causal prefill kernel (`PA2`);
     - otherwise the per-row kernel;
   - **O projection** → residual add → post-attention RMSNorm → quantization (fused into the O GEMV with
     `CARTHAGE_O_RESFUSE=1`);
   - **gate + up** in one launch with SiLU·up and its quantization (`CARTHAGE_PAIR_SILUFUSE=1` for one row);
   - **down projection** → residual add → the next layer's RMSNorm + quantization (fused with
     `CARTHAGE_D_RESFUSE=1`).
3. Final RMSNorm + quantization → **vocabulary head**. With `CARTHAGE_HEAD_ARGMAX=1` a one-row pass fuses the
   argmax into the head GEMV (W4 or W8), so greedy decode copies 4 bytes back instead of the logits.

Every decode fusion and AS1 is **defined-order exact**: it produces the same bytes as the sequence it replaces, and the
native reference tests check this case by case. PA2 is the one deliberate exception: it is a tier-2 numerical change
with its own quality gate (see [Prompt processing](#prompt-processing-and-time-to-first-token)).

### Kernel selection

| Rows in the pass | Projection kernel | Attention | Execution |
| --- | --- | --- | --- |
| 1 | `qgemv2` split-K GEMV, fused tri/pair/residual/head variants | per-row decode kernel; AS1 split at position ≥ 1,024 | captured CUDA graph |
| 2–8 | `qgemv2` multi-row GEMV | per-row kernel | captured CUDA graph per row count (speculative verify) |
| 9–16 | `qgemv2` multi-row GEMV | per-row kernel | eager |
| > 16 | `qgemm2` tiled GEMM | `PA2` tiled causal attention (PA1 / per-row kernel for sliding-window layers or other head sizes) | eager (prefill) |

GEMV and GEMM accumulate in different orders, so a 16-row chunk and a 512-row chunk are not bit-identical; each is
deterministic. Prefill processes prompts in 512-row chunks. Only the final chunk projects the vocabulary, and only its
last row.

### Memory and state

- One device arena holds every weight tensor (256-byte aligned), copied once at load from the memory-mapped `.cbin`.
- The KV cache is FP16, per layer `[slots, kv_heads, max_len, head_dim]`, in the permuted `KV1` row layout (each
  lane's dims contiguous). An INT8 cache (`CARTHAGE_KV8=1`, one scale per 32 values, read by the tiled DT1 decode
  kernel) decodes 27% faster and uses 18% less VRAM at a 4K context, but it costs 3.4 GSM8K points, so it stays an
  opt-in candidate ([decode profile §4](reports/CLAUDE_DECODE_PROFILE.md)). Rounding K or V alone costs nothing
  (§4.5): `CARTHAGE_KV8V=1` keeps K in FP16 and stores only V as INT8. It passes every quality gate, including GSM8K
  (+1.0), and decodes ×1.05 / ×1.14 at 2K / 4K with 9% less VRAM at 4K; ×1.00 at 1K and ×0.98 at 128 (§4.6–4.7,
  §4.10). In batched serving (4 users) both INT8 caches now run level with FP16 (§4.11). The Qwen3-0.6B artifacts'
  configuration (the recommended artifact only, whose gates include KV8V) sets `CARTHAGE_KV8V=auto`: an engine created with `max_len` ≥ 2,048 uses KV8V, a shorter one FP16;
  the engine logs its choice (§4.14).
  MLA models keep one latent cache per layer.
- Activation buffers are planned statically from `max_rows` and the model's widest projection. Nothing is allocated
  per token on the decode path; the sampler and logits buffers are reused.
- Token ids, slots and positions reach the kernels through device buffers (one H2D copy per pass), so one captured
  graph serves every position. The one-row decode graph is captured when the C ABI creates the engine.

### Supported models and formats

The loader accepts these Hugging Face architectures (converted with [tools/convert.py](tools/convert.py)): Qwen2,
Qwen3, Llama, Mistral, Gemma 2, Gemma 3 (text), Phi-3, Granite, OLMo 2, MiniCPM3 and DeepSeek-V2 (MLA attention).
MoE variants — Qwen2-MoE, Qwen3-MoE, OLMoE, Mixtral — run with routed experts either in VRAM (grouped W4 kernels) or
on the CPU (AVX2/OpenMP kernels, `CARTHAGE_EXPERT_GPU_MB` sets the VRAM budget).

Supported head dimensions are 32, 64, 96, 128, 160, 192 and 256. Linear weights are W4, W5, W6 or W8 with group
sizes that are multiples of 64; MoE experts must be W4. Malformed files are rejected at load: shapes, offsets,
alignment, integer ranges and required tensors are all checked.

Coverage differs by family:
- Qwen3-0.6B, Qwen2.5-1.5B and Qwen2.5-3B run here as real checkpoints with measured performance.
- Every other family above is verified bit-exact against the Python reference engine only on tiny random-weight
  checkpoints ([tests/test_native_mla.py](tests/test_native_mla.py),
  [tests/test_native_moe.py](tests/test_native_moe.py): MoE with GPU and CPU experts). Real-checkpoint quality and
  speed for them are unmeasured.

W3 formats exist only as research code (they did not meet W4 quality).

## Launch flags

A `.cbin` stores weights, not launch policy. Flags are read once when an engine is constructed; on/off flags accept
only `0` or `1`, and any other value is an error. The full generated list of every variable read, with its class,
default and source location, is [docs/KNOBS.md](docs/KNOBS.md). `tests/test_knobs.py` fails if a variable is read
without being registered there.

| Flag | Default | Role |
| --- | --- | --- |
| `CARTHAGE_PAIR_SILUFUSE`, `CARTHAGE_O_RESFUSE`, `CARTHAGE_D_RESFUSE`, `CARTHAGE_HEAD_ARGMAX`, `CARTHAGE_TRW1` | 0 | opt-in exact fusions; the Qwen3-0.6B artifacts' measured configuration sets all five |
| `CARTHAGE_PA2` | 1 | tiled prefill attention; `0` = PA1 |
| `CARTHAGE_AS1` | 1 | split long-context decode attention; `0` disables |
| `CARTHAGE_FUSE_NQ`, `CARTHAGE_NQ1`, `CARTHAGE_NQ_ILV`, `CARTHAGE_ATT_QFUSE`, `CARTHAGE_KV1`, `CARTHAGE_PA1`, `CARTHAGE_TRI1`, `CARTHAGE_QGEMM2`, `CARTHAGE_GEMV_NC1`, `CARTHAGE_PREFILL_SKIP_INTERMEDIATE_HEAD` | 1 | exact production kernels; `0` disables one for A/B attribution |
| `CARTHAGE_KV8` | 0 | INT8 KV cache + DT1 decode attention: ×1.12 / ×1.27 decode at 2K / 4K, ×0.98 at 128; fails the GSM8K gate (candidate) |
| `CARTHAGE_KV8V` | 0 | INT8 V only, FP16 K: passes all quality gates; ×1.05 / ×1.14 decode at 2K / 4K, ×0.98–1.00 at 128–1K. `auto` (set by the Qwen3-0.6B configuration) = KV8V when `max_len` ≥ 2,048 |
| `CARTHAGE_O19`, `CARTHAGE_O20` | 0 | research paths (not byte-identical) |
| `CARTHAGE_EXPERT_GPU_MB`, `CARTHAGE_HG1`, `CARTHAGE_NE1`, `CARTHAGE_MOE_*` | model-dependent | MoE placement and scheduling |
| `CARTHAGE_STAGE_DEBUG`, `CARTHAGE_QUANT_DUMP`, `CARTHAGE_GATE_DIGEST` | off | forensic tracing; disables graphs; never for timing |

[runtime/production_config.py](runtime/production_config.py) holds the measured configurations, keyed by the
artifact's header SHA-256 and the GPU they were measured on: a renamed copy keeps its flags, and another GPU does not
get them. The Qwen3-0.6B configuration (the recommended artifact adds `CARTHAGE_KV8V=auto`):

```bash
export CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_O_RESFUSE=1 CARTHAGE_D_RESFUSE=1 CARTHAGE_HEAD_ARGMAX=1 CARTHAGE_TRW1=1
```

Every fusion accepts any supported shape: the head works with W4 or W8, and the fused residual with hidden sizes up to
4,096 and W4 or W8. Fusions are still chosen per model by measurement. On Qwen2.5-1.5B and 3B none clears the +1%
paired gate (pair+SiLU measured −0.8% to −0.9%), so those artifacts run the defaults
([decode profile](reports/CLAUDE_DECODE_PROFILE.md)). An enabled fusion that cannot serve a shape prints a one-time
notice.

## Performance

### Decode

Paired, interleaved `decodebench` runs of the current build (shipped vs recommended artifact, same flags):

| Starting context | Shipped | Recommended | Speedup | Recommended median / p95 latency |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 305.0 tok/s | **357.4 tok/s** | +17.2% | — |
| 1,024 | 259.8 tok/s | **297.9 tok/s** | +14.6% | 3.354 / 3.384 ms |
| 4,096 | 163.6 tok/s | **177.0 tok/s** | +8.2% | 5.652 / 5.731 ms |

At short context decode is memory-bound. The vocabulary head runs at ~95–97% of DRAM bandwidth; the fused W4 residual
O/down projections, the main limiter, run at ~62–69%. Graph gaps are 4.5% of the timeline
([weighted NCU/Nsys audit](reports/DENSE_WEIGHTED_NCU_400.md)).

At long context attention dominates. AS1 (exact split) adds ×1.015 / ×1.029 / ×1.043 at context 1K / 2K / 4K, and in
isolation it then reads the FP16 cache at about 85% of DRAM bandwidth, so the remaining lever is fewer bytes. The INT8
cache with the tiled DT1 kernel provides that (4K: 219.5 vs 177.6 tok/s), but it fails the GSM8K gate and is opt-in
([decode profile](reports/CLAUDE_DECODE_PROFILE.md)).

### Prompt processing and time to first token

PA2 ([kernels/carthage_prefill_flash.cu](kernels/carthage_prefill_flash.cu)) computes causal attention as tiled matrix
products on the FP32 CUDA cores, one block per KV head serving all its query heads, with the online softmax applied
once per 64-key tile. It replaced PA1, which was 85% of a 4K-token prefill. Paired A/B with the same artifact:

| Prompt tokens | PA1 | PA2 | Speedup |
| ---: | ---: | ---: | ---: |
| 128 | 35.8 ms | 31.4 ms | ×1.14 |
| 512 | 167.1 ms | 114.0 ms | ×1.46 |
| 1,024 | 462.8 ms | 262.6 ms | ×1.75 |
| 2,048 | 1,441.4 ms | 667.7 ms | ×2.15 |
| 4,096 | 4,946.0 ms | 1,900.5 ms | ×2.60 |

PA2 is a tier-2 change. Its error against an FP64 reference equals PA1's, it is deterministic, and a row's output does
not depend on how the prompt is chunked (prompt reuse stays exact). Its quality deltas vs PA1 are +0.0006 / +0.0029
NLL and −0.20 / −0.33 task points, inside every gate ([prefill report](reports/CLAUDE_PREFILL_TTFT_PROFILE.md)). TTFT
here is GPU prefill plus logits transfer; it excludes tokenization and model load. PA2b (a register prefetch of the
next K/V tile, byte-identical) then cut prefill time by 1.0 / 1.7 / 2.7 / 3.9% at 512 / 1K / 2K / 4K tokens.

### Larger models

Measured batch-one decode with the standalone binary (before this round's engine changes):

| Model artifact | Context | tok/s | Peak VRAM | Quality status |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5-1.5B W4/W8 (historical served layout) | 128 / 1,024 | 137.07 / 128.96 | 1,248 / 1,278 MiB | not re-evaluated here |
| Qwen2.5-3B W4/W8 RTN | 128 / 1,024 | 84.71 / 78.94 | 1,948 / 1,986 MiB | RTN, not quality-validated |

Calibrated W4-head variants measured +26.6% (1.5B) and +6.2% (3B) but have no locally reproduced quality gate, so they
are not presented as production artifacts ([borrowing audit](reports/OLD_ENGINE_BORROW_AUDIT.md)).

## Quality

The recommended artifact vs the shipped `qwen3-0.6b-gptq-had-v8.cbin`; every gate is judged on the paired bootstrap
95% CI where one exists:

| Gate | Limit | Recommended (`gu128safe13`) | Max-speed (`gu128all`) |
| --- | --- | --- | --- |
| WikiText-2 perplexity (128 × 128 tokens) | ≤ +2% | **+1.008%** | +1.571% |
| Source/code perplexity (32 × 128 tokens) | ≤ +3% | **+1.766%** | +2.161% |
| Task suite: ARC-Easy, HellaSwag, LAMBADA (500 each per set) | CI ≥ −2 points | **−0.53 [−1.73, +0.67] / −0.07 [−1.27, +1.13]** | −1.80 [−3.20, −0.33] / −1.60 [−2.87, −0.27]: **fail** |
| LM NLL, 120 document-contained windows per set | CI ≤ +0.05 nats | +0.022 / +0.017 | +0.032 / +0.026 |
| GSM8K, 4-shot generation (500-item set C) | ≥ −3 points | −0.6 [−4.2, +3.0] | −1.4 [−5.6, +2.6] |
| Peak VRAM (context 128) | < 3,400 MiB | 638 MiB | 634 MiB |

An ablation of the recipe chain shows where the loss comes from: the W4 V projections are nearly free, and
group-128 gate/up in all 28 layers costs about 1.4 task points (ARC-Easy about 4) for +0.6% speed
([quality audit](reports/CLAUDE_QUALITY_AUDIT.md)). Calibration uses WikiText-2 *train*. Evaluation uses the test
split, the repository's own source code, pinned task data ([tools/fetch_task_data.py](tools/fetch_task_data.py)) and
pinned GSM8K items ([tools/gsm8k_eval.py](tools/gsm8k_eval.py)).

```bash
python3 tools/fetch_task_data.py && python3 tools/quality.py items qwen3 --task-data data/tasks
python3 tools/quality.py run shipped models/cbin/qwen3-0.6b-gptq-had-v8.cbin A
python3 tools/quality.py run cand models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin A
python3 tools/quality.py delta shipped cand A --samples 4000
python3 tools/gsm8k_eval.py build-ext && python3 tools/gsm8k_eval.py run cand <cbin> C
```

## Reproducing the artifacts

Each artifact written by [tools/make_hb_cbin.py](tools/make_hb_cbin.py) records its base, recipe and input files in
its header (`recipe_5_2d`). Rebuilding the last two steps from the files here reproduces both Qwen3-0.6B artifacts
**byte for byte**.

| Step | Base → output | Calibration (recorded command in `reports/artifacts/`) |
| --- | --- | --- |
| 0 | `qwen3-0.6b-gptq-had-v8-head4.cbin` (GPTQ + Hadamard body, W8 V/head layout) | built in the historical Carthage tree (see [PROVENANCE.md](PROVENANCE.md)) |
| 1 | → `qwen3-0.6b-head-w4g256-prod-gptq.cbin`: W4 group-256 head | `tools/calibrate_gptq_w4_head.py` on native activation dumps (`head_w4g256_prod_gptq.json`) |
| 2 | → `qwen3-0.6b-head-w4g256-v4wide13.cbin`: W4 V in layers 1, 2, 4, 5, 8, 10, 12, 13, 14, 21, 22, 25, 26 | `tools/calibrate_gptq_w4_vproj.py --layers all --mse` (`vproj_w4g64_prod_gptq_all_mse.json`) |
| 3a | → `…-v4wide13-gu128safe13.cbin` (**recommended**): W4 g128 gate/up in layers 2, 3, 5, 6, 7, 12, 15, 19–23, 25 | `tools/calibrate_gptq_w4_mlp.py --group 128 --mse` (`mlp_w4g128_prod_gptq_all_mse.json`) |
| 3b | → `…-v4wide13-gu128all.cbin` (max speed): W4 g128 gate/up in all layers | same calibration file |
| 4 | 3a → `…-gu128safe13-down6.cbin` (quality option): W6 GPTQ down projections | `tools/calibrate_gptq_w4_mlp.py --bits 6 --group 64 --projections down --mse` ([command](reports/CLAUDE_QUALITY_AUDIT.md)) |

```bash
python3 tools/make_hb_cbin.py models/cbin/qwen3-0.6b-gptq-had-v8-head4.cbin models/cbin/qwen3-0.6b-head-w4g256-prod-gptq.cbin \
  --recipe '{"*": "keep", "head": "hg"}' --files hg=models/gptq/qwen3-0.6b-head-w4g256-prod-gptq.safetensors
python3 tools/make_hb_cbin.py models/cbin/qwen3-0.6b-head-w4g256-prod-gptq.cbin models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin \
  --recipe '{"1.v":"vexact","2.v":"vexact","4.v":"vexact","5.v":"vexact","8.v":"vexact","10.v":"vexact","12.v":"vexact","13.v":"vexact","14.v":"vexact","21.v":"vexact","22.v":"vexact","25.v":"vexact","26.v":"vexact"}' \
  --files vexact=models/gptq/qwen3-0.6b-vproj-w4g64-prod-gptq-all-mse.safetensors
# 3a (recommended); 3b uses --recipe '{"gate": "mlp", "up": "mlp"}'
python3 tools/make_hb_cbin.py models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin \
  --recipe '{"2.gate":"mlp","2.up":"mlp","3.gate":"mlp","3.up":"mlp","5.gate":"mlp","5.up":"mlp","6.gate":"mlp","6.up":"mlp","7.gate":"mlp","7.up":"mlp","12.gate":"mlp","12.up":"mlp","15.gate":"mlp","15.up":"mlp","19.gate":"mlp","19.up":"mlp","20.gate":"mlp","20.up":"mlp","21.gate":"mlp","21.up":"mlp","22.gate":"mlp","22.up":"mlp","23.gate":"mlp","23.up":"mlp","25.gate":"mlp","25.up":"mlp"}' \
  --files mlp=models/gptq/qwen3-0.6b-mlp-w4g128-prod-gptq-all-mse.safetensors
```

The calibrators reproduce the engine's real numerical boundary: native RMSNorm, Hadamard rounding, INT8 codes, FP32
scales and per-64 sums.

### Converting another model

```bash
python3 -m pip install -r requirements.txt
make python-ext CUDA_ARCH=sm_75                       # the converter's packing extension
python3 tools/convert.py Qwen/Qwen3-0.6B models/qwen3-0.6b-w4.cbin --bits 4 --group 64 --head-bits 8 --max-len 4096
python3 scripts/gptq_dense.py Qwen/Qwen3-0.6B --group 64     # optional GPTQ weights for the body
python3 tools/convert.py Qwen/Qwen3-0.6B models/qwen3-0.6b-gptq-w4.cbin --bits 4 --group 64 --head-bits 8 \
  --prequant models/gptq/Qwen3-0.6B-w4g64.safetensors
```

Checkpoints are resolved from `models/<name>`, `models/hf/<name>` or the local Hugging Face cache. A converted model
needs its own quality evaluation and its own measured flag choice. The file format is described in
[docs/NATIVE_RUNTIME.md](docs/NATIVE_RUNTIME.md).

## Correctness and debugging

- **Defined-order references** (`make test`):
  - W4/W8 GEMV for 1–16 rows, groups 64–1024, with/without offsets and bias (0/608 mismatches);
  - W5/W6 (0/1,352);
  - every fusion against the sequence it replaces, including the head argmax (W4/W8, 0/30) and the fused residual
    (hidden 1,024 / 1,536 / 2,048, W4/W8, 0/900);
  - AS1 vs the production decode kernel (0/384, with graph replay);
  - KV1 layout; norm/quantization;
  - PA2 vs an FP64 reference (same error as PA1);
  - the KV8 / KV8V writer and readers (0/144), DT1 against an FP64 reference in all three cache modes (0/2,688);
  - TRW1 (Q/K/V + cache writer) against TRI1 + the separate writer in all three cache modes (0/1,080).
- **Model-level**: bit-exact against the Python reference engine on tiny Llama/MLA/MoE checkpoints (MoE with GPU and
  CPU experts); greedy streaming through the C ABI against the certified session path on a 1.5B checkpoint;
  prompt-reuse exactness; eager versus graph decode.
- **Compute Sanitizer** on the recommended fused configuration with PA2 and AS1 active (600- and 1,100-token
  contexts): memcheck, initcheck and synccheck report 0 errors; racecheck reports 0 hazards. The inter-block ticket
  protocols live in global memory, which racecheck does not check; they are argued valid under the PTX memory model in
  [the audit](reports/CLAUDE_FULL_REPO_AUDIT.md).
- **Python suite**: 1,216 passed, 6 skipped by design (2026-11-03, `tools/run_suite.py`, one run on the exact
  committed tree; the 2 VRAM-pressure tests are opt-in, `CARTHAGE_TEST_VRAM_PRESSURE=1`).

Forensic tracing records every FP16 stage (hash, finite counts, statistics) and every quantized activation (codes,
scales, sums), and compares two runs:

```bash
make debug CUDA_ARCH=sm_75
CUDA_LAUNCH_BLOCKING=1 CARTHAGE_STAGE_DEBUG=reports/debug/trace1.jsonl \
  ./build/carthage-native-debug dump model.cbin reports/debug/dump1.bin 1,2,3,4
python3 tools/analyze_stage_trace.py reports/debug/trace1.jsonl --compare reports/debug/trace2.jsonl
```

Profiling uses wrappers that apply the measured flags and write a sidecar with hashes, context, iterations and the
exact command:

```bash
python3 tools/profile_decode.py MODEL.cbin --tool nsys --mode decodeprof --context 128 --iterations 16 --name audit/ctx128
python3 tools/profile_decode.py MODEL.cbin --tool ncu --mode decodeprof --context 128 --iterations 2 \
  --kernel 'regex:qgemv2_resnorm.*' --launch-count 1 --set detailed --name audit/residual
python3 tools/analyze_dense_ncu.py --ncu profiles/audit/residual.details.csv --nsys profiles/audit/ctx128.kernels.csv \
  --wall-log profiles/audit/ctx128.log --out reports/performance/weighted.json
```

Tracing and dumps synchronize after every stage; never use them for timing. Use NCU for utilization and stall
reasons, not for durations.

## Limits and research summary

- **Short-context decode is close to its bandwidth floor.** The 329.8 MB of executed linear bytes per token take
  1.718 ms at the nominal bus rate, against 2.80 ms measured. Every bounded attempt on the residual kernels (the
  remaining lever) failed its gate, and so did every sub-4-bit representation and every exact zero-weight
  speculation source tried.
- **Long-context decode**: on the FP16 cache, AS1 is near the bandwidth floor. The tiled DT1 kernel makes an INT8
  cache fast (+23% at 4K) and passes the NLL, task, perplexity and new long-context gates
  ([tools/longctx_gate.py](tools/longctx_gate.py)), but loses 3.4 GSM8K points. Next: FP16 K with INT8 V, or FP16
  attention-sink positions.
- **Prefill attention** is ~60% of a 4K-token prefill. PA2 runs one block per SM; PA2b now overlaps its tile loads.
- **Quality**: W6 down projections are the measured quality option. W5 down failed the task gate, and a W6 head
  improved perplexity but not tasks or GSM8K.

Every rejected candidate, with numbers and raw evidence, is in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) and the
2026-10 audit reports:

- [full audit and fixes](reports/CLAUDE_FULL_REPO_AUDIT.md)
- [prefill](reports/CLAUDE_PREFILL_TTFT_PROFILE.md)
- [decode](reports/CLAUDE_DECODE_PROFILE.md)
- [quality](reports/CLAUDE_QUALITY_AUDIT.md)

The scope contract (no training, fine-tuning, distillation or learned proposers; post-training quantization allowed)
is [docs/INFERENCE_ONLY_SCOPE.md](docs/INFERENCE_ONLY_SCOPE.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `native/` | engine (load, forward, MoE), C ABI (`capi_dense.cpp`), CLI (`carthage_native.cpp`), sampler, reference tests |
| `kernels/` | CUDA kernels: quantized linear (`carthage_qlinear*.cu`), attention, prefill attention (`carthage_prefill_flash.cu`), INT8 KV (`carthage_kv8.cu`), norm, MoE, MLA, CPU experts |
| `runtime/` | Python wrapper (`native_dense.py`), measured launch configurations, Python reference engine (oracle) |
| `tools/` | converter, calibrators, artifact builder, benchmarks, profilers/analyzers, quality evaluation, knob registry |
| `tests/` | pytest suites (tool unit tests, native/C ABI integration, bit-exactness) |
| `reports/` | decision reports with raw benchmark, profiler, sanitizer and quality evidence |
| `bench/`, `research/`, `w3c/` | probes and research code (W3, vector PTQ, speculation screens); not on the production path |
| `docs/` | runtime/format notes, knob list, hardware tuning, scope contract, research log |
| `models/`, `data/` | local checkpoints, artifacts and datasets (git-ignored; see manifests) |

All build and runtime source is local; [tests/test_standalone.py](tests/test_standalone.py) rejects any import or
build input from the historical source tree. [PROVENANCE.md](PROVENANCE.md) records where the code came from,
including the pieces copied later.
