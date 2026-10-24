# Carthage Dense W4A8 — standalone

Carthage is a native CUDA inference engine for decoder-only transformers, tuned for one GPU class: the
NVIDIA GTX 1650 (TU117, SM 7.5, 4 GB, no Tensor Cores). Weights are stored per tensor as W4 or W8 (W5/W6
supported). Activations are quantized to INT8 with **one FP32 scale per 64-element chunk** (plus per-chunk code
sums for asymmetric weights), and every projection is an integer DP4A dot product. Decode runs as captured CUDA
graphs; prompt processing runs in eager chunks. There is no PyTorch at run time: a native executable, a C ABI
library and a small Python ctypes wrapper.

The repository also contains the research that produced the current Qwen3-0.6B artifact, including many rejected
experiments. That history is in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md); this README documents the engine.

## Status at a glance

Accepted artifact: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`
(SHA-256 `cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34`), run with the accepted launch flags
([below](#launch-flags)). All numbers are measured on the GTX 1650 unless labelled otherwise.

| Area | Result | How it was measured |
| --- | --- | --- |
| Decode, short context | **359.6 tok/s** (2.781 ms/token) vs 304.1 tok/s shipped (+18.25%) | 11 interleaved process pairs, `bench_models.py` legacy `bench` mode: 512 tokens decoded from a 1-token prompt, best of 3 per process, median over processes ([report](reports/W4_GROUP128_BODY_REPORT.md)) |
| Decode at real context | 365.09 / 293.68 / 170.89 tok/s at context 128 / 1,024 / 4,096 | `decodebench`: teacher-forced decode after a real prefill |
| Prompt processing | 3,572 tok/s at 128 tokens, 3,096 at 512, 2,231 at 1,024, 1,430 at 2,048, **833 at 4,096** (TTFT 36 ms … 4.92 s) | `prefillprof`, 512-row chunks, 3 processes × 5 reps ([raw](reports/performance/prefill_ttft_accepted_20261025.json)) |
| Peak VRAM | 690 MiB | same paired benchmark |
| Quality, perplexity | WikiText-2 +1.544%, source/code +2.238% vs shipped (gates: +2% / +3%) | native `llscore`, 16K / 4K tokens |
| Quality, task suite | −1.33 points on both held-out sets (gate: ≥ −2); 95% CI lower bounds −2.73 / −2.53; ARC-Easy −2.6 / −4.4 | 500 ARC-Easy + 500 HellaSwag + 500 LAMBADA items per set ([audit](reports/CLAUDE_FULL_REPO_AUDIT.md)) |

Read the decode headline with its method: it is a short-context number. Prefill throughput falls steeply with
prompt length (4,096 tokens take 10.7× the time of 1,024), so long prompts are dominated by prefill attention. The
task-suite result is inside the gate on the point estimate but **not confirmed at 95% confidence**.

Under the project's inference-only, defined-order constraints, 400 tok/s decode has no surviving measured
candidate and 500 tok/s is closed for the tested representations; the evidence is summarized in
[Limits](#limits-and-research-summary).

## Quick start

Requirements: CUDA 13.2, a C++17 compiler, OpenMP, an x86 CPU with AVX2/FMA/F16C (used by the optional CPU expert
path), Python 3.12 for the tools.

```bash
make -j4 native CUDA_ARCH=sm_75     # build/carthage-native, build/libcarthage_dense.so, build/cudaprops
make test CUDA_ARCH=sm_75           # native defined-order reference binaries + selected Python suites
python3 -m pytest -q                # full Python suite (GPU tests run under tools/measuring_lock.py)
```

The CUDA architecture is auto-detected when exactly one GPU is installed; `CUDA_ARCH` overrides it.

Interactive use and Python:

```bash
./tools/chat.py                     # applies the accepted flags for the accepted artifact
```

```python
from runtime.native_dense import NativeDense

engine = NativeDense("models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin", max_len=4096)
n, stats = engine.stream([1, 2, 3], max_new=128, on_token=lambda t: print(t) or True)
engine.close()
```

`NativeDense` applies the accepted launch flags of a known artifact before it creates the engine; caller-set
`CARTHAGE_*` variables win, so A/B tests stay explicit. Greedy streams return the token from an on-GPU argmax;
`temperature > 0` samples on the host with nucleus (`top_p`) sampling and a seed.

Benchmarking (each driver re-executes itself under the GPU lock and records the effective flags, binary/model
hashes and per-process GPU telemetry):

```bash
# decode at a real starting context, paired and thermally interleaved
python3 tools/bench_models.py models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --mode decodebench --prompt 128 --tokens 256 --runs 7 --out reports/performance/my_run.json

# prompt processing / TTFT
./build/carthage-native prefillprof models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin 128,512,1024 5
```

A bare `./build/carthage-native …` call does **not** apply the accepted flags; export them yourself (below) or use
the Python drivers. Run `./build/carthage-native` without arguments for every CLI mode.

## How the engine works

### One forward pass

`Engine::forward` ([native/engine_forward.cu](native/engine_forward.cu)) runs S rows (tokens of one or more
slots) through the model:

1. **Embedding** gather from the W8 table (dequantized to FP16); tied models reuse it as the head.
2. Per layer:
   - RMSNorm fused with activation quantization (INT8 codes, per-64 FP32 scales and code sums);
     Hadamard-rotated models rotate inside the same launch;
   - **Q/K/V** in one launch (`TRI1/TRI2`, a W4 or W8 V), else a Q/K pair plus V;
   - per-head q/k norm (Qwen3) fused with **RoPE and the KV-cache write**;
   - **attention**: a per-row decode kernel (one row) fused with the O-projection's quantizer, or a tiled causal
     prefill kernel (`PA1`) for more than 16 rows;
   - **O projection** → residual add → post-attention RMSNorm → quantization (fused into the O GEMV with
     `CARTHAGE_O_RESFUSE=1`);
   - **gate + up** in one launch with SiLU·up and its quantization (`CARTHAGE_PAIR_SILUFUSE=1` for one row);
   - **down projection** → residual add → the next layer's RMSNorm + quantization (fused with
     `CARTHAGE_D_RESFUSE=1`).
3. Final RMSNorm + quantization → **vocabulary head**. With `CARTHAGE_HEAD_ARGMAX=1` a one-row pass fuses the
   argmax into the W4 head GEMV, so greedy decode copies 4 bytes back instead of the logits.

All of these fusions are **defined-order exact**: each fused kernel produces the same bytes as the unfused
sequence it replaces, which the native reference tests check case by case.

### Kernel selection

| Rows in the pass | Projection kernel | Attention | Execution |
| --- | --- | --- | --- |
| 1–8 | `qgemv2` split-K GEMV (fused tri/pair/residual/head variants at 1 row) | per-row decode kernel | captured CUDA graph per row count (decode, speculative verify) |
| 9–16 | `qgemv2` multi-row GEMV | per-row kernel | eager |
| > 16 | `qgemm2` tiled GEMM | `PA1` tiled causal attention (per-row kernel for sliding-window layers) | eager (prefill) |

GEMV and GEMM accumulate in different orders, so a 16-row chunk and a 512-row chunk are not bit-identical; each is
deterministic. Prefill processes prompts in 512-row chunks (`chunk` argument / `CARTHAGE_DENSE_PREFILL_CHUNK` in the
C ABI). Only the final chunk projects the vocabulary, and only its last row.

### Memory and state

- One device arena holds every weight tensor (256-byte aligned), copied once at load from the memory-mapped `.cbin`.
- The KV cache is FP16, per layer `[slots, kv_heads, max_len, head_dim]`, stored in the permuted `KV1` row layout
  (each lane's dims contiguous). MLA models keep one latent cache per layer instead.
- Activation buffers are planned statically from `max_rows` and the model's widest projection; nothing is allocated
  per token on the dense decode path.
- Token ids, slots and positions reach the kernels through device buffers, so one captured graph serves every
  position. A one-row decode graph is captured when the C ABI creates the engine, so the first request does not pay
  for capture.

### Supported models and formats

The loader accepts these Hugging Face architectures (converted with [tools/convert.py](tools/convert.py)): Qwen2,
Qwen3, Llama, Mistral, Gemma 2, Gemma 3 (text), Phi-3, Granite, OLMo 2, MiniCPM3 and DeepSeek-V2 (MLA attention).
MoE variants — Qwen2-MoE, Qwen3-MoE, OLMoE, Mixtral — run with routed experts either in VRAM (grouped W4 kernels) or
on the CPU (AVX2/OpenMP kernels, `CARTHAGE_EXPERT_GPU_MB` sets the VRAM budget).

Supported head dimensions are 32, 64, 96, 128, 160, 192 and 256. Linear weights are W4, W5, W6 or W8 with group
sizes that are multiples of 64; MoE experts must be W4.

Coverage differs by family:
- Qwen3-0.6B, Qwen2.5-1.5B and Qwen2.5-3B run here as real checkpoints with measured performance.
- Every other family above is verified bit-exact against the Python reference engine only on tiny random-weight
  checkpoints ([tests/test_native_mla.py](tests/test_native_mla.py),
  [tests/test_native_moe.py](tests/test_native_moe.py)). Real-checkpoint quality and speed for them are unmeasured.

W3 formats exist only as research code (they did not meet W4 quality).

## Launch flags

A `.cbin` stores weights, not launch policy. Flags are read once when an engine is constructed; changing them later
has no effect. An unsupported value of a validated flag is an error at construction.

| Flag | Default | Role |
| --- | --- | --- |
| `CARTHAGE_PAIR_SILUFUSE` | off | **accepted config** = 1: gate/up + SiLU + quantization in one launch (1 row) |
| `CARTHAGE_O_RESFUSE` | off | **accepted config** = 1: O projection + residual + RMSNorm + quantization (1 row, N = 1024, W4) |
| `CARTHAGE_D_RESFUSE` | off | **accepted config** = 1: down projection + residual + next norm/quantization (needs `PAIR_SILUFUSE`) |
| `CARTHAGE_HEAD_ARGMAX` | off | **accepted config** = 1: W4 head GEMV + argmax |
| `CARTHAGE_HEAD_NC`, `CARTHAGE_HEAD_ACTIVE_WARPS` | 2, 0 | listed in the accepted config at their defaults; other values select research head kernels |
| `CARTHAGE_FUSE_NQ`, `CARTHAGE_F2`, `CARTHAGE_NQ1`, `CARTHAGE_NQ_ILV`, `CARTHAGE_ATT_QFUSE`, `CARTHAGE_KV1`, `CARTHAGE_PA1`, `CARTHAGE_TRI1`, `CARTHAGE_QGEMM2`, `CARTHAGE_GEMV_NC1` | on | exact production fusions/kernels; `=0` (or `CARTHAGE_F2=0`) disables one for A/B attribution |
| `CARTHAGE_PREFILL_SKIP_INTERMEDIATE_HEAD` | on | skip the discarded head of non-final prefill chunks |
| `CARTHAGE_O19`, `CARTHAGE_O20` | off | long-context split decode attention (dense / MLA); **not** byte-identical |
| `CARTHAGE_RES_BALANCED`, `CARTHAGE_RES_ILP`, `CARTHAGE_RES_SPLITK`, `CARTHAGE_HEAD_CHUNK_SPLIT`, `CARTHAGE_PAIR_PREFETCH`, `CARTHAGE_PAIR_NC` | off | rejected research kernels kept for reproduction |
| `CARTHAGE_EXPERT_GPU_MB`, `CARTHAGE_EMBED_HOST`, `CARTHAGE_HG1`, `CARTHAGE_CF1`, `CARTHAGE_NE1`, `CARTHAGE_MOE_*` | model-dependent | MoE placement and CPU-expert scheduling |
| `CARTHAGE_STAGE_DEBUG`, `CARTHAGE_QUANT_DUMP`, `CARTHAGE_GATE_DIGEST` | off | forensic tracing / dumps (disable graphs; never for timing) |

The accepted Qwen3-0.6B configuration, recorded in
[runtime/production_config.py](runtime/production_config.py):

```bash
export CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_O_RESFUSE=1 CARTHAGE_D_RESFUSE=1 CARTHAGE_HEAD_ARGMAX=1
export CARTHAGE_HEAD_NC=2 CARTHAGE_HEAD_ACTIVE_WARPS=0
```

If an enabled one-row fusion cannot serve a model's shapes, the engine prints a one-time notice and runs the
unfused path. The fusions are not portable by assumption: on Qwen2.5-1.5B/3B the pair+SiLU fusion measured a
0.8–0.9% regression and stays off there.

## Performance

### Decode

| Starting context | Shipped | Accepted | Speedup | Accepted median / p95 latency |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 307.42 tok/s | **365.09 tok/s** | +18.76% | 2.739 / 2.775 ms |
| 1,024 | 255.61 tok/s | **293.68 tok/s** | +14.89% | 3.403 / 3.432 ms |
| 4,096 | 157.77 tok/s | **170.89 tok/s** | +8.32% | 5.855 / 5.917 ms |

At short context the step is memory-bound. The vocabulary head runs at ~95–97% of DRAM bandwidth; the fused W4
residual O/down projections, the main limiter, run at ~62–69%. Graph gaps are 4.5% of the timeline
([weighted NCU/Nsys audit](reports/DENSE_WEIGHTED_NCU_400.md)). Attention and KV traffic grow with context.

### Prompt processing and time to first token

| Prompt tokens | Prefill (ms) | Prompt tok/s | TTFT (ms) |
| ---: | ---: | ---: | ---: |
| 128 | 35.8 | 3,572 | 36.0 |
| 512 | 165.4 | 3,096 | 165.5 |
| 1,024 | 458.9 | 2,231 | 459.1 |
| 2,048 | 1,431.7 | 1,430 | 1,431.9 |
| 4,096 | 4,918.5 | 833 | 4,918.7 |

These are measured on 2026-10-25 with the accepted flags. TTFT here is GPU prefill plus logits transfer and the
greedy argmax; it excludes tokenization and model load. Time grows much faster than prompt length: the linear work
is linear, but causal attention over 512-row chunks grows quadratically. Prefill attention has not had the
profiling treatment decode received; it is the largest known open performance lever.

### Larger models

Measured batch-one decode with the standalone binary:

| Model artifact | Context | tok/s | Peak VRAM | Quality status |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5-1.5B W4/W8 (historical served layout) | 128 / 1,024 | 137.07 / 128.96 | 1,248 / 1,278 MiB | not re-evaluated here |
| Qwen2.5-3B W4/W8 RTN | 128 / 1,024 | 84.71 / 78.94 | 1,948 / 1,986 MiB | RTN, not quality-validated |

Calibrated W4-head variants measured +26.6% (1.5B, 173.7 tok/s) and +6.2% (3B, 90.0 tok/s) but have no locally
reproduced quality gate, so they are not presented as production artifacts
([borrowing audit](reports/OLD_ENGINE_BORROW_AUDIT.md)).

## Quality

The accepted artifact versus the shipped `qwen3-0.6b-gptq-had-v8.cbin`:

| Gate | Limit | Result |
| --- | --- | --- |
| WikiText-2 perplexity (16K tokens) | ≤ +2% | +1.544% |
| Source/code perplexity (4K tokens) | ≤ +3% | +2.238% |
| Task suite (ARC-Easy, HellaSwag, LAMBADA; 500 each per set) | ≥ −2 points | −1.33 / −1.33 points; 95% CI [−2.73, +0.07] / [−2.53, 0.00] |
| LM NLL on 120 document-contained windows per set | ≤ +0.05 nats | +0.032 / +0.025; 95% CI upper bound 0.052 / 0.045 |
| Peak VRAM | < 3,400 MiB | 690 MiB |

The artifact is a deliberate speed/quality trade, not a lossless one. Calibration uses WikiText-2 *train*
(`data/wikitext2-train*`); evaluation uses the test split, the repository's own source code, and the task data,
which is fetched from pinned upstream revisions by [tools/fetch_task_data.py](tools/fetch_task_data.py).

```bash
python3 tools/fetch_task_data.py                                   # data/tasks/ + manifest with SHA-256
python3 tools/quality.py items qwen3 --task-data data/tasks        # deterministic, document-disjoint sets A/B
python3 tools/quality.py run shipped models/cbin/qwen3-0.6b-gptq-had-v8.cbin A
python3 tools/quality.py run accepted models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin A
python3 tools/quality.py delta shipped accepted A --samples 4000   # paired bootstrap; gate uses the CI bounds
```

## Reproducing the accepted artifact

Each artifact written by [tools/make_hb_cbin.py](tools/make_hb_cbin.py) records its base, recipe and input files in
its header (`recipe_5_2d`). The accepted artifact is the last step of this recorded chain. Rebuilding that last step
from the files here reproduces it **byte for byte** (SHA-256 `cc172c26…`).

| Step | Base → output | Calibration (recorded command in `reports/artifacts/`) |
| --- | --- | --- |
| 0 | `qwen3-0.6b-gptq-had-v8-head4.cbin` (GPTQ + Hadamard body, W8 V/head layout) | built in the historical Carthage tree (see [PROVENANCE.md](PROVENANCE.md)) |
| 1 | → `qwen3-0.6b-head-w4g256-prod-gptq.cbin`: W4 group-256 head | `tools/calibrate_gptq_w4_head.py` on native activation dumps (`head_w4g256_prod_gptq.json`) |
| 2 | → `qwen3-0.6b-head-w4g256-v4wide13.cbin`: W4 V in layers 1, 2, 4, 5, 8, 10, 12, 13, 14, 21, 22, 25, 26 | `tools/calibrate_gptq_w4_vproj.py --layers all --mse` (`vproj_w4g64_prod_gptq_all_mse.json`) |
| 3 | → `qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`: W4 group-128 gate/up | `tools/calibrate_gptq_w4_mlp.py --group 128 --mse` (`mlp_w4g128_prod_gptq_all_mse.json`) |

```bash
python3 tools/make_hb_cbin.py models/cbin/qwen3-0.6b-gptq-had-v8-head4.cbin models/cbin/qwen3-0.6b-head-w4g256-prod-gptq.cbin \
  --recipe '{"*": "keep", "head": "hg"}' --files hg=models/gptq/qwen3-0.6b-head-w4g256-prod-gptq.safetensors
python3 tools/make_hb_cbin.py models/cbin/qwen3-0.6b-head-w4g256-prod-gptq.cbin models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin \
  --recipe '{"1.v":"vexact","2.v":"vexact","4.v":"vexact","5.v":"vexact","8.v":"vexact","10.v":"vexact","12.v":"vexact","13.v":"vexact","14.v":"vexact","21.v":"vexact","22.v":"vexact","25.v":"vexact","26.v":"vexact"}' \
  --files vexact=models/gptq/qwen3-0.6b-vproj-w4g64-prod-gptq-all-mse.safetensors
python3 tools/make_hb_cbin.py models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --recipe '{"gate": "mlp", "up": "mlp"}' --files mlp=models/gptq/qwen3-0.6b-mlp-w4g128-prod-gptq-all-mse.safetensors
```

The calibrators reproduce the engine's real numerical boundary: native RMSNorm, Hadamard rounding, INT8 codes, FP32
scales and per-64 sums. They do not use a simulated activation path, because tracing showed the simulation differed
in hundreds of values.

### Converting another model

```bash
python3 -m pip install -r requirements.txt
make python-ext CUDA_ARCH=sm_75                       # the converter's packing extension
python3 tools/convert.py Qwen/Qwen3-0.6B models/qwen3-0.6b-w4.cbin --bits 4 --group 64 --head-bits 8 --max-len 4096
# optional GPTQ weights for the body
python3 scripts/gptq_dense.py Qwen/Qwen3-0.6B --group 64
python3 tools/convert.py Qwen/Qwen3-0.6B models/qwen3-0.6b-gptq-w4.cbin --bits 4 --group 64 --head-bits 8 \
  --prequant models/gptq/Qwen3-0.6B-w4g64.safetensors
```

Checkpoints are resolved from `models/<name>`, `models/hf/<name>` or the local Hugging Face cache. A converted model
needs its own quality evaluation and its own flag choice; no recipe or fusion set is assumed portable. The file
format is described in [docs/NATIVE_RUNTIME.md](docs/NATIVE_RUNTIME.md).

## Correctness and debugging

- **Defined-order references** (`make test`): W4/W8 GEMV for 1–16 rows, groups 64–1024, with/without offsets and
  bias (0/608 mismatches); W5/W6 (0/1,352); every fusion against the sequence it replaces; KV1 layout; attention;
  norm and quantization; the head argmax; invalid launch-flag rejection.
- **Model-level**: bit-exact against the Python reference engine on tiny Llama/MLA/MoE checkpoints (MoE with GPU
  and CPU experts); greedy streaming through the C ABI against the certified session path; prompt-reuse exactness;
  eager versus graph decode.
- **Compute Sanitizer** on the accepted fused configuration (600-token two-chunk prefill + decode): memcheck,
  initcheck and synccheck 0 errors; racecheck 0 hazards. An earlier racecheck report was a compiler-widened shared
  load, now aligned. The inter-block ticket protocol of the fused residual kernel lives in global memory, which
  racecheck does not check; it is argued valid under the PTX memory model in
  [the audit](reports/CLAUDE_FULL_REPO_AUDIT.md).
- **Python suite**: 307 passed, 2 skipped by design (`reports/tests/claude_audit/pytest_pass2_final.xml`).

Forensic tracing records every FP16 stage (hash, finite counts, statistics) and every quantized activation (codes,
scales, sums), and compares two runs:

```bash
make debug CUDA_ARCH=sm_75
CUDA_LAUNCH_BLOCKING=1 CARTHAGE_STAGE_DEBUG=reports/debug/trace1.jsonl \
  ./build/carthage-native-debug dump model.cbin reports/debug/dump1.bin 1,2,3,4
python3 tools/analyze_stage_trace.py reports/debug/trace1.jsonl --compare reports/debug/trace2.jsonl
```

Profiling uses wrappers that apply the accepted flags and write a sidecar with hashes, context, iterations and the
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

- **Decode at short context is close to its bandwidth floor.** The 329.8 MB of executed linear bytes per token take
  1.718 ms at the nominal bus rate, against 2.781 ms measured. Modeling every non-residual family at 95% DRAM gives
  389.3 tok/s, and an impossible 100% gives 396.5 tok/s.
- **The residual kernels are the remaining lever, and every bounded attempt failed its gate:** tail redistribution,
  inter-CTA split-K, two-stream ILP, a 96-column shape, a packed-weight preload, and a residual-to-consumer
  megakernel (blocked by the global RMSNorm/A8 dependency).
- **Sub-4-bit representations did not preserve W4 quality:** scalar and LUT W3, GPTQ/ADMM W3, mixed W3/W4,
  deterministic vector PTQ, QTIP-style trellis codes, and lossless W4 entropy coding.
- **No exact zero-weight speculation source reached break-even.** N-gram proposals gave 1.0145 tokens per pass.
- **Prefill and long context are less optimized than decode.** See the prefill table above.

Every rejected candidate, with numbers and raw evidence, is in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md). The
scope contract (no training, fine-tuning, distillation or learned proposers; post-training quantization allowed) is
[docs/INFERENCE_ONLY_SCOPE.md](docs/INFERENCE_ONLY_SCOPE.md). The latest audit and its fixes are in
[reports/CLAUDE_FULL_REPO_AUDIT.md](reports/CLAUDE_FULL_REPO_AUDIT.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `native/` | engine (load, forward, MoE), C ABI (`capi_dense.cpp`), CLI (`carthage_native.cpp`), sampler, reference tests |
| `kernels/` | CUDA kernels: quantized linear (`carthage_qlinear*.cu`), attention, norm, MoE, MLA, CPU experts |
| `runtime/` | Python wrapper (`native_dense.py`), accepted launch config, Python reference engine (oracle) |
| `tools/` | converter, calibrators, artifact builder, benchmarks, profilers/analyzers, quality evaluation |
| `tests/` | pytest suites (tool unit tests, native/C ABI integration, bit-exactness) |
| `reports/` | decision reports with raw benchmark, profiler, sanitizer and quality evidence |
| `research/`, `w3c/` | research code (W3, vector PTQ, speculation screens); not on the production path |
| `docs/` | runtime/format notes, hardware tuning, scope contract, research log |
| `models/`, `data/` | local checkpoints, artifacts and datasets (git-ignored; see manifests) |

All build and runtime source is local; [tests/test_standalone.py](tests/test_standalone.py) rejects any import or
build input from the historical source tree. [PROVENANCE.md](PROVENANCE.md) records where the code came from.
