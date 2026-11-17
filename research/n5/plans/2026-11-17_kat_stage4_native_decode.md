# KAT stage 4: native GPU decode for `qwen3_5_moe` (design, no engine code)

Date 2026-11-17, branch `research/n35-kat-oracle`, HEAD 06547375. Parent plan:
`research/n5/plans/2026-11-16_q36_kat_engine_family.md` (stage 4 gate: tokens and logits byte_identical to the oracle
through shared kernels, VRAM model within 15%, then routing statistics from the native route dump).

Every number is labelled [measured], [calc] or [estimate]. File lines were read on this tree; nothing was built or
run on the GPU for this document. The AI panel was not consulted (the `ai-chat` server refused the connection), so
the plan review step of the workflow is still owed: `codex-review --plan` on this file, or the panel when it is up.

## 0. What the design rests on

1. **There is no byte-exact reference for this family yet.** `FloatOracle` (`runtime/engine.py:1922-2120`) is pure
   torch fp32: BLAS matmul order, `rms_norm_ref` (`:669`), torch SDPA. No CUDA kernel can match it bit for bit. The
   kernel-backed `CarthageEngine` refuses the family (`runtime/engine.py:718`) and cannot read a `.cbin`. Decision 5 of
   the parent plan (kernels written once, called by Python through the extension and by the native engine) therefore
   implies a reference that does not exist. Stage 4 builds it.
2. **Two levels of equality**, both gated:
   - Level A, byte_identical: native tokens and raw logits equal a kernel-backed Python reference that reads the same
     `.cbin` and calls the same CUDA kernels through the torch extension. Zero tolerance, as
     `native/carthage_native.cpp:94-135` does for the other families.
   - Level B, precision: that reference (hence native) against `FloatOracle` over the file
     (`tests/test_q35_convert.py:485-554` already has the file-backed source). Thresholds are fixed before the run
     (open question Q2). Level B is what gates the fp16 residual stream and the INT8 activations.
3. **CPU fixtures cannot be byte-exact for transcendental parts.** exp, softplus, sigmoid, SiLU and rsqrt differ
   between glibc and CUDA, and FMA contraction differs. CPU tests are exact only where the arithmetic is add /
   multiply in a fixed order; elsewhere they are tolerance tests against fp64.
4. **The dense native engine has no recurrent mixer, no per-layer mixer type, no fp32 weight path and no state buffer
   other than KV.** `mamba_layers` appears only as a refusal in the 7B engine (`native/engine_bpts.cu:188-243`).
   Decision 7 ("slot in where the Mamba hybrid path is") has a Python half only; the native half is new.
5. **Activation convention: follow the existing engine.** fp16 residual stream, INT8 activations per 64-wide chunk
   with fp32 scales into the W4/W8 GEMVs, fp32 only inside the DeltaNet mixer (gates, conv arithmetic, state,
   gated norm) and inside the expert combine. This reuses every GEMV kernel unchanged. It is a precision-tier choice
   against the float oracle and is settled by Q1 before any kernel is written.

## 1. Inventory

Legend: EL `native/engine_load.cu`, EF `native/engine_forward.cu`, EM `native/engine_moe.cu`, EH `native/engine.h`,
EI `native/engine_internal.h`, OPS `native/ops.cu`, KM `kernels/carthage_moe.cu`, KQ `kernels/carthage_qlinear.cu`,
KA `kernels/carthage_attention.cu`, KN `kernels/carthage_norm.cu`, CM `kernels/cpu_moe.cpp`.

| Block | Reused as is | To generalise | New | What the 30B path hard-codes |
|---|---|---|---|---|
| Header -> config | mmap + JSON parse EL:23-43; `format` EL:45-46; tensor bounds / alignment / dtype check EL:184-203 (knows `f32`, EL:191) | read `layer_types`, `norm_offset`, `moe.layout`, `moe.symmetric`, the `dn_*` keys; header parse split from CUDA init (G510) | header-only entry point (`carthage-native header FILE`) | allow-list lacks the family EL:75-80; `intermediate >= 64, % 64` demanded even for an all-MoE model EL:67-70 |
| `requires` | refusal by name EL:49-54 | a per-family accepted set: `layer_types, attn_gate, partial_rotary, moe_cpu_slots, f32_norms`; anything else still refused by name | - | every entry refused today |
| Loader | one device arena EL:208-233; `lin` lambda (bits 4/5/6/8, optional offsets) EL:241-284 | per-layer tensor set by layer type (q/k/v/o demanded on every layer EL:479-486); RoPE rows cut to `max_len` before upload | DeltaNet tensors and scratch widths 8192 / 4096 (scratch is one `QO = heads*head_dim` set, EL:670-676) | arena uploads the full 32,768-row tables |
| Embedding W8 | host copy EL:289-294, staging EL:691-699, `launch_embed_w8` EF:216-223, OPS:12-20 | nothing (symmetric W8, no offsets, passes `lin`) | - | none |
| Norm (hidden) | `rms_norm_kernel` KN:13-37; fused norm+quant KN:113-122 (K <= 4096, fits 2048) | gain dtype: template on fp16 / fp32 gain (file stores f32, `norm_offset` already folded) | - | gains cast and checked as f16 EL:295, 327-334, 367, 493-494 |
| DeltaNet `in_proj_qkv`, `in_proj_z`, `out_proj` | `quantize` + qgemv2 family KQ:1460-1522 (rows 1..16 byte-identical per row) | scratch widths | - | none in the kernels |
| DeltaNet gates a, b | the float-row dot of `moe_logits_kernel` KM:187-198 (same op: R rows x H, fp32 accumulate, fixed tree) | template on weight dtype; R = 32 | sigmoid / decay elementwise kernel | router weights `__half*` EL:348, 506 |
| DeltaNet conv | - | - | 4-tap causal conv + SiLU + L2 norm kernel; window buffer per slot | - |
| DeltaNet recurrence | - | - | `dn_step`: decay, delta, rank-1 update, read; fp32 state `[VH, DK, DV]` per layer and slot; reset hook | - |
| DeltaNet gated norm | - | - | per-head RMS norm x SiLU(z), fp32 in, fp16 out (may fuse into `dn_step`) | - |
| Attention q/k/v | GEMVs as above; `q` and `q_gate` are separate linears in the file | - | - | TRW1 / TRI1 fusions assume one q shape; left off |
| Per-head norm + RoPE + KV write | `rope_kv_norm_body` OPS:99-149 (D parameter) | rotated width R < D; f32 tables `[max_len, 64]`; f32 head gains | - | `rotary_dim != 0` refused outside NeoX EL:124-126; `rope_dim = head_dim`, f16 EL:370-374; partial rotation exists only as `launch_rope_kv_partial` OPS:57-82 for NeoX, without head norm (a second copy to merge) |
| Attention D=256 | generic `launch_decode_attention_kv1` KA:406-416, 632-642 (`case 256`), EF:442-443 | - | - | DT1F / DT1R, O19, AS1, kv1_quant, KV8 all need D=128 (KA:682, 817, 1005; EL:613, 634, 850; G433). They stay off: recorded, not worked around |
| Attention output gate | - | - | elementwise `att * sigmoid(gate)` on `[n, 4096]` before `linear(L.o, att_, y_)` EF:462 | `gate_sigmoid_kernel` KM:274-287 and `add_gated` OPS:405-411 are per-row scalars, not elementwise |
| KV | row layout OPS:28-52 | K/V only for attention layers; index map layer -> KV slot; `kv_pos_bytes` EH:354; `kv_digest` EF:1094-1121; elastic slab EM:716-840 | - | `for (i < cfg_.layers)` EL:645, 654-658 (40 layers instead of 10: +1,440 MiB [calc] at 24,576) |
| Router + top-8 | `moe_route_kernel` KM:200-270 (serial softmax sum, ties to lowest index, renormalise in selection order); `ROUTE_MAX_E` 512 | fp32 router rows (shared float-row template) | - | fp16 router EL:506 |
| Shared expert | EM:368-398 as ordinary linears, presence-driven EL:349-350 | f32 `sh_router` row | - | fp16 `sh_router` EL:448 |
| Expert storage | pinned host blocks EL:565-578; CPU kernels CM:163-322; ascending-id combine EM:189-191 | `raw_off_` taken from the header `offs` when `moe.layout == "cpu"`; skip `cm_to_cpu_layout` (EL:579-592) | - | slots always re-laid from GPU packing EL:588; `moe.layout` is never read |
| 256-expert cache | NE1: `ne1_plan` EM:317-345, `ne1_apply` EM:347-364, kernels `kernels/carthage_ne1.cu:79-167` (read CPU-layout blocks; offsets % 16 hold for KAT [calc]) | block count from the cost model (section 4) | - | none: E=256, k=8, inter 512 pass |
| Head W4 | `linear` + qgemv2; N % 4 holds | - | - | none |
| Argmax | `launch_argmax` OPS:220-279, read-back EF:931-939 | - | - | fused head+argmax is off by default (EH:303); 3,880 blocks fits [calc] |
| Layer loop | - | per-layer mixer dispatch | `LayerW` type field and DeltaNet members (EH:43-61 has attention + MLP/MoE only) | attention runs unconditionally EF:258-446 |
| Graph capture | - | - | - | MoE is eager (EF:703-706); unchanged |

Two silent-failure traps found while reading:

- **CPU-layout slots pass every size check.** KAT's part sizes equal what EL:158-172 expects (3 x 524,288 +
  6 x 16,384 = 1,671,168 [calc]), so if `moe_cpu_slots` were simply added to the accepted list the file would be
  decoded as GPU packing and re-laid a second time. The loader must branch on `moe.layout`, and a test must fail on the
  mis-read.
- **Rows above 16 take a GEMM with one accumulator** (KQ:1399, 1529-1552), not bit-equal to the 8-partial GEMV. With
  routing chaotic at fp32 rounding (G491), prefill chunks for this family are capped at 16 rows as a stated
  correctness bound, the same bound `MOE_ROWS` (EI:234) already gives the 30B.

## 2. Numerics

### 2.1 The oracle's operation order (`runtime/engine.py`)

- **Layer:** `h = x * rsqrt(mean(x^2) + eps) * w`; mixer; `x += mix`; `h = norm(x)`; route;
  `y = sum over ascending expert id of w_e * mlp_e(h)`; `y += sigmoid(h . sh_router) * shared_mlp(h)`; `x += y`.
  `mlp(h) = (silu(h Wg^T) * (h Wu^T)) Wd^T`.
- **DeltaNet (`deltanet_mix`, `:1888-1919`):**
  1. `pre = h @ qkv^T` in the order q | k | v; `z = h @ z^T`.
  2. `beta = sigmoid(h @ b^T)`; `decay = exp(-exp(A_log) * softplus(h @ a^T + dt_bias))`.
  3. conv window `[channels, 3 + n]`, oldest first; `qkv = silu(sum over 4 taps of win * conv)`, tap 3 is the current
     token.
  4. `l2(x) = x * rsqrt(sum(x^2) + 1e-6)`; `q = l2(q)` repeated VH/KH times, times `DK^-0.5`; `k = l2(k)` repeated.
  5. per token: `S *= decay`; `delta = (v - S^T k) * beta`; `S += k (x) delta`; `out = S^T q`, read after the update.
  6. `o = rms_norm(out, plain gain) * silu(z)`; `o.reshape(n, VH*DV) @ out^T`. State is zero at position 0.
- **Attention:** `q_proj` gives query and gate; q and k get the per-head RMS norm with gain; rotation on the first 64
  dims (`rot = cat(-x[half:], x[:half])`, `x*cos + rot*sin`); KV write; scaled dot product with `1/sqrt(256)`, GQA 16
  over 2; `att * sigmoid(gate)`; `@ o^T`.
- **Router:** `topk(softmax(h @ router^T), 8)` descending, `w / w.sum()`, scale 1.0.
- **Final:** norm of the last row, `@ lm_head^T`, argmax.

### 2.2 What the kernels must fix, and the tier of each

"Tier vs float" is against `FloatOracle`; "tier vs reference" is native against the kernel-backed Python reference.

| Kernel | Order that is pinned | fp16 enters | Tier vs reference | Tier vs float |
|---|---|---|---|---|
| hidden norm, f32 gain | 256 strided lanes, shuffle tree per warp, 8 warp partials in order (KN:13-33); `half(x*r)` then times the gain | input and output fp16 | byte_identical | precision |
| quantiser + W4/W8 GEMV | 8 k-slices, chunks in order, pinned `fmaf`, partials t=0..7, bias, `__float2half` (`kernels/carthage_gemv_body.cuh:264-309`) | INT8 activations, fp16 output | byte_identical (existing kernels) | precision |
| float rows (router, a, b, sh gate) | fp32 dot per warp, fixed tree (KM:187-198) | h fp16, weights f32 | byte_identical | precision |
| gates | `sigmoidf`, `expf`, softplus written as one fixed expression; no fast-math | none (fp32) | byte_identical | precision |
| conv + SiLU + L2 | taps 0..3 as explicit `fmaf` chain; sum of squares with the norm kernel's tree | window holds GEMV outputs (fp16-exact values) | byte_identical | precision |
| `dn_step` | per value column: decay multiply, dot over k ascending in one accumulator with `fmaf`, update, read dot over k ascending | none (fp32 state) | byte_identical | precision |
| gated norm x SiLU(z) | per head, same tree as the norm | z fp16 in, result fp16 out | byte_identical | precision |
| partial RoPE + head norm | `x*cos + rot*sin` as written, two products and one add, no contraction | q, K fp16; tables f32 | byte_identical | precision |
| attention D=256 | warp w takes positions w, w+8, ...; online softmax; warps merged 0..7 (KA:113-230) | q, K, V, output fp16 | byte_identical (existing) | reassociation + precision |
| attention gate | elementwise | fp16 in and out | byte_identical | precision |
| route | serial softmax sum, top-k by repeated argmax, ties lowest (KM:226-269) | none | byte_identical (existing) | precision |
| experts (CPU and NE1) | fp32 inside the expert (CM:142); ascending-id combine CM:316-320 | h fp16 in; sum fp32 then `f32_to_f16` EM:113-114 | byte_identical, and independent of placement (`dispatch.json` `moe.ne1`, `moe.ne1_adapt`) | precision |
| shared expert | GPU linears; `y += half(shared * gate)` EM:175-177 | fp16 between the three linears | byte_identical (existing) | precision |
| head + argmax | as GEMV; ties to lowest index | fp16 logits | byte_identical (existing) | precision |

### 2.3 Where byte identity is at risk

1. **Two builds of one kernel.** The extension and the native binary compile the same `.cu`. Different flags
   (`--fmad`, fast-math) give different bytes. Every new kernel writes its `fmaf` calls explicitly and the test
   compares extension output against native output on the same inputs.
2. **Row count.** The recurrence runs one token at a time by construction; projections for n rows must equal n
   one-row calls. Holds for rows <= 16 (`native/gemv_tune.h:1-2`), not above. Tested by split-independence: one
   16-row call, sixteen 1-row calls and a 5 + 11 split give equal state and logits.
3. **Templating on the weight dtype.** For fp16-exact gains `half(float(a) * w)` equals `__hmul(a, w)` because an
   11-bit x 11-bit product is exact in fp32 [calc]. That gives a free test: feed the f32 variant fp16-exact weights
   and demand the fp16 kernel's bytes. It also proves the existing families did not move.
4. **Routing is chaotic** (G491): one flipped expert changes tokens. Any reassociation anywhere upstream of a router
   is a token change, so every new kernel sits in the byte_identical tier against the reference or it is not merged.
5. **Thread count on the CPU expert path** must not change the combine order. The 30B tests cover it
   (`tests/test_ne1_adaptive.py`); the KAT tiny model is added to them.
6. **Transient state.** The cache placement is transient; the output must not depend on it. It does not today
   (`moe.ne1` is byte_identical to all-CPU); the KAT tests assert the digests at three cache sizes.

## 3. Work packages

Order is dependency order. "CPU" = no CUDA opened (the test runs with `CUDA_VISIBLE_DEVICES=''`, as
`tests/conftest.py:13-26` arranges). "Lock" = under `tools/measuring_lock.py`. Tiny-model GPU tests take seconds
[estimate] and are folded into one locked run per package; timed rows are only in P11. Every package ends with
`tools/tier1.py research/n5/tier1/q35-pN.json` and a Codex review.

The tiny model is the one in `tests/test_q35_convert.py:37-54` (hidden 256, 3 layers linear / full / linear, 4
experts top-2, DeltaNet 2 key heads / 4 value heads, partial rotary 0.25, max_len 64).

Per-token cost of each block on the real model, used in the package predictions [calc]:

| Block | Weight bytes read | State / KV bytes | Time at 125.5 GB/s |
|---|---|---|---|
| DeltaNet mixer, one layer | 18,481,152 | 2 x 2,195,456 (read + write) | 0.182 ms |
| Attention mixer, one layer | 14,991,360 | 2,048 x context (8,388,608 at 4,096) | 0.186 ms at 4,096; 0.520 ms at 24,576 |
| MoE resident, one layer | 3,776,512 (router f32, sh gate, shared expert) | - | 0.030 ms |
| Routed experts, one layer | 8 x 1,671,168 = 13,369,344 | - | 0.441 ms at hit 0.4275 (CPU share at 17.37 GB/s) |
| Head | 270,172,160 | - | 2.153 ms |

**P1. Cost and VRAM model for the family. CPU.**
- Files: `tools/carthage_cost/moe.py`, `research/n5/results/n35/decode_model/q35_decode_model.py` (reads the model
  instead of its own constants).
- Tests first, `tests/test_cost_q35.py`: from the real header only, resident = 1,086.1 MiB at max_len 24,576; KV =
  480.0 MiB (10 layers, not 40); state = 62.8 MiB; router bytes counted as f32; `decode_token` equals the table
  above; the 30B header gives its previous numbers unchanged (golden).
- Changes: `shape()` learns layer types; `allocations()` sizes KV by attention layers (`:293`), adds a `state`
  group and the DeltaNet scratch; `elastic_blocks` (`:339`) the same; `decode_token` (`:138-157`) stops assuming an
  fp16 router and adds mixer terms and launches.
- Dispatch: none. VRAM model: this is the change (closes G436 for this family, supplies G518's budget line).
- Prediction [calc]: no engine effect. Output must reproduce section 4 to the byte.

**P2. Fixtures and per-layer float dumps. CPU.**
- Files: `tools/make_q35_native_fixtures.py`, `tests/fixtures/q35_native/`.
- Content: the tiny `.cbin`; for two id sequences (24 and 40 tokens) the `FloatOracle` output after each mixer, each
  MoE block, the routed ids and weights, the DeltaNet state after the last token, final logits and greedy tokens;
  fp64 recomputation of gates, conv and one recurrence step for the tolerance tests.
- Tests first, `tests/test_q35_native_fixtures.py`: fixtures regenerate byte-equal from the script (determinism);
  shapes match the header.
- Prediction: fixture set under 2 MiB [estimate].

**P3. Precision study of the activation convention. CPU.**
- Files: `research/n5/results/n35/stream/q35_stream.py` (reuses the S3 harness, `research/n5/results/n35/sens/q35_s3.py`).
- Method: `FloatOracle` over the file with hooks that (a) round the residual to fp16 at each kernel boundary, (b)
  replace GEMV inputs by the INT8 per-chunk quantiser, (c) round the conv window and the gated-norm output to fp16.
  Score delta-NLL and KL on the held-out set used for G516, each hook alone and all together.
- Decides Q1 and Q2. No engine code. If (b) or (c) fails its threshold, P7 and P8 take fp32 inputs for that edge
  and the prediction in section 4 is redone before any kernel is written.
- Prediction [estimate]: all hooks together cost less than the 0.026 nats that the all-default widths cost [measured,
  S2]; this is the hypothesis, not a result.

**P4. Header reader and `requires`. CPU (needs a build, opens no device).**
- Files: `native/engine_load.cu`, `native/engine.h`, `native/carthage_native.cpp`, `docs/FORMAT.md`.
- Tests first, `tests/test_native_q35_header.py`: `carthage-native header` on the tiny file and on the real file
  prints the config without CUDA; a file with an extra `requires` entry is refused by name; a file with
  `moe.layout == "cpu"` but GPU-packed offsets is refused; `raw_off_` equals the header `offs`; the header output for
  the shipped families is unchanged.
- Dispatch: none. VRAM: none. Closes G510.

**P5. Float-weight variants of norm, float rows and RoPE tables. Lock (short).**
- Files: `kernels/carthage_norm.cu`, `kernels/carthage_moe.cu`, `native/ops.cu`, `native/engine_internal.h`,
  `kernels/carthage_qlinear_ops.cpp` (extension ops accept f32 weights; today fp16 only, `:281-284`, `:424-447`).
- One implementation each, templated on the weight type. No copy.
- Tests first, `tests/test_q35_f32_weights.py`: with fp16-exact weights the f32 variant returns the fp16 kernel's
  bytes (norm, route, gate, RoPE); with the tiny file's weights (router values below the fp16 subnormal range,
  `tests/test_q35_convert.py:84-85`) the result is within fp32 tolerance of fp64; existing native tests unchanged.
- Dispatch: `norm.f32_gain`, `rows.f32` (router, DeltaNet gates, shared gate), `rope.f32_tables`: byte_identical vs
  their fp16 entries on fp16-exact weights; engine predicate = the tensor's dtype in the header.
- VRAM: router 80.0 MiB f32 instead of 40.0, gains 0.63 MiB, tables 12.0 MiB at 24,576 [calc]; already inside the
  1,086.1.
- Prediction [calc]: router read 2,097,152 B per layer, 83.9 MB per token, 0.67 ms at 125.5 GB/s; no extra launches.

**P6. Layer types, KV on attention layers, state buffers. Lock (short).**
- Files: `native/engine.h` (`LayerW` type, state members), `native/engine_load.cu`, `native/engine_forward.cu`
  (dispatch per layer, mixer stubs that throw), `native/engine_moe.cu` (KV slab accounting).
- Tests first, `tests/test_q35_layout.py`: the tiny model allocates K/V for 1 layer and state for 2; `kv_pos_bytes`
  equals attention layers x 2 x kv_heads x head_dim x 2; reset zeroes S and the conv window; shipped families report
  the same KV bytes and digests as before.
- Dispatch: `mixer.attention`, `mixer.deltanet` (selection by `layer_types[i]`, numerics `reference`), `kv.attn_layers`.
- VRAM [calc]: KV 480.0 MiB instead of 1,920.0; state 62.8 MiB.

**P7. Attention for the family. Lock (short).**
- Files: `native/ops.cu` (rotated width R in `rope_kv_norm_body`; the NeoX partial path calls it and its copy goes),
  `kernels/carthage_attention.cu` (anchor only), new elementwise gate kernel, `native/engine_forward.cu`, the
  reference in `runtime/`.
- Tests first, `tests/test_q35_attention.py`: per-layer output of native equals the Python reference bytes; against
  the float fixture within the Level B bound; NeoX tiny model digests unchanged after the merge; D=256, 16 over 2
  heads on a synthetic layer equals the reference.
- Dispatch: `rope.partial_norm`, `attn.gate`; `attn.generic` gains the D=256 anchor; the D=128-only fast paths are
  recorded as not selected for this family (G433).
- Prediction [calc]: 14,991,360 B + 2,048 B per cached position per layer; 8 launches per layer [estimate]; 10
  layers = 1.86 ms at context 4,096, 5.20 ms at 24,576.

**P8. DeltaNet mixer. Lock (short).**
- Files: new `kernels/carthage_deltanet.cu` (gates, conv + SiLU + L2, `dn_step`, gated norm), extension ops, the
  reference, `native/engine_forward.cu`.
- Tests first, `tests/test_q35_deltanet.py`:
  - CPU: the recurrence against fp64 on the fixture (tolerance); column independence (permuting value columns
    permutes the output);
  - Lock: native equals the Python reference bytes for state and output after 1, 2 and 40 tokens; split independence
    (16 rows in one call, sixteen calls, 5 + 11); reset; two slots do not share state; against the float fixture
    within the Level B bound.
- Dispatch: `dn.gates`, `dn.conv`, `dn.step`, `dn.gated_norm`, all `reference` (first implementation), launcher
  predicates on row count.
- VRAM [calc]: scratch 8192 + 4096 + 4096 fp16 per row, under 0.6 MiB at 16 rows.
- Prediction [calc]: 18,481,152 B of weights + 4,390,912 B of state traffic per layer and token, 35.5 M multiply-adds
  [calc], 7 launches [estimate]; 30 layers = 5.47 ms. The state traffic is L2-hostile (2 MiB per layer) and is the
  term most likely to miss; see Q4.

**P9. MoE for the family. Lock (short).**
- Files: `native/engine_load.cu` (CPU-layout blocks used in place), `native/engine_moe.cu`, the reference.
- Tests first, `tests/test_q35_moe.py`: routed ids equal the float fixture's ids on the tiny model; MoE block output
  native equals reference bytes; digests equal with the cache at 0, half and all blocks (extends
  `tests/test_ne1_adaptive.py`); thread counts 1 and physical give equal bytes; counters equal
  `tools/moe_route_stats.py adaptive()`.
- Dispatch: `moe.cpu_layout` (byte_identical vs the re-laid path), `xfer.moe` anchor for the direct block upload.
- VRAM [calc]: cache block 1,671,168 B, unchanged; host RAM 17,112,760,320 B pinned (15.94 GiB), no second copy
  because the file layout is the CPU layout.
- Prediction [calc]: per layer 3,776,512 B resident + 8 blocks routed; 5 + 6 launches, 2 syncs.

**P10. Whole tiny model, then the first token of the real model. Lock.**
- Files: `tools/make_oracle.py` (learns the family through the reference), `native/carthage_native.cpp test`,
  `tests/test_native_q35_tiny.py`, sanitizer spec.
- Tests first: tiny tokens and raw logits native `==` reference; Level B against the float fixture; memcheck smoke.
- Real model, one locked run, cheap checks first: (1) header and load with the cache at 0 blocks, measured VRAM
  against P1 (must be within 15%); (2) the first token and its logits equal the reference; (3) 64 greedy tokens equal;
  (4) the same with the cache at the fitted block count.
- Preflight: the reference must hold the real model. It maps the experts read-only instead of pinning them (Q6).

**P11. Timed trace and routing dump. Lock, host quiet.**
- One queue: noise floor, tok/s and per-token split at contexts 4,096 and 24,576, nsys launch count
  (`tests/test_dispatch_kernels.py` learns the family), peak VRAM, the route dump and its hit rate against the replay.
- Predicted vs measured recorded for every row of section 4. A miss above 15% drills down by layer type first.

## 4. Predictions

### 4.1 Decode at 1,028 cache blocks [calc]

`t = B_res / R_res + max(B_miss / R_cpu, B_hit / R_vram) + c_ne1 x layers`

Inputs:

| Input | Value | Label |
|---|---|---|
| Weights read per token (resident, RoPE tables cut to 24,576 rows) | 1,138,870,784 B | calc from the header |
| State read + write | 2 x 65,863,680 B | calc |
| KV read | 20,480 B per cached position | calc |
| Routed expert bytes | 40 x 8 x 1,671,168 = 534,773,760 B | calc |
| Hit rate at 1,028 blocks, margin 3, half-life 128 | 0.4275 (3 tasks, 4,447 output tokens); 0.4146 (10 tasks, 12,525 output tokens) | measured (replay of `routes.npz`, `routes10.npz`) |
| R_res | 125.5 GB/s | calc, fitted on the 30B |
| R_cpu | 17.37 GB/s | measured on the 30B |
| R_vram | 159.9 GB/s | calc |
| c_ne1 | 0.0664 ms per layer | estimate |
| Served / bare | 0.89 to 0.94 | measured on the 30B |
| llama.cpp on KAT | 18.92 tok/s | measured |

Result:

| Context | Hit | Resident | CPU experts | ne1 | Total | Bare tok/s | Served tok/s | vs llama.cpp |
|---|---|---|---|---|---|---|---|---|
| 4,096 | 0.4275 | 10.79 ms | 17.63 ms | 2.66 ms | 31.08 ms | 32.2 | 28.6 to 30.2 | 1.51 to 1.60 |
| 4,096 | 0.4146 | 10.79 ms | 18.02 ms | 2.66 ms | 31.47 ms | 31.8 | 28.3 to 29.9 | 1.50 to 1.58 |
| 24,576 | 0.4275 | 14.14 ms | 17.63 ms | 2.66 ms | 34.43 ms | 29.0 | 25.8 to 27.3 | 1.37 to 1.44 |
| 24,576 | 0.4146 | 14.14 ms | 18.02 ms | 2.66 ms | 34.82 ms | 28.7 | 25.6 to 27.0 | 1.35 to 1.43 |

Notes:
- The 10-task hit rate is the one to hold the engine to; the 3-task figure is what the earlier central row used.
- Bottom-up by block (table in section 3) gives 10.68 ms resident at 4,096; the 0.10 ms difference is the RoPE tables,
  which the top-down figure counts as read whole.
- Uploads: 2.96 to 3.17 blocks per token [measured replay] = 4.95 to 5.30 MB over PCIe, 0.78 to 0.84 ms at 6.32 GB/s
  [measured rate] on the second stream; not in the sum because it overlaps the CPU experts. Q5 checks that.
- Launches per token [calc from estimates per layer]: 30 x 7 + 10 x 8 + 40 x 11 + 4 = 734; syncs 81. The 30B fit of
  R_res already absorbs a comparable launch count, so no separate launch term is added. Q3 checks that.
- 56% of the token is CPU expert time. Nothing in stage 4 moves it; the cache size does.

### 4.2 VRAM at context 24,576, one slot [calc]

| Group | Raw | With the 2 MiB chunk rule (`tools/vram_model_bpts.py cost()`) |
|---|---|---|
| Resident weights (RoPE rows cut to 24,576) | 1,086.1 MiB | 1,088.0 MiB |
| KV, fp16, 10 attention layers | 480.0 MiB | 480.0 MiB |
| DeltaNet state (S 60.0 + conv window 2.8) | 62.8 MiB | 62.0 MiB |
| Cache, 1,028 blocks (+ tables) | 1,638.4 MiB | 1,642.0 MiB |
| Subtotal, the four groups asked for | 3,267.3 MiB | 3,272.0 MiB |
| Scratch, MoE ring and staging, tail | - | 72.0 MiB at 16 rows; 124.0 MiB at 512 rows [calc from the 30B allocation list: estimate for KAT] |
| Engine total | - | 3,344.0 to 3,396.0 MiB |
| CUDA context | 53.9 MiB [measured, fallback constant] | 3,397.9 to 3,449.9 MiB |

The 3,268.3 MiB budget in `research/n5/results/n35/sens/q35_s3.py:44-47` is back-derived and holds no scratch and no
context (G518). 1,028 blocks is therefore conditional: P1 recomputes the block count with `ne1_fit` against the
measured cap, and the count the engine uses is that one. Keeping the file's full 32,768-row tables costs 4.0 MiB,
about 2 blocks.

## 5. Open questions and the measurement that settles each

| # | Question | Measurement |
|---|---|---|
| Q1 | Do the fp16 residual, INT8 GEMV inputs and the fp16 edges inside the DeltaNet mixer keep quality? | P3: delta-NLL and KL per hook and combined on the G516 held-out set, CPU |
| Q2 | What is the Level B threshold? | The kernel-vs-float gap recorded for the 30B at its gate, read from the register and results; the KAT bound is that figure per layer count, fixed in the P3 README before the run |
| Q3 | Does R_res fitted on the 30B hold for a model that is 75% DeltaNet layers? | P11 per-token split by layer type; nsys launch count against 734 |
| Q4 | What does the 2 MiB-per-layer fp32 state cost per token (read, rank-1 update, write)? | ncu on `dn_step` in P11; before that, a one-kernel microbench under the lock in P8's run |
| Q5 | Do block uploads overlap the CPU experts or delay the next token? | P11 trace of the second stream against the wait flag |
| Q6 | Can the Python reference hold the real model beside the page cache? | Dry run of the reference load with mapped experts, CPU only, RSS recorded, before P10 |
| Q7 | Is the hit rate 0.41 to 0.43 real in the engine? | P11 route dump replayed through `tools/moe_route_stats.py`; counters must be equal |
| Q8 | Fuse the gated norm into `dn_step`, and the gates into one launch? | Paired A/B after P11, byte_identical tier, only if Q3 shows launches matter |
| Q9 | Would an fp16 router (40 MiB, 25 more blocks) pay? | Not before stage 4 passes; it is a numerics change against G491: routed-id agreement and delta-NLL on CPU first |

## 6. Risks and the minimal path

Risks:
1. **No reference, so no gate.** If the kernel-backed reference slips, stage 4 has nothing to be byte-identical to.
   Mitigation: each kernel package (P5, P7, P8, P9) lands its extension op and reference call with the kernel, and the
   float fixtures bound the pair from outside.
2. **Level B fails** (Q1): the fp16 / INT8 convention costs too much on a recurrent mixer that integrates error over
   the whole context. Found on CPU in P3 before any kernel exists; the fallback is fp32 inputs on the failing edge.
3. **A silent mis-read or a silent slow path.** CPU-layout slots decoded as GPU packing; KV allocated for 40 layers;
   a prefill chunk above 16 rows. Each has a test that fails on it (P4, P6, P8).
4. **The state term misses the prediction** (Q4) and DeltaNet layers run below the bandwidth floor.
5. **Host memory**: 15.94 GiB pinned experts plus the reference's copy on the real model (Q6).
6. **Compile-flag drift** between the extension and the native build breaks Level A without any logic error.

Minimal path to "first token equal to the oracle on the real model": P2 -> P4 -> P5 -> P6 -> P7 -> P8 -> P9 -> P10
steps 1 and 2, with every fused fast path off, the cache at 0 blocks (all experts on the CPU), one slot, a short
prompt. P1 runs beside P2 (the VRAM check in P10 needs it); P3 runs on the CPU while P4 to P6 are written and must
report before P7. P11 is not on the path.

## 7. Findings for the register (not yet in `research/n5/FIXES.md`; this task was read-only)

1. No kernel-backed reference for the family: `runtime/engine.py:718` refuses it and `FloatOracle` is torch, so the
   stage 4 gate has nothing to compare against yet.
2. `native/engine_load.cu:158-172`: a CPU-layout expert file passes every layout check; `moe.layout` is never read.
3. fp16-only weight paths against an f32 file: `native/engine_load.cu:367, 448, 506`;
   `kernels/carthage_qlinear_ops.cpp:281-284, 424-447`.
4. `tools/carthage_cost/moe.py:138-157`: router bytes assume fp16; no DeltaNet or state terms (KV part is G436).
5. `research/n5/results/n35/sens/q35_s3.py:104-110`: the 1,028-block figure assumes RoPE rows cut to max_len; the
   loader uploads the whole arena (`native/engine_load.cu:208-233`).
6. The 3,268.3 MiB budget holds no scratch (72 to 124 MiB [calc]) and no context (extends G518).
7. Hit rate at 1,028 blocks is 0.4146 on 10 tasks against 0.4275 on 3; the decode model's central row uses 3 tasks.
8. Two partial-rotation implementations after stage 4 unless merged: `native/ops.cu:57-82` and `:99-149`.
9. `kernels/carthage_qlinear.cu:1399, 1529-1552`: rows above 16 are not bit-equal to the GEMV; for a family with
   chaotic routing the 16-row prefill cap is a correctness bound and is not stated anywhere.
10. `native/engine_load.cu:67-70`: `intermediate` must be >= 64 and a multiple of 64 even when every layer is MoE.
