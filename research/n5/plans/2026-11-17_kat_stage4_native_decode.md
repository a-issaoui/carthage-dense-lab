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
     `.cbin` and calls the same CUDA kernels through the torch extension. Zero tolerance: `!=` on the fp32 logits
     and on the tokens, the convention the other families already use (`native/carthage_native.cpp:94-135` against
     the file `tools/make_oracle.py` writes). Every equality test in section 3 that says "equals the reference" is this
     comparison; the float fixtures are only ever a precision-tier bound.
   - Not every reference op is a shared kernel. The extension builds `kernels/carthage_qlinear.cu`,
     `carthage_attention.cu`, `carthage_norm.cu`, `carthage_moe.cu`, `carthage_mla.cu` (`setup.py:39-45`);
     `native/ops.cu` is not in it. The embedding gather, RoPE + KV write, residual add, `f32_to_f16`, the gated add
     and argmax are torch re-expressions in the reference, as they are for the shipped families. They are exact only
     because each is one IEEE operation per rounding; the new elementwise attention gate and everything in
     `kernels/carthage_deltanet.cu` are shared kernels, not re-expressions.
   - Level B, precision: that reference (hence native) against `FloatOracle` over the file
     (`tests/test_q35_convert.py:485-554` already has the file-backed source). Thresholds are fixed before the run
     (open question Q2). Level B is what gates the fp16 residual stream and the INT8 activations.
     Corrected 2026-11-17 after P3 (G529, `research/n5/results/n35/precision/README.md` section 2b) [measured]: Level B is
     not a through-network bound. The fp32 oracle with 1e-6 relative noise on the embedding reaches a prefix KL of
     0.103 nats, because a changed routed set multiplies the error from layer 5 on. Level B is (1) per layer, both
     sides fed the same input: the layer's output within the bound of `tests/fixtures/q35_model/tolerance.json`
     scaled by the fp16 local step (3.6e-4 to 5.6e-4 relative per layer), with equal routed sets wherever the top-k
     margin exceeds that step; and (2) end to end: the loss change on output tokens under the 0.05-nat gate.
3. **CPU fixtures cannot be byte-exact for transcendental parts.** exp, softplus, sigmoid, SiLU and rsqrt differ
   between glibc and CUDA, and FMA contraction differs. CPU tests are exact only where the arithmetic is add /
   multiply in a fixed order; elsewhere they are tolerance tests against fp64.
4. **The dense native engine has no recurrent mixer, no per-layer mixer type, no fp32 weight path and no state buffer
   other than KV.** `mamba_layers` appears only as a refusal in the 7B engine (`native/engine_bpts.cu:188-243`).
   Decision 7 ("slot in where the Mamba hybrid path is") has a Python half only; the native half is new.
5. **Rollback does not exist for a recurrent state.** `Engine::rollback` only lowers `lens_`
   (`native/engine_forward.cu:150-156`), and prefix reuse, warm and speculation call it
   (`native/capi_dense.cpp:141, 157, 534, 595, 628`). S and the conv window are not positional, so a rollback would
   continue from the wrong state without an error. In stage 4 a rollback on this family throws unless it is to the
   current length or to 0 (which resets the state), and reuse, warm and speculation are off for the family. Snapshots
   are stage 6 of the parent plan (host ring, fp32, G431): they cost 62.8 MiB of host RAM each [calc] and no VRAM.
6. **Activation convention: follow the existing engine.** fp16 residual stream, INT8 activations per 64-wide chunk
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
| Loader | one device arena EL:208-233; `lin` lambda (bits 4/5/6/8, optional offsets) EL:241-284 | per-layer tensor set by layer type (q/k/v/o demanded on every layer EL:479-486); RoPE rows cut to `max_len` before upload | DeltaNet tensors and scratch, widths derived from the config: `2*dn_key_heads*dn_key_dim + dn_value_heads*dn_value_dim` and `dn_value_heads*dn_value_dim` (8192 and 4096 for KAT [calc]); scratch today is one `QO = heads*head_dim` set, EL:670-676 | arena uploads the full 32,768-row tables |
| Embedding W8 | host copy EL:289-294, staging EL:691-699, `launch_embed_w8` EF:216-223, OPS:12-20 | nothing (symmetric W8, no offsets, passes `lin`) | - | none |
| Norm (hidden) | `rms_norm_kernel` KN:13-37 | gain dtype: template on fp16 / fp32 gain (file stores f32, `norm_offset` already folded). The layer loop does not call this kernel by default: it goes through the `norm_quant` lambda (EF:248-259, called EF:281-283) into the fused norm + quantiser kernels in `kernels/carthage_qlinear.cu:202-349` (and the opt-in ILV launcher KN:113-122), all taking fp16 gains. Stage 4 turns that fusion off for f32-gain files by a dispatch entry (`norm.rms_norm_quant` is byte_identical to the unfused pair, so no numerics move); templating the fused kernels is a later lever | - | gains cast and checked as f16 EL:295, 327-334, 367, 493-494 |
| DeltaNet `in_proj_qkv`, `in_proj_z`, `out_proj` | `quantize` + qgemv2 family KQ:1460-1522 (rows 1..16 byte-identical per row) | scratch widths | - | none in the kernels |
| DeltaNet gates a, b | the float-row dot of `moe_logits_kernel` KM:187-198 (same op: R rows x H, lane stride 32, shuffle tree) | template on weight dtype; R = `dn_value_heads`. `gate_sigmoid_kernel` (KM:273-286) has a different reduction (stride 256, shared-memory tree) and stays its own template: the two are not merged | sigmoid / decay elementwise kernel | router weights `__half*` EL:348, 506 |
| DeltaNet conv | - | - | 4-tap causal conv + SiLU + L2 norm kernel; window buffer per slot | - |
| DeltaNet recurrence | - | - | `dn_step`: decay, delta, rank-1 update, read; fp32 state `[VH, DK, DV]` per layer and slot; reset hook | - |
| DeltaNet gated norm | - | - | per-head RMS norm x SiLU(z), fp32 in, fp16 out (may fuse into `dn_step`) | - |
| Attention q/k/v | GEMVs as above; `q` and `q_gate` are separate linears in the file | - | - | TRW1 / TRI1 fusions assume one q shape; left off |
| Per-head norm + RoPE + KV write | `rope_kv_norm_body` OPS:99-149 (D parameter) | rotated width R < D; f32 tables: the loader today demands f16 of `rope_len * rope_dim * 2` bytes and the file holds f32 `[32768, rotary_dim]`; the RoPE sidecar path (EL:387-407, fp16) is refused for this family; f32 head gains | - | `rotary_dim != 0` refused outside NeoX EL:124-126; `rope_dim = head_dim`, f16 EL:370-374; partial rotation exists only as `launch_rope_kv_partial` OPS:57-82 for NeoX, without head norm (a second copy to merge) |
| Attention D=256 | generic `launch_decode_attention_kv1` KA:632-642 (`case 256`; KA:406-416 is `launch_decode_attention_ext`), called at EF:433 | the prefill kernels are tried before it (EF:415-418): PA1 is byte_identical to the decode kernel, PA2 is `reassociation` in `dispatch.json` and default on. PA2 is off for this family by predicate, not by relying on the 16-row cap | - | DT1F / DT1R, O19, AS1, kv1_quant, KV8 all need D=128 (KA:682, 817, 1005; EL:613, 634, 850; G433). They stay off: recorded, not worked around |
| Attention output gate | - | - | elementwise `att * sigmoid(gate)` on `[n, heads*head_dim]` before `linear(L.o, att_, y_)` EF:453. The fused attention + quantiser launches (`oq_done`) are excluded by an explicit `!L.attn_gate` predicate, not by their D=128 refusal (KA:682): a fused quantiser would quantise the ungated output | `gate_sigmoid_kernel` KM:274-287 and `add_gated` OPS:405-411 are per-row scalars, not elementwise |
| KV | row layout OPS:28-52 | K/V only for attention layers; index map layer -> KV slot; `kv_pos_bytes` EH:354; `kv_digest` EF:1094-1121; elastic slab EM:716-840 | - | `for (i < cfg_.layers)` EL:645, 654-658 (40 layers instead of 10: +1,440 MiB [calc] at 24,576) |
| Router + top-8 | `moe_route_kernel` KM:200-270 (serial softmax sum, ties to lowest index, renormalise in selection order); `ROUTE_MAX_E` 512 | fp32 router rows (shared float-row template) | - | fp16 router EL:506 |
| Shared expert | EM:368-398 as ordinary linears, presence-driven EL:349-350 | f32 `sh_router` row | - | fp16 `sh_router` EL:448 |
| Expert storage | pinned host blocks EL:565-578; CPU kernels CM:163-322; ascending-id combine EM:189-191 | when `moe.layout == "cpu"`: `raw_off_` is filled from the header `offs` through the index map below, `moe_sym_` comes from `moe.symmetric` (today it is a scan of GPU-packed offsets, EL:536-546), `cm_to_cpu_layout` (EL:579-592) is skipped | - | slots always re-laid from GPU packing EL:588; `moe.layout` is never read |
| Rollback, reuse, digest | - | `rollback` (EF:150-156) throws for a recurrent family unless n is the current length or 0; `kv_digest` (EF:1112) also hashes S and the conv window | reset hook; serving switches for reuse / warm / speculation | `rollback` only lowers `lens_`; five call sites in `native/capi_dense.cpp` |
| 256-expert cache | NE1: `ne1_plan` EM:317-345, `ne1_apply` EM:347-364, kernels `kernels/carthage_ne1.cu:79-167` (read CPU-layout blocks; offsets % 16 hold for KAT [calc]) | block count from the cost model (section 4) | - | none: E=256, k=8, inter 512 pass |
| Head W4 | `linear` + qgemv2; N % 4 holds | - | - | none |
| Argmax | `launch_argmax` OPS:220-279, read-back EF:931-939 | - | - | fused head+argmax is off by default (EH:303); 3,880 blocks fits [calc] |
| Layer loop | - | per-layer mixer dispatch | `LayerW` type field and DeltaNet members (EH:43-61 has attention + MLP/MoE only) | attention runs unconditionally EF:258-446 |
| Graph capture | - | - | - | MoE is eager (EF:703-706); unchanged |

The header and the engine index the nine offsets differently. The header is `offs[3*part + field]` (part: gate, up,
down; field: weights, scales, offsets; `tools/carthage_cost/moe.py:78-81`). The engine's `raw_off_` is
`[w gate, w up, w down, s gate, o gate, s up, o up, s down, o down]` (`native/engine.h:384-386`, filled at
EL:547-555). The map is `raw_off_[p] = offs[3p]`, `raw_off_[3 + 2p] = offs[3p + 1]`, `raw_off_[4 + 2p] = offs[3p + 2]`.
For KAT that gives 0, 524288, 1048576, 1572864, 1589248, 1605632, 1622016, 1638400, 1654784 [calc from the header].
The identity copy would be wrong.

Three silent-failure traps found while reading:

- **CPU-layout slots pass every size check.** KAT's part sizes equal what EL:158-172 expects (3 x 524,288 +
  6 x 16,384 = 1,671,168 [calc]), so if `moe_cpu_slots` were simply added to the accepted list the file would be
  decoded as GPU packing and re-laid a second time. The loader must branch on `moe.layout`, and a test must fail on the
  mis-read.
- **Rows above 16 take a GEMM with one accumulator** (KQ:1399, 1529-1552), not bit-equal to the 8-partial GEMV. With
  routing chaotic at fp32 rounding (G491), prefill chunks for this family are capped at 16 rows as a stated
  correctness bound, the same bound `MOE_ROWS` (EI:234) already gives the 30B.
- **Rollback continues from the wrong state** (section 0, item 5).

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
| float rows (router, a, b) | lane stride 32, shuffle tree (KM:187-198); with f32 weights the product is no longer exact, so the accumulate is written `__fadd_rn(s, __fmul_rn(x, r))` | h fp16, weights f32 | byte_identical | precision |
| shared-expert gate | stride 256, shared-memory tree (KM:273-286), same pinning | h fp16, row f32 | byte_identical | precision |
| gates | `sigmoidf`, `expf`, softplus written as one fixed expression; no fast-math | none (fp32) | byte_identical | precision |
| conv + SiLU + L2 | taps 0..3 as explicit `fmaf` chain; sum of squares with the norm kernel's tree | window holds GEMV outputs (fp16-exact values) | byte_identical | precision |
| `dn_step` | per value column: decay multiply, dot over k ascending in one accumulator with `fmaf`, update, read dot over k ascending | none (fp32 state) | byte_identical | precision |
| gated norm x SiLU(z) | per head, same tree as the norm | z fp16 in, result fp16 out | byte_identical | precision |
| partial RoPE + head norm | each product rounded to fp16, then the sum rounded to fp16 (`native/ops.cu:43-45, 140-142`): `half(half(x*cos) + half(rot*sin))`. With f32 tables each product is still one multiply and one rounding | q, K fp16; tables f32 | byte_identical | precision |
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
   one-row calls. Holds for rows <= 16 (`native/gemv_tune.h:1-2`), not above. Attention at more than one row goes to
   the prefill kernels first (EF:415-418): PA1 is byte_identical to the decode kernel; PA2 is `reassociation` and is
   off for this family. Tested by split-independence: one
   16-row call, sixteen 1-row calls and a 5 + 11 split give equal state and logits.
3. **Templating on the weight dtype.** For fp16-exact gains `half(float(a) * w)` equals `__hmul(a, w)` because an
   11-bit x 11-bit product is exact in fp32 [calc]. That gives a free test: feed the f32 variant fp16-exact weights
   and demand the fp16 kernel's bytes. It also proves the existing families did not move. It proves nothing about
   weights that are not fp16-exact: `s += x * r` is contraction-proof only while the product is exact
   (`kernels/carthage_qlinear.cu:320` says so for the fp16 case). The f32 instantiations pin `__fmul_rn` /
   `__fadd_rn`, and a second test uses weights that are not fp16-exact and compares extension against native.
4. **Routing is chaotic** (G491): one flipped expert changes tokens. Any reassociation anywhere upstream of a router
   is a token change, so every new kernel sits in the byte_identical tier against the reference or it is not merged.
5. **Thread count on the CPU expert path** must not change the combine order. The 30B tests cover it
   (`tests/test_ne1_adaptive.py`); the KAT tiny model is added to them.
6. **Transient state.** The cache placement is transient; the output must not depend on it. It does not today
   (`moe.ne1` is byte_identical to all-CPU); the KAT tests assert the digests at three cache sizes.

## 3. Work packages

Order is dependency order. "CPU" = no CUDA opened (the test runs with `CUDA_VISIBLE_DEVICES=''`, as
`tests/conftest.py:13-26` arranges). "Lock" = under `tools/measuring_lock.py`. Tiny-model GPU tests take seconds
[estimate] and are folded into one locked run per package; timed rows are only in P12. Every package ends with
`tools/tier1.py research/n5/tier1/q35-pN.json` and a Codex review. Every package that adds or selects a kernel (P5 to
P10) also carries, in that same spec: `tests/test_dispatch_table.py`, the tiny model added to
`tests/test_dispatch_kernels.py` (which kernels actually launch), and the memcheck smoke on the tiny model.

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
- Start here: the failing tests for `allocations()` (KV on attention layers, the `state` group, the DeltaNet
  scratch, RoPE rows cut to max_len), then `ne1_fit` at cap 3,600 MiB and 16 rows must return 1,114 blocks
  (section 4.2; superseded, G548: the code's model returns 1,116 [calc], see the restatement there). Only then
  `decode_token`.
- Changes: `shape()` learns layer types; `allocations()` sizes KV by attention layers (`:293`), adds a `state`
  group and the DeltaNet scratch (widths from the config); `elastic_blocks` (`:339`) the same; `decode_token` (`:138-157`) stops assuming an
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
  replace GEMV inputs by the INT8 per-chunk quantiser, (c) round the conv window and the gated-norm output to fp16,
  (d) round each RoPE product to fp16 as `native/ops.cu:43-45` does.
  Score delta-NLL and KL on the held-out set used for G516, each hook alone and all together.
- Decides Q1 and Q2. No engine code. If (b) or (c) fails its threshold, P7 and P8a / P8b take fp32 inputs for that edge
  and the prediction in section 4 is redone before any kernel is written.
- Prediction [estimate]: all hooks together cost less than the 0.026 nats that the all-default widths cost [measured,
  S2]; this is the hypothesis, not a result.

**P4. Header parse before device selection, `requires`, CPU-layout offsets. CPU.**
- Files: `native/engine_load.cu`, `native/engine.h`, `native/carthage_native.cpp`, `docs/FORMAT.md`.
- Today the parse follows `cudaSetDevice` (`native/engine_load.cu:21`), so no refusal can be tested without a device.
  The parse, every header refusal and the offset map move into a function that runs before device selection;
  `carthage-native header FILE` calls only that. This is what makes the package CPU-only and it closes G510's gap
  (native refusal tests without CUDA).
- Tests first, `tests/test_native_q35_header.py`, all with `CUDA_VISIBLE_DEVICES=''`:
  - the tiny file and the real file print their config;
  - an extra `requires` entry is refused by name; a file that sets `partial_layers` is refused by name;
  - `raw_off_` follows the index map of section 1; a tiny file built with asymmetric, distinct part sizes makes the
    identity copy `raw_off_[i] = offs[i]` fail the test;
  - `moe_sym_` equals `moe.symmetric` from the header; a file whose `moe.layout` is "cpu" but whose `requires` lacks
    `moe_cpu_slots` (or the reverse) is refused;
  - the RoPE sidecar is refused for this family;
  - the header output for the shipped families is unchanged.
- Dispatch: none. VRAM: none.

**P5. f32 weights: norm, float rows, shared gate, RoPE tables. Lock (short).**
- Files: `kernels/carthage_norm.cu`, `kernels/carthage_moe.cu`, `native/ops.cu`, `native/engine_internal.h`,
  `native/engine_load.cu` (f32 norms, router, `sh_router`, f32 RoPE `[rows >= max_len, rotary_dim]`, only max_len
  rows uploaded), `native/engine_forward.cu` (`norm_quant` not taken for f32 gains),
  `kernels/carthage_qlinear_ops.cpp` (extension ops accept f32 weights; fp16 only today, `:281-284`, `:424-447`).
- Templates on the weight type: `rms_norm_kernel`, `moe_logits_kernel` and `gate_sigmoid_kernel` each keep their own
  reduction; the last two are not merged. f32 instantiations pin `__fmul_rn` / `__fadd_rn`.
- The fused norm + quantiser kernels (`kernels/carthage_qlinear.cu:202-349`) are not templated in stage 4: the new
  entry `norm.f32_gain` selects the unfused norm then `quantize` whenever the gain tensor is f32.
- Tests first, `tests/test_q35_f32_weights.py`:
  - fp16-exact weights: the f32 instantiation returns the fp16 kernel's bytes (norm, logits, gate, RoPE);
  - weights that are not fp16-exact (the tiny file's router, below the fp16 subnormal range,
    `tests/test_q35_convert.py:84-85`, and a random f32 gain): extension output equals native output, and both are
    within fp32 tolerance of fp64;
  - RoPE with f32 tables equals `half(half(x*cos) + half(rot*sin))` computed in torch;
  - shipped families' digests unchanged.
- Dispatch: `norm.f32_gain` (byte_identical vs `norm.unfused`; `norm.rms_norm_quant` and `norm.add_quant.*` gain the
  predicate "gain is fp16"), `route.f32_rows`, `gate.f32_row`, `rope.f32_tables`.
- VRAM: router 80.0 MiB f32, gains 0.63 MiB, tables 12.0 MiB at 24,576 [calc]; inside the 1,086.1.
- Prediction [calc]: router read 2,097,152 B per layer, 83.9 MB per token; unfused norms add 81 launches per token
  (two norms per layer and the final one), 0.49 ms at 6 us [estimate]. That cost is in the range of section 4.1.
  (G541: the norm launches are inside the 24 launches per layer of section 4.1's restatement, not an addition to 734.)

**P6. Layer types, KV on attention layers, state buffers, rollback refusal. Lock (short).**
- Files: `native/engine.h` (`LayerW` type, state members), `native/engine_load.cu`, `native/engine_forward.cu`
  (dispatch per layer, mixer stubs that throw, `rollback`, `kv_digest`), `native/engine_moe.cu` (KV slab accounting).
- Tests first, `tests/test_q35_layout.py`:
  - the tiny model allocates K/V for 1 layer and state for 2; `kv_pos_bytes` equals attention layers x 2 x kv_heads x
    head_dim x 2;
  - `rollback(slot, n)` throws for 0 < n < length; `rollback(slot, 0)` zeroes S and the conv window;
  - `kv_digest` changes when one float of S or of the conv window changes;
  - shipped families report the same KV bytes and digests as before, and their rollback is unchanged.
- Dispatch: `mixer.attention`, `mixer.deltanet` (selection by `layer_types[i]`, numerics `reference`), `kv.attn_layers`.
- VRAM [calc]: KV 480.0 MiB instead of 1,920.0; state 62.8 MiB.

**P7. Attention for the family. Lock (short).**
- Files: `native/ops.cu` (rotated width R in `rope_kv_norm_body`; the NeoX partial path calls it and its copy goes),
  new elementwise gate kernel in `kernels/carthage_attention.cu` (in the extension already), `native/engine_forward.cu`,
  the reference in `runtime/`.
- Path forced, not inferred: `L.attn_gate` excludes every fused attention + quantiser launch and ORF1; PA2 is
  excluded for the family; PA1 (byte_identical) and the generic kernel remain.
- Tests first, `tests/test_q35_attention.py`: per-layer output native equals the reference; one 16-row call equals
  sixteen 1-row calls (PA1 against the decode kernel); a run with every D=128 knob set to 1 still takes the generic
  path and gives the same bytes; NeoX tiny digests unchanged after the merge; D=256, 16 over 2 heads on a synthetic
  layer equals the reference; against the float fixture within the Level B bound.
- Dispatch: `rope.partial_norm`, `attn.gate`; the generic entry gains the D=256 anchor; `attn.fp16.pa2` and the
  fused entries gain the predicate that excludes the family (G433).
- Prediction [calc]: 14,991,360 B + 2,048 B per cached position per layer; 8 launches per layer [estimate]; 10
  layers = 1.86 ms at context 4,096, 5.20 ms at 24,576, at 125.5 GB/s.

**P8a. DeltaNet input side: projections, gates, conv. Lock (short).**
- Files: new `kernels/carthage_deltanet.cu` (gates, conv + SiLU + L2), added to `setup.py:39-45` and to
  `MODEL_KERNELS` in `Makefile:15-20` with identical flags; extension ops; the reference; `native/engine_forward.cu`.
- Tests first, `tests/test_q35_deltanet_in.py`: beta, decay, q, k, v native equal the reference after 1, 2 and 40
  tokens; the conv window after n tokens equals the last 3 GEMV outputs; 16 rows equal sixteen 1-row calls; CPU:
  gates and conv against fp64 within tolerance.
- Dispatch: `dn.gates`, `dn.conv` (`reference`).
- Prediction [calc]: 13,893,632 B of weights per layer (qkv 8,912,896; z 4,456,448; a + b 524,288) + conv 131,072;
  4 launches [estimate].

**P8b. DeltaNet state side: step, gated norm, out projection. Lock (short).**
- Files: `kernels/carthage_deltanet.cu` (`dn_step`, gated norm), extension ops, the reference,
  `native/engine_forward.cu`.
- Tests first, `tests/test_q35_deltanet.py`:
  - CPU: the recurrence against fp64 on the fixture (tolerance); column independence (permuting value columns
    permutes the output);
  - Lock: S and the mixer output native equal the reference after 1, 2 and 40 tokens; split independence (16 rows in
    one call, sixteen calls, 5 + 11); two slots do not share state; against the float fixture within the Level B
    bound; the one-kernel microbench of Q4 in the same locked run.
- Dispatch: `dn.step`, `dn.gated_norm` (`reference`), launcher predicates on row count.
- VRAM [calc]: scratch from the config widths, under 2 MiB at 16 rows (2.0 MiB with the chunk rule).
- Prediction [calc]: 4,456,448 B of weights + 4,390,912 B of state traffic per layer and token; 3 launches
  [estimate]. P8a + P8b: 18,481,152 B + state, 35.5 M multiply-adds, 30 layers = 5.47 ms at 125.5 GB/s. The state
  traffic (2 MiB per layer, read and written) is the term most likely to miss; see Q4.

**P9. MoE for the family. Lock (short).**
- Files: `native/engine_load.cu` (CPU-layout blocks used in place), `native/engine_moe.cu`, the reference.
- Tests first, `tests/test_q35_moe.py`: routed ids, weights and the MoE block output native equal the kernel-backed
  reference (the float fixture's ids are compared separately and only as a precision-tier agreement rate); digests
  equal with the cache at 0, half and all blocks (extends `tests/test_ne1_adaptive.py`); thread counts 1 and
  physical give equal bytes; counters equal `tools/moe_route_stats.py adaptive()`.
- Dispatch: `moe.cpu_layout` (byte_identical vs the re-laid path), `xfer.moe` anchor for the direct block upload.
- VRAM [calc]: cache block 1,671,168 B, unchanged; host RAM 17,112,760,320 B pinned (15.94 GiB), no second copy
  because the file layout is the CPU layout.
- Prediction [calc]: per layer 3,776,512 B resident + 8 blocks routed; 5 + 6 launches, 2 syncs.

**P10. Serving safety without snapshots. Lock (short).**
- Files: `native/capi_dense.cpp`, `native/engine_forward.cu`.
- For a recurrent family: prefix reuse, warm and speculation are off (each call site of `rollback`,
  `native/capi_dense.cpp:141, 157, 534, 595, 628`, is unreachable or resets to 0); a new request resets S and the
  conv window; a cancelled request leaves a state that the next request resets.
- Tests first, `tests/test_q35_serving_state.py`: the same prompt twice in one process gives equal tokens and equal
  digests; a prompt after a cancelled one equals the same prompt on a fresh engine; a request that shares a prefix
  with the previous one is prefilled from 0 and equals a fresh engine; rejected speculative rows cannot commit state
  (speculation is refused by name).
- Dispatch: `reuse.recurrent_off` (byte_identical vs a fresh prefill). VRAM: none (snapshots are host-side, stage 6).
- Prediction [calc]: every request pays a full prefill; no decode effect.

**P11. Whole tiny model, then the first token of the real model. Lock.**
- Files: `tools/make_oracle.py` (learns the family through the reference), `native/carthage_native.cpp test`,
  `tests/test_native_q35_tiny.py`.
- Tests first: tiny tokens and raw fp32 logits native `==` reference; Level B against the float fixture.
- Real model, one locked run, cheap checks first: (1) header and load with the cache at 0 blocks, measured VRAM
  against P1 (must be within 15%); (2) the first token and its logits equal the reference; (3) 64 greedy tokens equal;
  (4) the same with the cache at the fitted block count.
- Preflight: the reference must hold the real model. It maps the experts read-only instead of pinning them (Q6).

**P12. Timed trace and routing dump. Lock, host quiet.**
- One queue: noise floor, tok/s and per-token split at contexts 4,096 and 24,576, nsys launch and sync counts
  (against 966 per token with no resident block and 1,206 with one in every layer [calc], section 4.1's
  restatement), peak VRAM, the route dump and its hit rate against the replay. The queue and its prediction:
  `research/n5/results/n35/p12/`.
- Calibration: the per-token split by layer type plus the launch and sync counts fit `fixed_ms`, `launch_us` and the
  resident rate for this model; section 4.1's range collapses to one row and `tools/carthage_cost/moe.py` takes the
  fitted values.
- Predicted vs measured recorded for every row of section 4. A miss above 15% drills down by layer type first.

## 4. Predictions

### 4.1 Decode [calc]

The text and tables below are the prediction as written before the engine existed. Its launch counts (734, 81, 440),
construction H and the block count 1,114 are superseded (G541, G548): the restatement at the end of this section
holds the figures of the code's model today.

The cache holds 1,114 blocks (section 4.2), not 1,028. The time outside the CPU experts cannot be pinned from one
30B fit point, so it is given as three constructions:

- **L, the form of `tools/carthage_cost/moe.py`:** `fixed_ms + launches x launch_us + syncs x sync_us`, no byte term.
  3.6 + 440 x 0.006 + 80 x 0.020 = 7.84 ms (`moe.py`'s own counting basis: MoE launches only, `L*5 + n1*6`; on the
  30B it gives 3.6 + 2.8 = 6.4 ms against 6.28 measured). It ignores that KAT reads 1.72x the 30B's resident bytes.
- **C, the form of `q35_decode_model.py`:** `B_res / R_res + c_ne1 x layers`, R_res = 125.5 GB/s fitted on the 30B's
  whole remainder (`q35_decode_model.py:114-115`: launches, syncs and the fixed part are inside it). 10.79 + 2.66 =
  13.45 ms.
- **H, C plus a per-launch term for the launches beyond the 30B's 288:** 13.45 + (734 - 288) x 0.006 = 16.13 ms. The
  two counts are on different bases (734 is every launch of a KAT token [calc from per-layer estimates, including the
  81 unfused norms' share]; 288 is the 30B's MoE launches only), so H double counts and is an upper bound.

`t = t_outside + max(B_miss / R_cpu, B_hit / R_vram)`; the CPU side is always the larger.

Inputs:

| Input | Value | Label |
|---|---|---|
| Weights read per token (resident, RoPE tables cut to 24,576 rows) | 1,138,870,784 B | calc from the header |
| State read + write | 2 x 65,863,680 B | calc |
| KV read | 20,480 B per cached position | calc |
| Routed expert bytes | 40 x 8 x 1,671,168 = 534,773,760 B | calc |
| Hit rate at 1,114 blocks, margin 3, half-life 128 | 0.4326 (10 tasks, 12,525 output tokens); 0.4459 (3 tasks, 4,447 output tokens) | measured (replay of `routes10.npz`, `routes.npz`) |
| Hit rate at 1,028 blocks, for comparison | 0.4146 (10 tasks); 0.4275 (3 tasks) | measured (replay) |
| R_res | 125.5 GB/s | calc, fitted on the 30B |
| R_cpu | 17.37 GB/s | measured on the 30B |
| R_vram | 159.9 GB/s | calc |
| launch_us, sync_us, fixed_ms | 6.0, 20.0, 3.6 | estimate, estimate, calc (`moe.py:59-63`) |
| Served / bare | 0.89 to 0.94 | measured on the 30B |
| llama.cpp on KAT | 18.92 tok/s | measured |

Result at 1,114 blocks, 10-task hit rate 0.4326 (CPU experts 17.47 ms):

| Context | Construction | Outside the CPU experts | Total | Bare tok/s |
|---|---|---|---|---|
| 4,096 | L | 7.84 ms | 25.31 ms | 39.5 |
| 4,096 | C (central) | 13.45 ms | 30.92 ms | 32.3 |
| 4,096 | H | 16.13 ms | 33.60 ms | 29.8 |
| 24,576 | L | 10.46 ms | 27.93 ms | 35.8 |
| 24,576 | C (central) | 16.79 ms | 34.26 ms | 29.2 |
| 24,576 | H | 19.47 ms | 36.94 ms | 27.1 |

- Stated prediction: 32.3 tok/s bare at context 4,096, range 29.8 to 39.5; 29.2 at 24,576, range 27.1 to 35.8.
  Served, central: 28.8 to 30.4 tok/s at 4,096 (1.52 to 1.61x llama.cpp); 26.0 to 27.4 at 24,576 (1.37 to 1.45x).
- With the 3-task hit rate 0.4459 the central row is 30.51 ms, 32.8 tok/s. The 10-task figure is the one to hold the
  engine to.
- The range is wider than 15%, so the model is not yet a model for this family: P12's split by layer type and its
  launch and sync counts calibrate `fixed_ms`, `launch_us` and the resident rate, and the 15% rule applies from the
  calibrated row on.
- The 24,576 rows add 419.4 MB of KV reads: 3.34 ms at R_res (C, H), 2.62 ms at R_vram (L).
- Bottom-up by block (table in section 3) gives 10.68 ms resident at 4,096 at R_res; the 0.10 ms difference is the
  RoPE tables, which the top-down figure counts as read whole.
- Uploads: 3.10 to 3.32 blocks per token [measured replay] = 5.18 to 5.54 MB over PCIe, 0.82 to 0.88 ms at 6.32 GB/s
  [measured rate] on the second stream; not in the sum because it overlaps the CPU experts. Q5 checks that.
- About 55% of the central token is CPU expert time. Nothing in stage 4 moves it; the cache size does.

**Restated 2026-11-18 (G541), before P12's timed queue.** Regenerated, not edited by hand:
`python3 -B research/n5/results/n35/decode_model/q35_decode_prediction_p1.py` reads the two headers and
`tools/carthage_cost/moe.py` as it stands and writes `q35_decode_prediction_p1.json` beside it (keys
`launches_and_syncs`, `decode`, `vram_24576.as_the_drivers_load`).

| Per pass | Launches | Event waits | Label |
|---|---|---|---|
| Decoded token, no resident block | 966 (24 per layer + 6) | 40 | calc (`moe.decode_token`) |
| Each layer holding at least one resident block adds | 6 | 1 | calc |
| Decoded token, a resident block in every layer | 1,206 | 80 | calc |
| 20-row prefill pass | 1,414 | 80 | calc (`moe.prefill_pass`) |
| The tiny model: token / token with every block resident / 20-row pass | 78 / 96 / 110 | 4 / 7 / 1 (+ 7 stream) | measured (nsys, P11) |
| The plan's first count of every launch; the record before G541 | 734; 814 | - | estimate, superseded |

Per layer [calc, measured on the tiny model]: the mixer 8 (attention and DeltaNet alike; the first estimates were
lower), the MoE block 12, two norms and two adds; 6 per token outside the layers. The engine adds one event wait
(staging) and one stream wait per token to `decode_token`'s count (P11: 41 or 81 event waits, 1 stream wait).

| Context | Construction | Outside the CPU experts | Total | Bare tok/s | Was |
|---|---|---|---|---|---|
| 4,096 | L (760 MoE launches, 80 waits: 3.6 + 760 x 0.006 + 80 x 0.020) | 9.76 ms | 27.23 ms | 36.7 | 7.84 ms, 39.5 |
| 4,096 | C (central; no launch term) | 13.44 ms | 30.91 ms | 32.4 (32.3 above: rounding) | unchanged |
| 4,096 | H (13.44 + (1,206 - 288) x 0.006) | 18.95 ms | 36.42 ms | 27.5 | 16.13 ms, 29.8 |
| 4,096 | p1 (the record's fourth construction) | 11.56 ms | 29.03 ms | 34.4 | 10.73 ms, 35.5 |
| 24,576 | L (the record's: no byte term) | 9.76 ms | 27.23 ms | 36.7 | 10.46 ms with the KV read, 35.8 |
| 24,576 | C (central) | 16.79 ms | 34.25 ms | 29.2 | unchanged |
| 24,576 | H | 22.29 ms | 39.76 ms | 25.2 | 19.47 ms, 27.1 |
| 24,576 | p1 | 14.18 ms | 31.65 ms | 31.6 | 13.35 ms, 32.4 |

- All rows [calc] at 1,206 launches (every layer resident), hit rate 0.4326 [measured replay at 1,114 blocks], CPU
  experts 17.47 ms. L at 24,576 with this section's 2.62 ms of KV reads added is 12.38 ms, 33.5 tok/s [calc].
- Stated prediction for P12: central 32.3 tok/s bare at 4,096 and 29.2 at 24,576 (unchanged: C holds no launch
  count); range 27.5 to 36.7 at 4,096 and 25.2 to 36.7 at 24,576 (superseded: 29.8 to 39.5 and 27.1 to 35.8).
- Not restated: the hit rate at the engine's own block count. The engine holds 1,348 blocks with the elastic K / V
  slab [measured, P11] against the 1,114 of the replay; P12 replays its route dump at the measured count.

### 4.2 VRAM at context 24,576, one slot [calc]

Method: `tools/carthage_cost/moe.py allocations()` for this header at 16 rows, with the three changes P1 makes (KV
on the 10 attention layers, a `state` group, DeltaNet scratch from the config widths, RoPE rows cut to max_len), the
2 MiB chunk rule of `tools/vram_model_bpts.py cost()`, then the `ne1_fit` rule (`moe.py:310`): the largest block
count whose total leaves 64 MiB under the cap. Cap 3,600 MiB (the `cap_mib` every n30 to n35 result file records; the
device reports 3,904,372,736 B = 3,723.5 MiB [measured, `tools/hardware_profiles`]).

| Group | Raw | With the chunk rule |
|---|---|---|
| Resident weights (RoPE rows cut to 24,576) | 1,086.1 MiB | 1,088.0 MiB |
| KV, fp16, 10 attention layers | 480.0 MiB | 480.0 MiB |
| DeltaNet state (S 60.0 + conv window 2.8) | 62.8 MiB | 62.0 MiB |
| DeltaNet scratch, 16 rows | 0.7 MiB | 2.0 MiB |
| Cache, 1,114 blocks (+ its tables) | 1,775.4 MiB | 1,778.0 MiB |
| Scratch, MoE ring and staging, tail (the 30B's allocation list: estimate for KAT, G436) | - | 72.0 MiB |
| CUDA context | 53.9 MiB [measured, fallback constant] | 53.9 MiB |
| Total | - | 3,535.9 MiB (0.1 MiB above the 64 MiB margin) |

- **Block count: 1,114** at 16 rows. At 512 rows of scratch it is 1,057; with one device-side state snapshot it would
  be 1,075 (not chosen: snapshots are host-side). With the full 3,723.5 MiB less a 16 MiB reserve it would be 1,180.
- The 1,028 of `research/n5/results/n35/sens/q35_s3.py:44-47` came from a back-derived 3,268.3 MiB budget that held
  the four groups only (resident, KV, state, cache). It is replaced by this fit; the engine itself measures at load
  (`Engine::expert_fit`), and P11 step 1 compares that measurement with this table.

**Restated 2026-11-18 (G548).** The table above is the 16-row list; the drivers build 512 scratch rows
(`native/carthage_native.cpp`, `Engine(.., 512, ..)`), and the code's model today gives 1,116 blocks at 16 rows, not
1,114 (the 1,114 held 2 MiB of DT1 scratch the loader does not allocate at head_dim 256). From the same generator
(`vram_24576.as_the_drivers_load` and `rope_cut_to_max_len`):

| Group, with the chunk rule | 16 rows [calc] | 512 rows, as loaded [calc] |
|---|---|---|
| Resident weights | 1,088.0 MiB | 1,088.0 MiB |
| KV | 480.0 MiB | 480.0 MiB |
| DeltaNet state | 64.0 MiB | 64.0 MiB |
| Scratch | 8.0 MiB | 32.0 MiB |
| DeltaNet scratch | 2.0 MiB | 40.0 MiB |
| MoE ring and staging | 58.0 MiB | 88.0 MiB |
| CUDA context [measured, fallback constant] | 53.9 MiB | 53.9 MiB |
| Total without the cache | 1,753.9 MiB | 1,845.9 MiB |
| Cache blocks by the fixed layout (`ne1_fit`) | 1,116 (1,782.0 MiB) | 1,059 (1,690.0 MiB) |
| Total with the cache | 3,535.9 MiB | 3,535.9 MiB |

| As loaded, max_len 24,576, one slot | Predicted [calc] | Measured (P11, device memory above idle) | Miss |
|---|---|---|---|
| Without the cache (+ 10 MiB of eagerly loaded modules [measured, G539]) | 1,855.9 MiB | 1,888 MiB | +1.7% |
| With the cache | 3,545.9 MiB | 3,578 MiB | +0.9% |
| Blocks by the fixed layout | 1,059 | 1,060 | +1 block |
| Resident blocks with the elastic K / V slab at 1,024 rows (`elastic_blocks`) | 1,347 | 1,348 | +1 block |

- Superseded: 1,114 blocks at 16 rows (1,116), 1,057 at 512 rows (1,059), the 0.7 / 2.0 MiB DeltaNet scratch row and
  the 72.0 MiB scratch row as what loads (160.0 MiB at 512 rows).
- The measured fit ran with 1,690 MiB of room given to `Engine::expert_fit` (`CARTHAGE_TEST_EXPERT_FIT_MIB`), not
  under this table's cap.
- The scratch line is the weakest: it is the 30B's list, which includes a 32-block ring (51.0 MiB) and AS1 / DT1
  scratch that KAT does not use.

## 5. Open questions and the measurement that settles each

| # | Question | Measurement |
|---|---|---|
| Q1 | Do the fp16 residual, INT8 GEMV inputs and the fp16 edges inside the DeltaNet mixer keep quality? | P3: delta-NLL and KL per hook and combined on the G516 held-out set, CPU |
| Q2 | What is the Level B threshold? | The kernel-vs-float gap recorded for the 30B at its gate, read from the register and results; the KAT bound is that figure per layer count, fixed in the P3 README before the run. Answered by P3 (G529): per-layer on shared inputs, local step 3.6e-4 to 5.6e-4; end to end 0.05 nats on output tokens |
| Q3 | Which of L, C, H (section 4.1) describes a model that is 75% DeltaNet layers? | P12 per-token split by layer type; nsys launch and sync counts against 966 and 1,206 [calc] (734 and 81: superseded, G541); the fit of `fixed_ms`, `launch_us` and the resident rate |
| Q4 | What does the 2 MiB-per-layer fp32 state cost per token (read, rank-1 update, write)? | ncu on `dn_step` in P12; before that, a one-kernel microbench under the lock in P8b's run |
| Q5 | Do block uploads overlap the CPU experts or delay the next token? | P12 trace of the second stream against the wait flag |
| Q6 | Can the Python reference hold the real model beside the page cache? | Dry run of the reference load with mapped experts, CPU only, RSS recorded, before P11 |
| Q7 | Is the hit rate 0.43 to 0.45 at 1,114 blocks real in the engine? (The engine holds 1,348 [measured, P11]: replayed at that count.) | P12 route dump replayed through `tools/moe_route_stats.py`; counters must be equal |
| Q8 | Fuse the gated norm into `dn_step`, and the gates into one launch? | Paired A/B after P12, byte_identical tier, only if Q3 shows launches matter. The same for templating the fused norm + quantiser on the gain type (81 launches per token) |
| Q9 | Would an fp16 router (40 MiB, 25 more blocks) pay? | Not before stage 4 passes; it is a numerics change against G491: routed-id agreement and delta-NLL on CPU first |

## 6. Risks and the minimal path

Risks:
1. **No reference, so no gate.** If the kernel-backed reference slips, stage 4 has nothing to be byte-identical to.
   Mitigation: each kernel package (P5, P7, P8a, P8b, P9) lands its extension op and reference call with the kernel, and the
   float fixtures bound the pair from outside.
2. **Level B fails** (Q1): the fp16 / INT8 convention costs too much on a recurrent mixer that integrates error over
   the whole context. Found on CPU in P3 before any kernel exists; the fallback is fp32 inputs on the failing edge.
3. **A silent mis-read or a silent slow path.** CPU-layout slots decoded as GPU packing; KV allocated for 40 layers;
   a prefill chunk above 16 rows; a rollback that keeps a stale state. Each has a test that fails on it (P4, P6, P8b, P10).
4. **The state term misses the prediction** (Q4) and DeltaNet layers run below the bandwidth floor.
5. **Host memory**: 15.94 GiB pinned experts plus the reference's copy on the real model (Q6).
6. **Compile-flag drift** between the extension and the native build breaks Level A without any logic error.

Minimal path to "first token equal to the oracle on the real model": P2 -> P4 -> P5 -> P6 -> P7 -> P8a -> P8b -> P9 ->
P11 steps 1 and 2, with every fused fast path off, the cache at 0 blocks (all experts on the CPU), one slot, a short
prompt. P1 runs beside P2 (the VRAM check in P11 needs it); P3 runs on the CPU while P4 to P6 are written and must
report before P7. P10 is not on the path to the first token but precedes any served run; P12 is not on the path.

## 7. Findings for the register (not yet in `research/n5/FIXES.md`; this task was read-only)

1. No kernel-backed reference for the family: `runtime/engine.py:718` refuses it and `FloatOracle` is torch, so the
   stage 4 gate has nothing to compare against yet.
2. `native/engine_load.cu:158-172`: a CPU-layout expert file passes every layout check; `moe.layout` is never read.
3. fp16-only weight paths against an f32 file: `native/engine_load.cu:367, 448, 506`;
   `kernels/carthage_qlinear_ops.cpp:281-284, 424-447`.
4. `tools/carthage_cost/moe.py:138-157`: router bytes assume fp16; no DeltaNet or state terms (KV part is G436).
5. `research/n5/results/n35/sens/q35_s3.py:104-110`: the 1,028-block figure assumes RoPE rows cut to max_len; the
   loader uploads the whole arena (`native/engine_load.cu:208-233`).
6. The 3,268.3 MiB budget holds no scratch (72 to 124 MiB [calc]) and no context (extends G518); `ne1_fit` at cap
   3,600 MiB gives 1,114 blocks, not 1,028 (1,116 from the code today, G548).
7. Hit rate at 1,028 blocks is 0.4146 on 10 tasks against 0.4275 on 3 (0.4326 and 0.4459 at 1,114); the decode
   model's central row uses 3 tasks.
8. Two partial-rotation implementations after stage 4 unless merged: `native/ops.cu:57-82` and `:99-149`.
9. `kernels/carthage_qlinear.cu:1399, 1529-1552`: rows above 16 are not bit-equal to the GEMV; for a family with
   chaotic routing the 16-row prefill cap is a correctness bound and is not stated anywhere.
10. `native/engine_load.cu:67-70`: `intermediate` must be >= 64 and a multiple of 64 even when every layer is MoE.
11. `native/engine_forward.cu:150-156`: `rollback` only lowers `lens_`; a recurrent family would continue from the
    wrong state at `native/capi_dense.cpp:141, 157, 534, 595, 628`.
12. `native/engine_load.cu:21`: `cudaSetDevice` precedes the header parse, so no header refusal is testable without a
    device (the native half of G510).
13. `native/engine_forward.cu:248-259` and `kernels/carthage_qlinear.cu:202-349`: the default norm path is the fused
    norm + quantiser with fp16 gains; three copies of the norm arithmetic (`:232` says "copied (not shared)").
14. `research/n5/results/n35/decode_model/q35_decode_model.py:114-115` against `tools/carthage_cost/moe.py:59-63`:
    two models of the time outside the CPU experts (a fitted byte rate; fixed + launches + syncs) that differ by
    5.6 ms on KAT [calc].

## Review, 2026-11-17

An independent review returned "needs changes". Each point was checked against the code before the plan was edited.

Blockers:
1. **Rollback with recurrent state: confirmed.** `native/engine_forward.cu:150-156` only lowers `lens_`; the call
   sites are `native/capi_dense.cpp:141, 157, 534, 595, 628`; `kv_digest` is at `native/engine_forward.cu:1112`.
   Changed: section 0 item 5, a "Rollback, reuse, digest" inventory row, a third trap, P6 (rollback throws, digest
   hashes S and the conv window), new package P10 (reset between requests, cancel, reuse / warm / speculation off).
   Snapshots are stated as host-side (parent plan stage 6): 62.8 MiB of host RAM each, none in the VRAM table; a
   device-side snapshot would cost 39 blocks (1,075 instead of 1,114; both at the superseded 16-row count, G548).
2. **`raw_off_` is not the header `offs`: confirmed.** `native/engine.h:384-386` and `native/engine_load.cu:547-555`
   against `tools/carthage_cost/moe.py:78-81`. The map and KAT's nine values are in section 1; `moe_sym_` comes from
   `moe.symmetric` (the scan at `native/engine_load.cu:536-546` reads GPU-packed offsets); P4 has a test that fails
   on the identity copy.

Should-fix:
- **`norm_quant` omitted from P5: confirmed** (`native/engine_forward.cu:248-259`, called at `:281-283`). Changed:
  fusion off for f32 gains by the dispatch entry `norm.f32_gain`; cost 81 launches, 0.49 ms [estimate], in the range.
- **Two reduction trees: confirmed** (`kernels/carthage_moe.cu:187-198` stride 32 + shuffle tree; `:273-286` stride
  256 + shared-memory tree). Changed: two templates, `route.f32_rows` and `gate.f32_row`; the DeltaNet gates use the
  first.
- **Contraction with f32 weights: confirmed** (the exactness argument holds only for fp16 x fp16;
  `kernels/carthage_qlinear.cu:320`). Changed: `__fmul_rn` / `__fadd_rn` pinned, a test on weights that are not
  fp16-exact, and the RoPE rounding stated (`native/ops.cu:43-45, 140-142`).
- **`native/ops.cu` not in the extension: confirmed** (`setup.py:39-45`). Changed: section 0 lists the torch
  re-expressions; P8a adds the new file to `setup.py` and `Makefile:15-20`.
- **Identity gate convention: confirmed.** Changed: section 0 item 2; P9 compares ids against the kernel-backed
  reference.
- **Prefill attention kernels: confirmed** (`native/engine_forward.cu:415-418`). `dispatch.json`: `attn.fp16.pa1`
  byte_identical, `attn.fp16.pa2` reassociation and default on. Changed: PA2 off for the family by predicate; a
  16-row against 1-row test in P7.
- **Force the unfused path: confirmed** (`kernels/carthage_attention.cu:682` refuses only by D). Changed: an explicit
  `!L.attn_gate` predicate and a test with the D=128 knobs on.
- **RoPE loader and sidecar: confirmed.** Changed: P5 loads f32 `[rows >= max_len, rotary_dim]`; P4 refuses the
  sidecar for the family.
- **Decode prediction: partly confirmed.** R_res does hold launches (`q35_decode_model.py:114-115`), and the
  prediction is now a range with a per-launch form and `fixed_ms`. Two details of the point are wrong: `fixed_ms`
  was not absent from the earlier figure (it is inside the fitted remainder, same lines), and "734 against about
  288" compares every KAT launch with the 30B's MoE launches only (`tools/carthage_cost/moe.py:59-63`: 288 = 48 x 5 +
  8 x 6), so the 3 ms is an upper bound (construction H), not an unmodelled term. P12 calibrates. (734 is
  superseded by 966 / 1,206, G541: H is 18.95 ms, section 4.1's restatement.)
- **VRAM and block count: confirmed.** Recomputed with the `ne1_fit` rule: 1,114 blocks at cap 3,600 MiB with the
  64 MiB margin (1,116 from the code today and 1,059 at the 512 rows the drivers build, G548); the decode prediction is restated at that count with replayed hit rates.
- **Packages: confirmed.** P8 split into P8a / P8b; dispatch-kernel and sanitizer checks in every kernel package;
  P4 moves the parse before `cudaSetDevice` (`native/engine_load.cu:21`) and stays CPU-only.
- **Widths from the config: confirmed.** Changed in the inventory, P1, P8b.

Nits, all confirmed and fixed: the generic attention call is `native/engine_forward.cu:433`; the unfused o
projection is `:453`; `kernels/carthage_attention.cu:406-416` is `launch_decode_attention_ext` (kv1 is `:632-642`);
`kernels/carthage_norm.cu:113-122` is the opt-in ILV launcher; a `partial_layers` refusal test is in P4.
