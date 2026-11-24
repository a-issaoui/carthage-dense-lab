# N5 G208 stage 1: the tests-first step (2026-11-11)

This step writes the tests of research/n5/plans/2026-11-11_g208_stage1_design.md before the engine change. The tests
follow the design's test list (I.1-I.7), its writer / reader matrix (A), the traceability table R1-R12 (J), the
Decisions section and the Codex round 3-6 dispositions. No engine code changed. Labels: [measured] = run on this tree
on 2026-11-11, [calc] = arithmetic.

## Convention

There was no repo convention for not-yet-implemented tests, so this step adds one: `tests/g208_pending.py`.
- A pending test first checks that the code it needs exists: a symbol, knob, mode or header the design names.
- If that code is missing, the test raises `G208Pending`.
- `pending` = `pytest.mark.xfail(strict=True, raises=G208Pending, reason="G208 stage 1 not implemented")`. Only that
  exception counts as the expected failure.
  - Any other exception is a real failure.
  - A pending test that passes (XPASS) also fails the run, so the commit that implements a test removes its marker.
- Native tests:
  - `build/test_kv_layout` is host-only. Each section is guarded by `__has_include` of its new header and prints
    `NOT IMPLEMENTED` (exit 3) until that header exists. It builds today and is in `make tests`.
  - `build/test_dt1_g208` uses today's launchers and is in `make tests`.
  - `build/test_bpts_kv8v_ref` and `build/test_kv8_rows_ref` need the stage-1 kernels. They have Makefile targets but are
    not in `make tests`.
  - Neither of the first two runs in `make test`: the pytest wrappers run them.

## Files

| file | what |
|---|---|
| tests/g208_pending.py | the marker, `require()`, shared paths |
| tests/test_bpts_kv8v_host.py | CPU: KvLayout, dt1_parts, score_row (via build/test_kv_layout); source checks for one implementation |
| tests/test_bpts_kv8v_vram.py | CPU: the VRAM model in the G.1 order, G233, the G.2 ledger |
| tests/test_bpts_kv8v_dispatch.py | CPU: dispatch.json KV8V entries + knob registry; GPU: nsys kernel names per family |
| tests/test_bpts_kv8v_knobs.py | GPU, tiny models: T-REFUSE, parse once, T-LIFE, fault injection, certified knob vector |
| tests/test_bpts_kv8v_kernels.py | GPU: wrappers of the three native tests, compute-sanitizer |
| tests/test_bpts_kv8v_engine.py | GPU, 7B: fp16 rollback, K3 == K0 per position, admission, tails, T-STALE, T-PF, RoPE, ring span, probe, multi-slot |
| tests/test_bpts_kv8v_quality.py | GPU, 7B: G236 NaN in ppl / ppllong / specplain, with controls |
| native/test_kv_layout.cpp | host: layout / parts / score sections |
| native/test_dt1_g208.cu | rows / ref / attn_only / mixed_null |
| native/test_bpts_kv8v_ref.cu | write (T-W) / ring (T-RING) / draft (T-DRAFT) |
| native/test_kv8_rows_ref.cu | family B kv8-rows vs decode_attention_kv8 |
| Makefile | the four targets; test_kv_layout and test_dt1_g208 added to `tests` |
| tests/test_bpts_abi_guards.py | `tiny()` gains hidden / heads / kv_heads / head_dim keywords; the default file is byte-identical (checked) |

## Interfaces the tests assume (the design leaves them open; review before implementing)

| # | interface | used by |
|---|---|---|
| I1 | `native/kv_layout.h`: `carthage::KvLayout` exactly as D.1 + `static KvLayout make(L, slots, KVH, N, D)`, which throws on overflow, D % 32, N > INT_MAX / D or a dimension < 1. engine_bpts.h includes it (D.1 said engine_bpts.h; a host-only header is needed for the host test and the lint) | host, kv8v_ref |
| I2 | `native/dt1_parts.h`: `struct Dt1Parts { int PS, PL, MINPOS; }; Dt1Parts dt1_parts(int sms, int bps, int KVH, int minpos_override)` (global namespace, like dt1_rule.h) | host |
| I3 | `native/bpts_score.h`: `carthage::RowScore { double nll; int argmax; } score_row(const float*, int V, int32_t target)`, ppllong's arithmetic; throws "non-finite logit" and on a target outside [0, V) | host, quality |
| I4 | bpts.cu: `launch_rope_kv_ring(..., cudaStream_t st, bool perm)` / `launch_rope_kv_ring_rows(..., st, bool perm)`; `launch_draft_attention_gqa_kv8v(q, k, v8, vs, kr, vr, pos, split, part, out, H, KVH, Tmax, R, D, scale, st)` (slot base pointers); `launch_draft_attention_rows_kv8v(q, k, v8, vs, kr, vr, pos, split, slot, out, M, H, KVH, Tmax, R, D, scale, st)` (cache base pointers) | kv8v_ref |
| I5 | carthage_attention.cu: `launch_decode_attention_rows_kv8(q, k, v, ksc, vsc, slot, pos, out, M, H, KVH, Tmax, D, scale, k8, st)` | kv8_rows_ref |
| I6 | the C.3 contract lives in launch_decode_attention_dt1_quant and names `attn_only` | kernels |
| I7 | startup lines `BPTS KV8V: family A\|B, SMs n, bps n, PS n, PL n, MINPOS n` (F.2) and `BPTS knobs: {json}`. The JSON keys include at least kv, family, dt1_pg, max_len, slots, lo_mb, draft_graph, prebuild_graphs, graph_limit_mib, pf_overlap, v1, zero_copy, ger, stream_layers, draft_vocab_n | knobs, dispatch |
| I8 | `CARTHAGE_BPTS_CERT=path`: JSON `{"certified": [{"max_len", "knobs"}]}`, read at init; a memory-increasing deviation at that max_len is refused, naming the key | knobs |
| I9 | knob registry: CARTHAGE_BPTS_KV (candidate, default fp16), CARTHAGE_BPTS_ATTN (test), CARTHAGE_TEST_DMALLOC_FAIL (test), CARTHAGE_TEST_NAN_LOGITS (test); a field `bpts_memory` on every CARTHAGE_* getenv of the 7B's sources | dispatch, knobs, quality |
| I10 | `carthage-bpts kvtest MODEL MAX_LEN`: a JSON-lines test driver (ops prefill / prefill_verify / verify / generate with per-position digests / reset / poison_stale / state (len and every cache byte, one digest) / chain / chains with state digests / kvdump with pre-RoPE rows / family; spelled out in the docstring of tests/test_bpts_kv8v_engine.py) | engine |
| I11 | `carthage-bpts kvprobe MODEL` -> JSON {sms, bps, PS, PL, MINPOS, families} (H.2 Q2) | engine |
| I12 | `CARTHAGE_TEST_NAN_LOGITS=r:i`: a NaN at vocab index i (default 0; the tests use 0, V / 2, V - 1) of the r-th logits row (prefill + verify rows from 0), on the device before the argmax | quality |
| I13 | dispatch.json ids `bpts.kv8v.{prefill.writer, prefill.attention.pa2, verify.attention.kv8, verify.attention.kv8_rows, verify.attention.dt1, draft.ring_perm, draft.attention.gqa, batch.draft_attention_rows}`. Numerics: precision for the V quantisation and the draft variants, reassociation for DT1 / PA2, byte_identical for PERM and kv8-rows (B.2) | dispatch |
| I14 | vram_model_bpts: `allocations / predict(..., kv="fp16"\|"kv8v", dt1_parts=PG, pf_overlap=True)`. Groups: "kv" (3 slabs), "pf_ov" (after misc), "dt1" (after draft_vocab) | vram |

## Test -> requirement

Status: **pass** = runs and passes today [measured]; **xfail** = pending (fails with G208Pending today); **not run** =
written, too long for this step's short GPU runs.

| test | pins | design / R / matrix row | status |
|---|---|---|---|
| host::test_kv_layout_offsets_and_refusals | first / last / hand-formula offsets at (28, 3, 4, 13,696, 128), (3, 2, 1, 130, 64), (28, 1, 4, 10,240, 128); rows disjoint and in bounds; SIZE_MAX, N > INT_MAX / D, D % 32 and non-positive dimensions refused; slot_s == slot_kv / 32 | I.1 T-LAYOUT, D.1, R3 C3 | xfail |
| host::test_dt1_parts_rule | PS / PL / MINPOS on the GTX 1650 (P 3 at bps 1, 7 at bps 2) and synthetic GPUs, the override | C.5, G231, correction c | xfail |
| host::test_both_engines_call_the_one_dt1_part_rule | dt1_parts( in both engines; the inline PS formula is gone from engine_load.cu | C.5, G231 (FIXES H) | xfail |
| host::test_score_row_refuses_non_finite_logits | ppllong's NLL bit for bit; first-maximum argmax; NaN / +-inf at 0 / middle / end throw; bad target throws | G236, I.6 NaN | xfail |
| host::test_quality_modes_share_the_row_scorer | ppl / ppllong / specplain use the helper; ppl's own copy is gone | G236 (FIXES H) | xfail |
| host::test_one_implementation_of_the_kv1_helpers | kv1_dim, kv_load and kv8_load in carthage_kv8.cuh; dt_dim / PA2's inline inverse / the attention.cu loaders gone | C.2, L.3, L.4 | xfail |
| host::test_the_host_test_builds_without_the_new_headers, test_unknown_section_is_refused | the guard convention itself | - | pass |
| vram::test_fp16_kv_group_is_unchanged | fp16 keeps 2L per-layer allocations | correction d, I.6 rollback | pass |
| vram::test_scale_slab_is_its_own_region_from_2341_positions | 896 B / position [calc] | G.1 | pass |
| vram::test_kv8v_cache_is_three_slabs | K / V / S slab sizes at 1 / 2 / 4 slots | D.2, G.1 item 4, R1 | xfail |
| vram::test_dt1_scratch_is_the_last_init_group | DT1 scratch + tickets after the draft vocabulary; none for family B | G.1 item 13 | xfail |
| vram::test_pf_overlap_second_stage_is_modelled | lo_stage2_ between misc and the draft vocabulary; PF_OVERLAP=0 is 10.0 MiB less | G233, correction f | xfail |
| vram::test_kv8v_after_load_matches_the_design_ledger | the G.2 table at PG 3, +-0.1 MiB | G.2, R1 | xfail |
| vram::test_kv8v_capacity_candidates | 13,696 / 13,696 / 13,632 / 13,504 for PG 0 / 3 / 7 / 32 | G.2-G.3 (Q5's candidates) | xfail |
| dispatch::test_kv8v_entry_is_tabled (8) | id, numerics class, kernel, numerics_vs, knob, engine anchor | B.2, AGENTS.md rule 2 | xfail |
| dispatch::test_the_mode_knob_is_registered | knob classes and defaults | F.1, I.7 | xfail |
| dispatch::test_kv8v_launches_no_fp16_reader (kv8, dt1) | nsys: PA2_kv8 + rope_kv8 + GQA draft launch; PA1 / fp16 decode / rope_kv / old draft never; the family's own kernels only | B.1, I.6 speed note, R3 R1-R7 / W1-W4 | xfail |
| knobs::test_fp16_mode_loads_every_tiny_shape (4) | today's engine loads G 1 / 7 / 3 / D 64 tiny files | baseline of R11 | pass |
| knobs::test_unknown_kv_mode_is_refused (5), test_unknown_attention_family_is_refused (5) | refused, named, 0 MiB, before the CUDA context | F.1, round 3 #6, R11 | xfail |
| knobs::test_kv8v_refuses_a_non_kv8v_reader_knob (4) | DRAFT_ATTN=old, O18B=1, unknown spellings ("yes", "bogus") | F.3, R3 R6, round 3 #6 | xfail |
| knobs::test_kv8v_refuses_a_shape_outside_the_draft_list | (128, G 3) refused at point 1 | F.2 point 1, C.2 | xfail |
| knobs::test_dt1_family_on_an_incapable_shape_is_refused_at_the_probe | D 64: dt1 refused at point 2 with nothing allocated; auto / kv8 -> family B | F.2 point 2, I.7 | xfail |
| knobs::test_kv8v_accepts_the_compatible_knobs (10) | the accepted rows of F.3, the dense-only knobs, LONG_MIN_POS -> MINPOS | F.3, C.5 | xfail |
| knobs::test_fp16_spelling_and_unset_are_the_same_engine (2) | no KV8V line in fp16 | F.1, R11 | xfail |
| knobs::test_construct_destroy_cycles_return_every_byte (2) | 3 cycles, 2 slots, each family | I.7 T-LIFE, D.2 | xfail |
| knobs::test_allocation_failure_at_every_dmalloc_frees_everything (2) | CARTHAGE_TEST_DMALLOC_FAIL=n for every n; the sweep ends at exactly the VRAM model's allocation count + 1 (81 dmallocs on the tiny file in fp16 today [measured: 82 cudaMalloc = 81 + the GEMV-tune transient]) | I.7 fault injection, D.2 | xfail |
| knobs::test_every_bpts_knob_is_classified_for_memory | every CARTHAGE_* string literal of every source of the 7B's build (derived from the Makefile + includes + runtime/native_bpts.py) has bpts_memory (false or its vector key); the printed vector equals the derived field set; each field has an increase case | round 6 (code-derived vector) | xfail |
| knobs::test_the_knob_vector_is_printed_at_init | the vector's keys = the code-derived field set | round 5 #5, round 6 | xfail |
| knobs::test_a_certified_cap_refuses_a_memory_increasing_knob (14) | one increase per memory field of the vector (kv, family / dt1_pg, max_len, slots, LO MiB, draft graph, prebuild graphs, PF_OVERLAP, V1, ZERO_COPY, GER, draft-vocab N, stream layers, graph limit); test_every_memory_field_has_an_increase_case (CPU) checks the list | round 5 #5, round 6 | xfail |
| kernels::test_dt1_family_on_the_7b_shape[rows] | DT1R == one-row DT1, G 7 / KVH 4, KV8V, M 2..16, positions 0..13,695, (PS, PL) (1, 3) / (1, 7) / (1, 32), mixed + repeated slots, twice | I.2, B.3 (amendment 4), R5 | **pass: 0 / 810 rows differ** |
| kernels::test_dt1_family_on_the_7b_shape[ref] | DT1R, decode_attention_kv8 (M 4) and PA2_kv8 (81 rows across 10,240) vs fp64 at 1,024 / 10,240 / 10,241 / 10,242 / 13,696 | I.2, R2 / R5 positions | **pass: 0 / 25 rows** |
| kernels::test_dt1_family_on_the_7b_shape[attn_only] + sanitizer (memcheck, initcheck) | attention-only == fused, P 1 / 3 / 7, GB 0 / 7, eager + graph replay | I.4, C.3, G232 | **pass: 0 / 36; 0 sanitizer errors** |
| kernels::test_dt1_launcher_refuses_mixed_null_quantiser_outputs | 4 mixed-null patterns return false | C.3, I.4 | xfail |
| kernels::test_kv8v_writers_and_draft_readers[write] | T-W: canary 0xA5, every slot, pos 0 / N-1, layers 0 / L-1, K = rope_kv KV1-permuted, codes / scales = CPU quantiser, q = rope_kv's | I.1 T-W, R3 W1 / W2 | xfail (harness checked: PASS against today's launch_rope_kv8 with a reference KvLayout, scratchpad) |
| kernels::...[ring] | T-RING: PERM ring = KV1 permutation, one-row and 3-slot rows, 131 positions | I.3 T-RING, C.1, R3 W3 / W4, R4 | xfail |
| kernels::...[draft] | T-DRAFT: gqa_kv8v + merge and rows_kv8v vs fp64, D 128 / G 7 and D 64 / G 4, pos 0 / 63 / 64 / 255 / 256 / N-1, 3 splits, slots 0 / 2 and 3 rows; identity-V | I.3 T-DRAFT, C.2 (amendment 3), R3 R5 / R7 | xfail (compiled only) |
| kernels::test_kv8v_kernels_are_memcheck_clean (2) | compute-sanitizer memcheck | H.2 Q1 | xfail |
| kernels::test_family_b_rows_kernel_equals_the_per_position_kernel | kv8-rows == kv8 M > 1 == one-row kv8, M 2-4, T to 13,696, D 64 / 128, 3 shapes; refusals | I.2 family B, C.4, B.3 | xfail (harness checked with kv8 M > 1 standing in: 0 / 864 [measured]) |
| engine::test_fp16_rollback_unset_equals_the_pre_change_binary | q0a's K3 / K0 tokens sha256 + logits fnv64 at 600 / 5,000 / 9,900 and process after-load 3,558 MiB | I.6 fp16 rollback, R8, R11 | **not run** (~10 min GPU) |
| engine::test_fp16_rollback_explicit_... | the same with CARTHAGE_BPTS_KV=fp16 | same | xfail |
| engine::test_k3_equals_k0_per_position (10) | tokens, per-position digests and lengths at 600 / 4,000 / 9,900 / 12,000 / N-200, both families | I.2 engine, I.6 exactness, R5 / R8 | xfail |
| engine::test_k3_equals_k0_to_the_end_of_the_context (2) | prompt N - 300: 300 emitted, len N - 1 (generate stops at len_ + 1 >= N); covers the 13,630-13,695 wraps | I.2, E.2 | xfail |
| engine::test_ring_wraps_keep_k3_equal_k0 (4) | positions 62-66, 126-130 | E.2 wrap tests | xfail |
| engine::test_admission_at_the_cap (2) | N-1 + 1 ok; N then verify refused ("bad verify", len unchanged, the state digest equal just before and after); N+1 refused ("bad prefill"); state intact | I.5 admission | xfail |
| engine::test_prefill_tails_at_the_cap (8) | last chunk 128 / 16 / 1 / 17 rows; prefill argmax == prefill_verify; K3 == K0 to the end | I.5 tails, R7, R3 R1 / R2 | xfail |
| engine::test_stale_rows_past_len_change_nothing (2) | codes +-127, scales 1e4 past len_, the poison confirmed by kvdump before and after the dirty run | I.5 T-STALE, R3 C1 | xfail |
| engine::test_prefill_cache_is_rope_kv8_of_its_own_rows (14) | slab bytes = host launch_rope_kv8 of the same run's pre-RoPE rows, at 1 / tails / crossing 10,240 / the cap, positions 10,239 / 10,240 / 10,241 / N-1, layers 0 / 27 | I.5 T-PF (round 5 #4), R2 engine rows, R7 | xfail |
| engine::test_rope_sidecar_refusals (6) | fewer rows, truncated, a differing first row: the existing errors (fp16 today; kv8v pending) | I.5 RoPE, R2 | fp16: **pass**; kv8v: xfail |
| engine::test_rope_sidecar_through_the_cap | a 13,696-row sidecar: rows 0-10,239 = the frozen sidecar (its Q0a sha256); boundary rows within 1e-3 of float64 | R2, I.5 RoPE tool test | **pass** |
| engine::test_ring_live_span_is_checked_before_any_state_change (2) | span 64 ok, 65 refused (message), split < 0 / > pos refused, state digest unchanged, both modes | E.2, R4 | xfail |
| engine::test_start_chains_validates_every_request_first | valid + span-65 request: refused, 0 state change | round 3 #5 | xfail |
| engine::test_kvprobe_reports_the_family_rule | the probe's JSON obeys dt1_parts | H.2 Q2, F.2 | xfail |
| engine::test_draft_acceptance_is_not_lost (2) | K3 acceptance >= fp16 - 5 points at 4,000 tokens | I.3 through to the draft's logits | xfail |
| engine::test_dense_only_knobs_change_no_7b_logits (2) | 8 dense knobs: same tokens and digest | F.3 last row | fp16: **pass**; kv8v: xfail |
| engine::test_multi_slot_suite_under_kv8v (4) | test_bpts_batch / _piece / _stream / reuse / reuse_cr1 / draft_graph, DRAFT_GRAPH 0 / 1, per family | I.7 multi-slot, R6, R3 C2 / C3 / G1 | xfail |
| engine::test_the_family_line_names_the_resolved_family | auto resolves and reports the family, equal to the startup line | round 4 #5 | xfail |
| engine::test_auto_runs_exact_and_equals_its_resolved_family | auto: K3 == K0 at 4,000 + 128 and the cap's last 64, tokens and digests equal the forced resolved family | round 4 #3 (tests round 4) | xfail |
| engine::test_q0a_artifacts_are_intact | Q0a's records hash to SHA256SUMS (README.md excluded, see P8) | round 4 #4 / round 5 #2 | **pass** |
| quality::test_quality_mode_passes_without_the_injection (3) | controls | G236 | **pass** |
| quality::test_a_nan_logit_fails_the_quality_mode (18) | ppl / ppllong / specplain x fp16 / kv8v x NaN at index 0 / V/2 / V-1 fail with "non-finite logit" | G236, I.6 NaN | xfail |
| quality::test_the_injection_knob_is_a_test_class_knob | registry class | knob registry | xfail |

Counts [measured, under the lock]:
- The 7 new files collect 171 tests: 24 pass, 146 xfail (strict), 1 not run (the rollback, ~10 min).
- tests/test_bpts_abi_guards.py passes with the generalized `tiny()`.
- CPU set: host + vram + dispatch + test_fixes_register + test_dispatch_table + test_vram_plan = 243 passed, 34 xfailed.

## Measured on the way (each [measured], this tree, GTX 1650)

- **B.3 holds for the 7B shape.** DT1R vs one-row DT1, G 7 / KVH 4 / KV8V: 0 of 810 rows differ, positions to 13,695,
  (PS, PL) up to (1, 32). The design's "widened gate" passes on today's kernel.
- **The KV8V readers are accurate at the boundary.** DT1R, decode_attention_kv8 and PA2_kv8 vs fp64 at 1,024-13,696:
  0 of 25 rows outside the tolerance.
- **Attention-only DT1 (G232) is byte-identical to the fused launch.** 0 of 36, eager and graph replay; memcheck and
  initcheck clean. The C.3 contract (mixed-null refused) is still missing.
- **Family B's identity holds to the cap.** decode_attention_kv8 M > 1 equals one-row kv8 at T up to 13,696, D 64 / 128:
  0 of 864. kv8-rows has to match this.
- **The G.2 ledger reproduces exactly.** A reference patch of the VRAM model (three slabs, DT1 group last, pf_ov) gives
  the G.2 after-load table to 0.0 MiB and the candidates 13,696 / 13,632 / 13,504. With pf_ov added and
  ENGINE_INIT_MIB lowered by 10, the 10 measured rows of test_vram_plan.py still hold.
- **A 13,696-row RoPE sidecar generates on CUDA only.** On the CPU, rope_extend refuses: "the first 4096 rows DIFFER".
  The sidecar's first 10,240 rows equal the frozen sidecar. Its largest deviation from float64 is 6.1e-4.

## Design items not expressed as a test, and why

- **Q3, Q5, Q6, Q7, Q8 and the speed gates** (allocation replay, capacity certification with driver-level peaks, the
  family A / B timed A/B, ppl over 583 chunks, ppllong at 12,288 against the fp16 oracle, GSM8K D, speed ratios, the
  D12 floor, 2 slots / LO 240). These are measurements with thresholds, not unit tests. They belong to the stage-1 queue.
  test_vram_plan.py's "KV8V sequence row" (J R1) needs Q3's replayed and Q5's measured values, so it can be written only
  after them.
- **The fp16 digests at the cap-dependent sizes** (I.6, 12,288). They need the memory-rich fp16 oracle (cap lifted,
  exclusive GPU). Q0a did not freeze them (Q0a README, deviation 3).
- **The C.3 kernel audit** (a, xs and asum are read only after `if (!a) return`). This is a code-review item. The
  attention-only equality and the sanitizer runs cover its effect.
- **"release() clears the views and nulls the slab pointers"** (D.2). This is not observable through the C ABI. The
  cycle and fault-injection tests cover what it protects (no double free, 0 MiB left).
- **The per-layer max V scale x 127 log** (I.6). It is informational, with no threshold.
- **The draft-proposal agreement >= 90% at 600 tokens** (I.3). It is "reported, not gating". The acceptance test prints
  the acceptance rates; agreement needs proposal traces, which no interface exposes (P4's driver could add them).
- **The q-side of the RoPE engine check** (I.5: "q / K rows at those positions"). Only K is cached; T-PF covers K at
  10,239 / 10,240 / 10,241 / N-1. q would need a dump of the verify q rows. That is not in the driver; add it if wanted.
- **Every refusal test for every accepted spelling** (round 3 #6). The tests cover the spellings the code accepts today
  (O18B: 0 / 1, DRAFT_ATTN: old) plus unknown ones. The full accepted set is defined by the implementation's parser,
  so this list has to be completed from it.

## Proposed FIXES.md rows (not edited here)

| id | issue | planned fix | size |
|---|---|---|---|
| P1 | **I.5's RoPE threshold "fp16-exact vs float64" cannot hold.** The model's own stored table (fp32 torch on CUDA) differs from float64 in the last bit: row 4,095 has 4 + 6 of 256 values off, row 10,240 has 8 + 4 [measured] | Gate = byte-identical to the model's fp32 CUDA formula (rope_extend's own check) + <= 1e-3 vs float64 (as tests/test_bpts_kv8v_engine.py does); amend I.5 | S |
| P2 | **I.3's identity-V threshold (2e-3) is below the int8 V quantisation step** (up to ~0.004 at \|v\| near 1 [calc]): a correct reader fails it | Compare with the dequantised identity: tol 2e-3 + max\|v - deq(v)\| (still 400x below a permutation's 1.9 miss); amend I.3 | S |
| P3 | **I.7's point-2 example cannot reach point 2.** (128, G 3) is outside the KV8V draft list, so point 1 refuses it first | Use a shape in the draft list that DT1 lacks (head_dim 64; the tests do); amend I.7 | S |
| P4 | **The engine-level tests need a test driver the design does not name.** They need start_chain(s), rows past len_, per-layer pre-RoPE K / V (round 5 #4), slab bytes, and raw prefill / verify with the error text | `carthage-bpts kvtest MODEL MAX_LEN`, the JSON-lines driver specified in tests/test_bpts_kv8v_engine.py (I10) | M |
| P5 | **G236 has no way to produce a NaN in the real model.** Also, specplain's greedy path reads only the device argmax (V1), so a host-side finite check never sees its logits | CARTHAGE_TEST_NAN_LOGITS=r (class test, on the device before the argmax) + a finite flag in launch_argmax (or the digest readback) for specplain | S |
| P6 | **The certified knob vector (round 6) has no stated home or lookup.** Where the Q5 certification lives and how init finds it are open | CARTHAGE_BPTS_CERT + the `BPTS knobs:` init line + the registry field bpts_memory (I7-I9) | S |
| P7 | **specplain hard-codes max_len 2,048** (bpts_main.cpp), so I.2's "specplain gains a per-position digest" cannot run its 4,000-N prompts | A max_len argument for specplain (with G237's digest); the K3 == K0 rows use kvtest's generate meanwhile | S |
| P8 | **Q0a's SHA256SUMS is stale for README.md.** `sha256sum -c` fails on README.md only; the README gained its Codex section after the sums were written [measured] | Regenerate the README line (or drop prose from the list); tests/test_bpts_kv8v_engine.py::test_q0a_artifacts_are_intact skips README until then | S |
| P9 | **The first successful construct leaves 64 KiB on the device** (lazily loaded kernel modules, tiny model [measured]), so I.7's "0 MiB delta" holds only from the second cycle | Tests bound the first cycle at < 1 MiB and require exact equality from cycle 2 on, and for refusals before any kernel; amend I.7's wording | S |
| P10 | **A Makefile edit stales every stamped binary** (ENGINE_DEPS includes Makefile). Adding these test-only targets forced a rebuild of libcarthage_bpts.so / carthage-bpts before any 7B test would load (runtime/lib_stamp.py refuses) [measured: twice in this step] | Keep test-only targets in an included tests.mk outside the engine's stamp, or stamp only the recipe lines a binary uses | S |
| P11 | **Header placement differs from D.1.** KvLayout, dt1_parts and score_row need host-only headers (native/kv_layout.h, dt1_parts.h, bpts_score.h) for the host test and the lint; D.1 put KvLayout in engine_bpts.h | Use the three headers; engine_bpts.h includes kv_layout.h; record in the design | S |
| P12 | **The new native tests duplicate their parents' structure.** test_dt1_g208 mirrors test_dt1_ref (rows_vs_one) and test_kv8_rows_ref mirrors test_o18b_ref (the design says "extended") | Merge them into test_dt1_ref / test_o18b_ref once stage 1 lands (they are separate so `make test` stays green before it) | S |
| P13 | **I.3's T-DRAFT grid would alias the ring.** split {0, mid, pos} at pos N-1 is a live ring span of 13,696 > 64, which E.2 forbids | Splits within the live span (max(0, pos-63), mid, pos), as the test does; amend I.3 | S |
