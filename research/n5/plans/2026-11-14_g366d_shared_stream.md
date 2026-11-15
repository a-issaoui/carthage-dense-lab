# G366 (d): prefill passes of one request share one expert stream (plan, 2026-11-14)

## Today
- A batched prefill pass (>= 48 rows) on the 30B copies every non-resident expert over PCIe: 5,394 blocks, 2.14 s at
  6.32 GB/s, whatever its rows; its own work is 0.9 s at 48 rows, 1.83 s at 512 [calc, tools/carthage_cost/moe.py].
- A served turn is cut at absolute multiples of 512 rows (align512: the pass size is a reassociation-class choice and
  stays what it is). A turn that crosses a boundary pays two streams (4.29 s measured), the first prompt three (7.14 s).
- Queue n32h (results/n32/qh, 20 turns): TTFT sums to 62.4 s of the 131.3 s session; 8 turns have two or three pieces.

## Change
1. **Engine: `forward` runs a group of P staged pieces layer by layer.** For each layer: the attention half of every
   piece in order (piece B's attention reads the KV rows piece A wrote in the same layer), then one joint expert step:
   route and bucket each piece, then each expert once: wait its ring copy, convert it once, run it for every piece
   that routed rows to it; then each piece's `f32_to_f16`, shared expert and residual add. The stream is planned once
   for the group (`ring_start`). Each piece's kernels, shapes, inputs and order are those of its own pass today.
   - per piece (P - 1 extra sets, allocated at load): `x_`, `h_`, `y_`, `moe_out_`, `brow_`, `bw_`, `rows_dev_`, the
     embedding staging (`emb_qw_dev_`, `emb_sc_dev_`); host: its bucket offsets, S, `rows_contiguous_`, `long_rows_` and
     forward's pending fused add (a dense layer ends with `y_` not yet added into `x_`: both cross the piece switch;
     a router layer has no pending add at its expert step). Everything else is scratch consumed inside one piece's
     half of a layer. `use_piece(p)` swaps the member pointers; piece 0 is today's buffers.
   - `moe_block_batch` becomes the one-piece case of the joint step (one implementation).
   - eligibility: a MoE model (dense layers among the MoE ones run per piece with their own launches), no MLA / NeoX,
     no dump / stage-debug / quant-dump / xdet trace, the intermediate heads skipped (the default), P_max > 1.
     Otherwise today's path, untouched. A model with every expert in VRAM has no stream to share: the group runs the
     same launches in layer order (nothing gained, nothing changed).
2. **Grouping (`prefill_rows`):** it computes the request's pieces (today's sizes; `align` = cut at absolute multiples
   of the chunk, which the C API's reuse and warm loops now pass instead of looping themselves), then walks them:
   consecutive pieces of >= 48 rows form groups of up to P_max, never leaving a single batched piece behind when
   P_max >= 3 (4 -> 2 + 2); a piece under 48 rows (the CPU path) and a group of one run exactly as today. Only the
   request's last piece computes logits.
3. **P_max = 3** (`CARTHAGE_MOE_SHARE`, 1 = off) [calc]: a group is worth forming until its work exceeds the stream;
   on this host two full pieces already do (3.19 s > 2.14 s), so 2 suffices for the bound and 3 lets every count >= 2
   split into work-bound groups (2s and 3s). Derived for this GPU / model by the cost model; deriving it at load on
   other hardware is a register row (H3).
4. Cost model: `prefill_group(s, pieces, resident)` (one stream, one conversion per expert and layer);
   `allocations(share=)`. dispatch.json: a new entry `moe.share_stream` (numerics byte_identical vs `moe.batch_path`).

## Prediction [calc, moe.prefill_group on queue n32h's turns, resident 750 -> 742]
- TTFT: [512, 99] 4.29 -> **2.54 s**; [512, 230] 4.30 -> 2.82 s; first prompt [512, 512, 345] 7.14 -> **4.4-5.1 s**
  (the model reads 6.42 where 7.14 is measured: the miss, 10%, carries over); one-piece turns unchanged (2.14 s);
  [512, 30] unchanged (its tail is the CPU path). Session TTFT sum 62.4 -> **50-51 s**; E2E-1 131 -> ~120 s.
- VRAM: + (P_max - 1) x 11.07 MiB = **22.1 MiB** of piece buffers (x, h, y 2.0 MiB each, moe_out 4.0, embedding
  staging 1.0, rows and buckets < 0.1); the fitted cache gives them back: 750 -> **740-741 blocks**; device after load unchanged
  (3,583 MiB), decode unchanged within noise (23.7 tok/s; the sweep is flat from ~700 blocks).
- Launches: per group, 3 conversions less per (layer, expert) and extra piece: -18,432 launches on a two-piece group
  (~0.11 s at 6 us, in the figures above); syncs unchanged (one per piece and layer). PCIe bytes: one stream of
  13.5 GB instead of one per piece.
- Numerics tier: **byte_identical** (same kernels on the same inputs per piece; the conversion is lossless and its
  output is read by both pieces; attention reads only rows already written at that layer).

## Tests first
1. Cost model: `prefill_group` (one stream; conversions once; one piece = `prefill_pass`; refuses a piece < 48 rows);
   `allocations(share=3)` adds exactly the piece buffers.
2. Engine, tiny qwen3_moe (`session`, gate digest on; a ring of 2 so the stream wraps; a small adaptive cache so some
   blocks are resident), `CARTHAGE_MOE_SHARE=1` vs 2 vs 3, chunk 64: prompts of 2, 3, 4 and 5 pieces, with a last
   piece of 48+ rows and with a tail under 48 rows; then a second request on the same session (reuse path, absolute
   cuts) and a generation after each: **equal logits digests and tokens**; the stream's copy count shows one stream
   per group (the profile line); a mutant (piece B reading piece A's buckets) must fail.
3. Sanitizer smoke on the 3-piece run (memcheck, racecheck).
4. One served confirmation on the 30B (E2E-1, ~4 min): per-turn TTFT against the table above, blocks, VRAM after load
   and peak, decode, tasks; `server_load_s` (G370).

## Risks
- A scratch buffer that is in fact live across a piece switch: the digest test on 2-5 pieces with resident, streamed
  and untouched experts is the gate; the eligibility rule excludes every path the tiny model does not exercise.
- Pinned host buffers reused by the next piece's bucketing while a copy still reads them: each piece's routing ends
  in a stream sync (its ids to the host) before the host writes the buffers again.
- An exception mid-group leaves piece p selected: a scope guard restores piece 0; `lens_` advances only after the
  group, as today per pass.

## Plan review applied (Codex, results/n32/g366d/codex_plan.txt; it saw the plan text only)
#1 no kernel reads `lens_`: every row carries its slot and position (`rows_dev_`, per piece), staged from the group's
running row count; `lens_` is committed after the group (after each pass today). #2 / #4 one compute stream: an
expert's conversion and every piece's launches on it are queued before the next expert's conversion into the other
stage slot, and the ring slot is released after the conversion (as today); the copy stream only fills the ring. Tested
with a two-slot ring (it wraps inside every layer). #3 the lifetime table is the per-piece list above; found by it:
`y_` and the pending add on dense layers (the tiny model's layer 0 is dense). #5 a failure mid-pass leaves KV rows
past `lens_` and an abandoned stream today too; nothing new: the request fails, `lens_` is not advanced, the C API
marks the session invalid (`d.valid`). #6 scope of the identity claim: the logits of every prefill and of every token
decoded after it (they read all the KV the pieces wrote), on 9 requests. #7 the test's pieces route to different
expert sets (tails of 20-60 rows touch a subset; full pieces touch more), with resident (adaptive NE1), streamed and
untouched experts; a mutant (a piece run with another piece's buckets) fails all three configurations. #8 eligibility
is by structure (MoE, no MLA / NeoX); the conversion and expert kernels are the batched path's own, unchanged.
#9 / #10 `align` reproduces the C API's cut (`min(n, (s / chunk + 1) * chunk)`): the test's continued prompts start at
78 and 232 rows; the loops had no side effect beyond the calls (the reuse marker is set after the last piece, as
before); test_server_native / test_serve_gpu cover prepare and warm. #11 one engine thread (as every member buffer
already assumes); a scope guard restores piece 0. #12 the buffers are allocated before the cache is fitted (it is
allocated last, G360) and are in the VRAM model. #13 batched passes neither count nor promote (G359): the cache is
frozen during a group as during a pass. #14 1..64, anything else refused at load (tested); default 3 by the bound in
Change 3, with the H3 row for other hardware. Not taken: default off (byte_identical, gated by the test and the
confirmation run).

## Code review applied (Codex round 1, results/n32/g366d/codex_r1.txt)
#1 `layer_q_ready` and the quantisation scratch are shared by a group's pieces: a dense layer's fused epilogue
(`CARTHAGE_D_RESFUSE`, an opt-in, dense-MLP layers only) would hand piece 0's next-layer input to piece 1. No group runs
with that knob (prefill_rows; tested: one stream per pass). Every other cross-layer state of forward is per piece
(`pending`) or per iteration. #2 the session's gate line carries `kv_fnv64`, the whole KV cache (every layer's keys and
values) hashed after each request: equal at shares 1, 2, 3 on the three configurations. #3 / #4 the cost model keeps a
NeoX model at one piece and refuses a share outside the loader's 1..64 (tested at 0, 64, 65).
Sanitizer smoke (tiny model, a 10-block adaptive cache, margin 1, half-life 4, a two-slot ring, chunk 64, a 212-row
request and a 150-row continuation: 4 batched passes on 2 expert streams, 5 uploads): memcheck 0 errors, racecheck 0
hazards [measured].
Round 2 (codex_r2.txt): one finding, the KV digest left out the KV8 scales: `kv_digest` hashes every layer's key and value
scales too, and the test gains a `CARTHAGE_KV8=1` configuration (equal at shares 1, 2, 3).
Round 3 (codex_r3.txt): no findings.

## Measured (queue n32i, 2026-11-14, results/n32/qi) against the predictions above and queue n32h
Served E2E-1 with no knob (share 3), TTFT [measured, prediction in brackets]: the first prompt [512, 512, 343] 7.14 ->
**4.16 s** (4.4-5.1: 5% under the range's low end, the three pieces' own work is below the estimate's); [512, 97]
4.29 -> **2.50 s** (2.54); [512, 155] to [512, 255] 4.29-4.35 -> **2.71-3.04 s** (2.82 at 230 rows); one-piece turns
2.14-2.16 s and tails under 48 rows unchanged; session TTFT sum 62.4 -> **49.6 s** (50-51). E2E-1 131.3 -> **124.1 s**
(~120: the answers differ, 1,693 output tokens against 1,566, the prompts being 2 tokens shorter than n32h's). Cache
750 -> **741 blocks** (740-741); device after load **3,583.8 MiB** (3,583); peak **3,586 MiB** (~3,587); decode
**23.7 tok/s** output-weighted (unchanged); 5 of 5 tasks, 20 turns. Load 40.1 s (G370). No miss above 15%.
Three answers end with a bare `<tool_call>` (rejected as unterminated, not shown: G368's known model behaviour on these
prompts; n32h's prompts gave none). The passes / streams line is printed at the engine's release, outside the result's
stderr tail: the group counts are the tiny model's (tests/test_moe_shared_stream.py), the served evidence is the TTFT.
