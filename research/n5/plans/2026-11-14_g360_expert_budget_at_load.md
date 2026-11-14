# G360 + G359 (2): the expert cache's budget is derived at load, NE1 adaptive is the served MoE default (plan, 2026-11-14)

## Today
- A MoE model served without knobs runs every expert on the CPU: 16.2 tok/s on the 30B. The measured best (25.2 tok/s
  bare, 23.5 served, queue n32g) needs `CARTHAGE_NE1=1 CARTHAGE_EXPERT_GPU_MB=1712`, the 1,712 MiB computed by hand from
  the VRAM model for one max_len and one cap (e2e1.py).
- `ne1_setup` allocates the cache inside the weight load, before the KV cache and the workspaces: an oversized budget
  fails later as a raw `cudaMalloc` out of memory in the KV allocation (G360).
- Measured (results/n32/qg/e2e_30b.json, smi_e2e.txt): device 3,501.8 MiB after load with the 1,712 MiB cache (so
  1,789.8 MiB for everything else, the display's 57.8 included), peak while serving 3,506: +4 MiB, inside the server's
  16 MiB reserve. A MoE model captures no CUDA graph (graph_eligible), so nothing embeds the cache's address.

## Change
1. **The cache is allocated last.** `ne1_setup` (tables, the small NE1 buffers, parameters) stays in the constructor but
   moves after every other allocation (it reads only the pinned host experts, `cpu_raw`); the cache itself is allocated by
   a new `Engine::ne1_fit(blocks)` (the placement, the uploads, the owner / count vectors: today's code, moved).
   - an explicit budget (`CARTHAGE_EXPERT_GPU_MB=N`): `ne1_fit` at the end of the constructor; a budget above the free
     device memory at that point is refused with a message naming both figures (G360), before any allocation.
   - `CARTHAGE_EXPERT_GPU_MB=auto` (the C API's default when the variable is unset, MoE models only): the constructor
     leaves the cache empty (all-CPU, today's default bits and speed); `cdense_expert_fit(e, cap_mib)` then sizes it:
     blocks = floor((cap_mib x 2^20 - device bytes in use now) / block bytes), clamped to [0, MoE layers x experts].
     One call, before the first request; a second call is refused.
2. **The server** calls `cdense_expert_fit(e, cap - reserve)` right after `cdense_create` when its cap is enforced
   (cap > 0), so the post-load admission (`after + reserve <= cap`) holds by construction. With `--vram-cap-mib 0` (no cap)
   the cache stays empty and the startup line says so. The startup summary gains `expert_cache_blocks`.
3. **NE1 is the MoE default** when the budget is `auto` and glibc is 2.39 (the libm the GPU expf port is validated
   against, a stable input); on another glibc `auto` keeps every expert on the CPU with a notice (same bits as today).
   `CARTHAGE_NE1=0` or an explicit numeric budget without `CARTHAGE_NE1=1` keep today's paths (whole GPU layers in the
   slot format); the CLI (`carthage-native`) reads `auto` as 0 as before (atof): its commands have no cap.
4. e2e1.py drops `CARTHAGE_NE1` and `CARTHAGE_EXPERT_GPU_MB` for the 30B (the default path is the tested path).
5. dispatch.json: `moe.ne1` condition (auto default); docs/KNOBS.md + knob_registry: `CARTHAGE_EXPERT_GPU_MB=auto`.
   tools/carthage_cost/moe.py: `--cap-mib` already gives the blocks under a cap; its help names the loader's rule.

## Prediction [calc]
- 30B, max_len 8192, cap 3,600: blocks = floor((3,600 - 16 - 1,789.8) MiB / 2,506,752 B) = **750** (716 today): cache
  1,793 MiB; device after load **3,583 MiB**, peak ~3,587 (+4 measured growth), under the cap.
- Decode: hit share +1 point at most (the sweep is flat past ~700 blocks): **25.2-25.6 tok/s** bare-equivalent, served
  ~23.5-24; TTFT unchanged (34 fewer blocks of 6,144 streamed: -0.5%). No GPU run beyond the one served confirmation.
- VRAM model: moe.py at --cap-mib 3584 gives 734-761 blocks depending on its unmodelled 28 MiB; the loader measures.
- Launches, bytes per token: unchanged. Numerics tier: **byte_identical** (the served default was all-CPU; NE1 is
  bit-for-bit the CPU expert on glibc 2.39; the block count changes speed only). The block count depends on the device
  memory in use at load (other processes): transient, but it selects no numerics.

## Tests first
1. Engine (tiny qwen3_moe, CLI `session`): an explicit budget of 1e6 MiB with `CARTHAGE_NE1=1` exits non-zero with
   "expert budget" in stderr (today: a raw cudaMalloc error); the existing adaptive test still passes (the move).
2. C API (ctypes on build/libcarthage_dense.so, tiny model): default env -> `cdense_expert_fit(e, in_use + 3.5 blocks)`
   returns 3; a generation's tokens equal the all-CPU handle's (`CARTHAGE_EXPERT_GPU_MB=0`); a second fit is refused;
   a cap below the memory in use returns 0 blocks (all-CPU, no error); a dense model returns 0.
3. Server: the startup summary carries `expert_cache_blocks` (fake engine: null).
4. One served confirmation on the 30B (E2E-1, ~4 min, plain launch): blocks, VRAM after load and peak, decode, tasks.

## Risks
- Another process allocates between the fit and serving: the 16 MiB reserve is the same protection every engine has.
- The fit runs on the load thread; the cache and its table are still touched on the compute stream only afterwards.
- A handle that never calls the fit (Python users of the C API): all-CPU, today's behaviour.

## Plan review applied (Codex, results/n32/g360/codex_plan.txt; it saw the plan text only)
#1 the server's post-load admission (`after + reserve > cap` refuses) is unchanged and runs after the fit: a model whose
other allocations already pass the cap is refused as before. #2 / #10 `expert_fit` refuses once a pass has run (tested);
the server calls it on the load thread before the engine thread exists; `cpu_raw` lives as long as the engine (the
adaptive uploads read it). #3 one device per process (the engine's `cudaSetDevice` at create; the C API has no device
argument): not changed here. #4 the small NE1 buffers and the table are allocated before the measurement; the cache is
the only allocation after it; the allocator's granule (<= 4 MiB) is what the reserve already holds. #5 the cache is
allocated first and swapped in only after its uploads: a failed fit leaves the empty cache and the old table and returns
the error (the server refuses to start with it). #6 / #11 the fit returns a status and the block count separately; on an
explicit budget, a dense model, NE1 off or a second call it returns the current blocks and changes nothing, so the server
calls it unconditionally (no plan, cap > 0); an explicit budget is still held by the post-load admission. #7 the reserve
is the server's existing rule (8 configurations); the MoE figure (+4 MiB) is re-read in the confirmation run. #8 the
gate stays glibc 2.39 here; a load-time conformance check is registered (G369). #9 the engine test compares logits
digests on every placement (test_ne1_adaptive); the C API test compares tokens and asserts hits and uploads. #12 the
default covers the server with an enforced cap and C API callers that call the fit; the CLI and a no-cap server stay
all-CPU (stated in Change). #13 the C API test covers auto / explicit 0 / a cap under use / every block / a late call; the
served path is the confirmation run; a dense served model reports 0 (test_serve_gpu). #14 not taken (the CLI reads
`auto` as 0, documented in the knob). #15 the load log names why auto keeps the CPU; the summary carries the blocks.
The oversized explicit budget cannot be provoked on the tiny model (the block count is clamped to the model's): it is
one row of the confirmation queue on the 30B.

## Code review applied (Codex round 1, results/n32/g360/codex_r1.txt)
#1 the server fits the cache after every other allocation of the load (reuse, lookup, the policy's draft): a draft
model's engine is counted before the room is measured. #3 `ne1_fit` builds its host vectors (counts, owners) before any
device state changes; after the cache allocation nothing throws before the swap. #4 the fit returns the blocks the cache
holds (a static placement file shorter than the room holds fewer), the same figure a later call returns. #5 the C API
test asserts the CPU fallback (0 blocks, no counters, equal tokens) on a glibc other than 2.39. #2 not taken: a call
after the cache was fitted (or on an explicit budget) changes nothing and returns the blocks held, before or after a
pass: it is the idempotent read the server and the test rely on; only a fit that would allocate is refused after a pass.
Sanitizer smoke (tiny model, a one-block adaptive cache, margin 1, half-life 4, a two-slot ring, a 60-row batched pass,
14 uploads): memcheck 0 errors, racecheck 0 hazards [measured].
Round 2 (codex_r2.txt): #1 the free-memory check moved into `ne1_fit`, on the blocks the cache will hold (a short static
placement file under a large nominal budget loads as before); `expert_fit` never asks for more than what is free.
Round 3 (codex_r3.txt): one finding, the glibc 2.39 gate is not a conformance check of the CPU's expf variant: the
registered row G369 (its plan: a sampled host-vs-GPU expf check at ne1_setup); nothing else.

## Measured (queue n32h, 2026-11-14, results/n32/qh) against the predictions above
Explicit 4,000 MiB budget: refused, "expert budget: 1673 blocks (3999 MiB) exceed the 1933 MiB free on the device after the
engine's other allocations" (rc 1, 37 s). Served with no expert knob (E2E-1): blocks 750 -> **750**; device after load
3,583 -> **3,583.8 MiB**; peak ~3,587 -> **3,586 MiB**; decode 23.5-24 -> **23.7 tok/s** output-weighted (23.5 at 716
blocks); TTFT per 512-row pass 2.14-2.15 s (2.16 before: -0.5% predicted); 5 of 5 tasks, 131.3 s (147.5), 20 turns, no
rejected tool call, no `<tool_call>` text. Load 42.1 -> 49.6 s [measured; not predicted: one run each, the cache's 1,793
MiB upload is the same work as before, to be re-read on the next served run before any claim]. No miss above 15%.
