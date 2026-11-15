# G359: the hot-expert cache adapts to the session (plan, 2026-11-14)

## Mechanism today (native/engine_moe.cu, engine_load.cu)
- One-row decode on a CPU-expert layer (HG1): router on the GPU, the routed ids to the host, the routed experts on
  the CPU (AVX2), the GPU waits in wait_flag. With `CARTHAGE_NE1=1` the VRAM expert budget is a cache of (layer,
  expert) blocks in the CPU layout (`ne1_cache_`, table `ne1_tab_` [layers][E] -> block or -1): the resident routed
  experts run on the GPU (`launch_ne1_experts`, bit-for-bit the CPU expert: glibc 2.39 expf port), the others on the
  CPU. The placement is fixed at load (a file, or the last layers).
- Without NE1 (the served default) the budget holds whole last layers in the slot format: 12.8% of a generation's picks.
- A batched pass (>= 48 rows) streams every host expert through the ring, 6.32 GB/s = 80% of the PCIe 3.0 x8 link
  (G363 b): in NE1 mode it streams the resident blocks too.
- Measured (queue n32b, n32c): all-CPU 16.3 tok/s; a static trace placement serves 19.7% of a chat generation's picks
  (19.4 tok/s); the best static placement of one task serves 24% of another task.

## Change
1. **Policy (deterministic in the token sequence; mirrored in tools/moe_route_stats.py `adaptive`):**
   - a count per (layer, expert), zero at load; every routed pick of a one-row layer call adds 1;
   - after a layer's CPU experts (hg1_flush, the flag released): this layer's routed, non-resident experts in
     descending count (ties: ascending id) each replace the resident block with the smallest count (ties: lowest
     block index) when their count exceeds it by at least `margin`; an unused block counts as -1;
   - every `half_life` decoded tokens (one-row passes) all counts are halved (integer shift);
   - the cache starts as today (the placement file, or the last layers), its blocks' counts 0.
   `margin` and `half_life` are chosen by the simulation on the three measured traces (results/n32/qb, qc), recorded
   with the sweep; the earlier sweep found the rate insensitive to half-lives 64-1,024 and to the upload's cost.
2. **Engine (one-row path only):** a promotion queues, on the compute stream after the layer's flag release,
   `cudaMemcpyAsync(cache block <- the pinned host expert)` and a by-value kernel `ne1_tab_set` (old entry -> -1, new
   entry -> block); the host table changes at the same moment. Nothing queued at that point reads the cache or the
   table (the layer's NE1 kernel has completed: the host joined ne1_ev_; the next layer's NE1 launch is queued after
   hg1_flush returns), so stream order keeps every kernel on a complete block and a consistent table.
   `CARTHAGE_NE1_ADAPT=0` keeps the static placement (the A/B's baseline).
3. **Batched passes do not stream resident blocks:** ring_start flushes a pending one-row job first, then queues
   only the non-resident experts; the consume loop converts a resident expert from `ne1_cache_` (the same bytes as
   the host block: byte-identical). No promotion happens during a pass (batched layers do not count or promote).
4. **Counters:** picks, hits and uploads at release (stderr) and in the `session` command's JSON; the engine's hits
   on a run must equal the simulation's on the same run's `routedump`.
5. **Served:** e2e1.py's 30B server sets `CARTHAGE_NE1=1` (the budget stays the VRAM model's 716 blocks). Making NE1
   the default placement for MoE and deriving the budget inside the loader stay in G360 (not this change).

## Prediction [calc, tools/carthage_cost/moe.py decode_token(hit) on the measured traces]
- Hit share 40-45% on a chat generation after ~200 tokens (static: 19.7%); decode **23.5-24.5 tok/s** on the bare
  engine (16.3 all-CPU, 19.4 static measured); served ~22 tok/s (the served run reads ~7% under the bare model, G366 b).
- Uploads 3-5 per token over the first 800 tokens, 1-2 later: 2.39 MB each = 0.38 ms at 6.32 GB/s on the compute
  stream: <= 2 ms of a 42 ms token (inside the prediction).
- Prefill: the stream loses 716 of 6,144 blocks: 2.44 -> 2.16 s per 512-row pass in NE1 mode [calc], the same bytes as
  today's served default (5.6 whole layers resident; 2.29 s measured): TTFT within +/-3% of queue n32f.
- VRAM: unchanged in NE1 mode (the cache at its budget; + one int table already allocated); the VRAM model's
  ne1_blocks term already covers it. Launches: +1 small kernel per promotion. Numerics tier: **byte_identical**
  (placement invariance; to gate: the logits digest equal on all-CPU, static and adaptive).
- dispatch.json: a new kernel `ne1_tab_set` (entry, byte_identical); `moe.batch_path` notes the resident blocks.

## Tests first
1. tools: `adaptive()` on synthetic traces (hand-computed promotions, ties, the margin, the halving, an unused
   block); the CLI's `--adaptive` JSON (tests/test_moe_route_stats.py).
2. Engine, tiny qwen3_moe checkpoint (tools/make_tiny.py; GPU under the lock, seconds): `session` G with the gate
   digest on: all-CPU, NE1 static, NE1 adaptive with a budget of a few blocks (so evictions happen), and adaptive
   with a batched prefill (>= 48 rows) after a first generation (resident blocks used by the pass): **equal digests
   and tokens**; adaptive's hits / uploads equal the simulation's on its routedump; a second prompt after a reset
   keeps the counts (the session adapts across requests).
3. Sanitizer smoke on the adaptive tiny run (tier1's smoke).
4. One queue on the 30B (<= 10 min): digest all-CPU vs adaptive on a 256-token chat generation, tok/s and the hit
   share against the prediction, then the E2E-1 run (5 tasks) with NE1: tasks, TTFT, decode, VRAM against n32f.

## Risks
- A promotion while a kernel still reads the evicted block: excluded by stream order (2); the test with a tiny budget
  evicts on nearly every layer call and compares digests.
- hg1_flush is also reached from the batched path and the end of forward: promotions there are queued the same way;
  ring_start flushes before it snapshots the table (3).
- Another libm: ne1_setup already warns; adaptive changes nothing in that contract.

## Parameters chosen (results/n32/g359/sweep.json, 716 blocks, three measured traces replayed as tokens)
Hit share 0.36-0.48 over margin 1-4 x half-life 64-1,024; the net (hits x ~0.14 ms saved - uploads x 0.38 ms) is flat
over margin 2-4 and half-life 64-128. **margin 3** = ceil(0.38 ms upload / ~0.14 ms a hit saves) [calc, this host: an
H3 item for hwtune on other hardware], **half-life 128 tokens**: py 0.423 (3.5 uploads / token), cpp 0.440 (3.8),
gen 0.436 (8.1 over its 183 tokens), py then cpp 0.422 (3.1). The model at hit 0.42: **24.05 tok/s** on the bare engine
(18.54 at the static 0.197, measured 19.4), minus <= 1.5 ms / token of uploads: **>= 23.2 tok/s** [calc].

## Plan review applied (Codex, results/n32/g359/codex_plan.txt; it saw the plan text only)
#1 one engine thread; the cache and its table are written and read on the compute stream only (ne1_setup's blocking
copies, ne1_apply's uploads, the NE1 kernels, the batched pass's conversions); the copy stream fills ring_raw_ only.
#2 jobs_ lists the non-resident experts only and the consume loop reads a resident block from the cache: the test's
second request is a 60-row batched prefill after 39 adapted tokens, at budgets from 1 block to every block (none, mixed,
all resident). #3 / #8 the host tables change at the plan (before the flag release, while host_ridx_ is still the
layer's); a failed enqueue turns NE1 off (the cache is never read again) and rethrows. #4 only one-row calls count and
replace; ring_start flushes a pending job before it reads the table. #5 the clock is one-row layer calls: the counts
halve at multiples of half_life x MoE layers. #6 one serialized engine: the cache state persists across requests by
design, and only speed depends on it (byte_identical). #7 CARTHAGE_NE1=1 -> adaptive unless CARTHAGE_NE1_ADAPT=0;
rollback = unset CARTHAGE_NE1. #9 budgets 1, 3, 9, 16 of 16 blocks, margins 1-3, half-lives 4-128 on the tiny model,
two mutants (a wrong cache block in the batched pass, a wrong block in the table update) both fail the test.
#10 a row's candidates are distinct (top-k), the victim is searched again after each replacement over the whole cache.
#11 hits are scored before the call's replacements; batched rows are not counted. #12 parameters chosen on py + gen,
checked on cpp; gates: digest equal, decode >= the static 19.4 tok/s and within 15% of the model. #13 every run is a
fresh process. #14 a budget of 0 blocks turns the adaptation off; margin and half-life outside 1..1,000,000 refuse to load.

## Code review applied (Codex round 1, results/n32/g359/codex_r1.txt)
#1 ne1_plan's two vectors are reserved at setup (no allocation while the GPU waits on the flag). #2 picks are counted
in every NE1 mode (static too), tested. #3 the counters stay on stderr at release (one line per process); the per-response
JSON of Change 4 is dropped: nothing reads it (the queue and the test parse the release line). #4 a run with a one-line
placement file (empty blocks filled in use) and CARTHAGE_MOE_RING=2 (the ring wraps around skipped resident jobs).
#5 / #6 the replay refuses what the engine refuses (margin, half-life over 1,000,000; a pair outside the model).

Round 2 (codex_r2.txt): #1 placement files name model layers (as CARTHAGE_NE1_PLACEMENT): `--first-layer` maps them to
the trace's MoE layers in `--initial` and `--place`. #2 `--adaptive` needs `--experts`. #3 the cost model's `--ne1`: the
batched pass skips the cache's blocks at a decode hit share of 0 too.
Sanitizer smoke (tiny model, 3 blocks, margin 1, half-life 4, a two-slot ring, 10 uploads): memcheck 0 errors, racecheck
0 hazards [measured]; initcheck hangs on the HG1 wait with or without this change (registered: G367).

## Measured (queue n32g, 2026-11-14, results/n32/qg) against the predictions above
Bare engine, 512 tokens, 716 blocks: tokens identical on all-CPU / static / adaptive; 16.2 / 17.8 / **25.2 tok/s** (predicted
16.3 / 18.0 / 23.2-24.7); hit share 11.5% static, **45.3%** adaptive (predicted 12%, 42-44%); 4.1 uploads / token; the engine's
hits, picks and uploads (88,974 / 196,224 / 2,078) equal the replay of its route dump; VRAM 3,502 MiB (3,500). Served E2E-1:
5 of 5, 147.5 s (227.5 before), decode 23.5 tok/s (15.95), TTFT 2.16-2.17 s per 512-row pass (2.24-2.38), VRAM peak 3,506 MiB.
Misses explained: served decode above its 19-22 estimate (no per-answer ramp: the cache persists across turns); VRAM peak
+2.7% over the ~3,415 calc (the bare 3,502 was the right figure). Every miss is under 15%.
