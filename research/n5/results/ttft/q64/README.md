# N5 TTFT step 0: queue 64, the prefill trace (drafted 2026-11-12, not run)

`research/n5/gpu_queue64.sh` runs step 0 of research/n5/plans/2026-11-12_ttft_7b_prefill.md ("Step 0: trace first",
"Power and clocks"), plus the dense row and the persistence A/B. It runs after queue 63. Results go to
`research/n5/results/q64/`, which the queue creates.

| file | what |
|---|---|
| `q64_tools.py` | every helper: the clock sampler, the nsys clocks per kernel class, the ncu skips and summaries, the A/B verdicts, the cold-start driver, the persistence A/B, the report. Unit tests: `tests/test_q64_tools.py` (109 tests, CPU) |
| `q64_lib.sh` | the queue's shell helpers, sourced after queue_lib.sh and tested alone: `knobs_off`, `fresh`, `seal`, `seal_timed`, `pm_check`, `pm_restore`, `pm_guard`, `abba_fresh` |
| queue 63's `q63_session.py` / `q63_items.py` / `q63_verdict.py fp` / `have` | the 7B session driver, the ncu request file, the fingerprints (reused, not copied) |

Labels: [measured] comes from a named file, [calc] is arithmetic from the plan's measured rates and the .cbin header,
[estimate] is a judgement, and [prior] is a value the plan measured earlier, used here as the prediction.

## What the queue counts as a failure

This is a trace, not a gate. These are the only failures (sticky rc):
- a step's rc is not 0;
- the persistence state at the end differs from the start state;
- the tokens differ inside the OMP A/B or the persistence A/B (both levers are byte_identical);
- a timed A/B row is still `.disturbed` after two settles;
- ncu's profiled grids differ from the ones step 1's trace selected;
- the GPU-metrics sampler (nvidia-smi) exits before the command it samples ends;
- the dense log does not hold exactly one line for each of 4,096 and 13,500, each with a finite, positive TTFT and an
  agreed token;
- an A/B is not exactly A B B A (two distinct arms, four runs), or a run did not serve exactly the expected requests
  (`ab --expect 4096:8,4096:8,4096:8`; the persistence A/B: one case per request);
- an exit status is not exactly int 0, or a token / count is not exactly an int: `rc_ok` / `is_int` use `type(x) is
  int`, because `False == 0` and `isinstance(True, int)` hold in Python;
- any number is not finite and positive: one check, `q64_tools.pos`, covers every TTFT, READY time and report value;
- the report has a row with no valid measurement, or a [calc] row without a valid prediction (a model input such
  as a .cbin header that vanished): `complete` is false;
- an ncu launch lacks a number for any NCUM metric, or a column from any requested section (`q64_tools.SECTION_COLS`:
  a `*issue_stalled_*` column for WarpStateStats, `launch__occupancy_limit_*` for Occupancy,
  `sass__inst_executed_per_opcode` for InstructionStats);
- a cold-start request returns other than exactly the requested number of tokens;
- in the persistence A/B, the service state differs from the arm's at any of three reads: after the change, just
  before the cold run (after the settle), and just after it;
- an ncu launch in a summary lacks its nsys duration (`ncu_without_nsys` in report.json);
- any stored verdict the report reads fails its own pass condition again (`input_problems` in report.json). A cached
  file is read without its producer's exit status, so the report re-checks:
  - the S1 session records: rc 0, exactly one request of the queue's step-1 shape, 4096:16 (`S1_REQ`; a test keeps
    it equal to the queue's `P` / `N`);
  - every clocks JSON: `missing == []`;
  - `dense.json`: exactly one valid row per size;
  - every ncu summary: `grids_match` true, `missing == []`;
  - `ab.json`: `abba`, `tokens_identical` and `cases_ok` true, `failed` and `disturbed` empty;
  - `pm.json`: `tokens_identical`, `states_ok`, `restored_ok` and `finite` true, and `runs` exactly four, in the
    order off, on, on, off, each having served exactly one 4096:8 request (`PM_REQ`).

  A missing file is a problem too.
- a required kernel class lacks launches in the window, or has no nsys GPC-clock sample or no nvidia-smi sample, counted
  per class over all its launches, not per launch (`clocks --require`): S1 needs
  qgemm2, the attention class (PA2 on KV8V, PA1 on fp16) and rebuild_w4; S2 needs qgemm2 and either attention class;
- a request record lacks a non-empty `tokens_sha256` (an A/B never compares missing hashes);
- the persistence state cannot be restored. The EXIT / TERM / INT restore sets the start state, checks `systemctl
  is-active`, and retries once. If the state still differs, the queue stamps `HOST STATE NOT RESTORED ...` in the queue
  log and exits 1.

Every JSON file the helpers write is strict (`allow_nan=False`), and they read result files strictly too: a NaN makes
the file unreadable, which counts as unmeasured.

The queue refuses to start if `CUDA_VISIBLE_DEVICES` is set at all, even to an empty value. The sampler reads physical
GPU 0 (`nvidia-smi -i 0`), and the variable could renumber the engine's GPU. After each locked-clock ncu run the queue
reads GPU 0's `clocks_event_reasons.applications_clocks_setting`. If it is not exactly `Not Active`, the queue stamps
`HOST CLOCKS MAY BE LOCKED` and stops before any timed row. A KILLed ncu cannot unlock the clocks it locked, and the
queue never changes clocks itself. Every `systemctl` / `sudo` call is bounded by a timeout, in the shell trap and in
`pm-ab` alike, so a wedged daemon cannot hang the restore: it fails loudly instead.

The queue refuses to start, before it changes anything, unless `nvidia-persistenced` is exactly `active` or `inactive`
(a `failed` or `activating` state could not be restored). Before each arm, `knobs_off` unsets every `CARTHAGE_BPTS_*`,
`CARTHAGE_PF_*` and `CARTHAGE_LO_*` knob, plus the other engine and OpenMP variables the arms set, so no arm inherits a
stray value. A cached profiler row is reused only if its output files are present and non-empty. On every cache miss, `fresh`
deletes the stored `.rc` / `.fp` before the producer runs, so an interrupted rerun can never revive the old record over
outputs it has partly overwritten. It deletes the declared outputs too, so a producer that fails early leaves nothing
of the old run to be reported. The ncu rows' fingerprint includes
the hash of the current skip JSON, so a re-measured step 1 invalidates them. An A B B A block is reused only as a
whole: if any OMP member is stale, missing or disturbed, all four rerun. The persistence A/B always runs all four, and
only its `pm.json` is cached. If the host never settles before it (`s5/pm.disturbed`), the A/B fails and is not
sealed, so it is never reused. Step 1's fingerprint carries both sampler intervals (`SMI_MS`, `SESS_MS`), and step
2's carries `SMI_MS`. The sampler queries device 0 only (`nvidia-smi -i 0`), the device nsys profiles. The token files are
regenerated on every run.

S1 KV8V and the token files stop the queue (`gate`), because step 3's skips need them.

The report (`q64/report.json`, printed in `q64/report.log`) puts each prediction beside its measured value with the %
difference. A [calc] row more than 15% off is listed in `calc_misses`. A miss does not fail the queue: per the project
rule, it is a model bug to explain and register. A row with no valid measurement does fail it.

## Config

- **The 7B:** LO 0, 1 slot, DRAFT_TAU 0.4, OMP 10 threads, OMP ACTIVE except in step 4's B arm, the rope10240 sidecar,
  K 3. This is queue 63's B7. KV8V = `CARTHAGE_BPTS_KV=kv8v` with `CARTHAGE_BPTS_ATTN` unset (auto, family B). fp16 =
  neither set.
- **The request:** the first 4,096 ids of models/wikitext2-test.qwen25.i32. That is 16 full 256-row chunks, with no
  tail. Max_len is 4,128 = P + 16 + 16, the same in every 7B step, so the launch sequences of steps 1 and 3 match.
- **The dense model:** qwen2.5-1.5b-m0 (the 1.5B in queue 62) with its rope32768 sidecar (13,508 positions exceed the
  stored table).
- **Environment:** `VRAM_KILL_MB=3600` is exported. Every step passes its own CARTHAGE_* / OMP_* environment, and none
  is exported.
- **Reuse:** a stored result is reused while its fingerprint holds (q63_session.fingerprint). The fingerprint covers
  the binary, the model, the arguments (including the profiler flags), the environment and the input files.
  - Profiler rows store it as `TAG.fp` + `TAG.rc`.
  - Timed rows use `have` on the session record.
  - The persistence state is not in any fingerprint.
- **The clock sampler** (`q64_tools.py sample`) queries `timestamp,clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active`
  with `--format=csv,noheader,nounits -lms 100`. That is the brief's query plus `timestamp`, which places each sample on
  the nsys timeline (`TARGET_INFO_SESSION_START_TIME.utcEpochNs`), and `nounits`. It starts before nsys and stops
  however the command ends (a timeout's TERM is forwarded).
- **nsys:** `--gpu-metrics-devices=0` (checked in `nsys profile --help`, nsys 2025.6.3: the flag is `--gpu-metrics-devices`,
  not `--gpu-metrics-device`). `--gpu-metrics-frequency=5000` gives 2.8 samples in a median rebuild_w4 launch (0.56 ms in
  q63's n_13696) [calc].
- **Clocks per kernel class:** each GPU-metrics GPC / SYS clock sample and each nvidia-smi sample is assigned to the
  kernel class running at its instant, inside the request's prefill window `[start_ns, start_ns + TTFT]`. A sample
  taken while kernels of two classes overlap (e.g. a rebuild_w4 under a qgemm2 on another stream) belongs to neither:
  it is dropped and counted in the clocks JSON's `ambiguous` (`nsys`, `smi`). A kernel crossing a window edge counts
  only its part inside the window: `min(end, hi) - max(start, lo)`. The clipped intervals are the ones the samples
  are attributed to as well, so a sample outside `[lo, hi)` is never credited.
- **Timed rows settle inside the lock.** The OMP and persistence A/Bs run `$L ... q64_tools.py settled MARK IDLE --
  CMD`: the lock is taken first, then the wait for a quiet host (queue_lib's settle rule: 1-minute load < the preflight
  idle value + 1, at most 2 x 600 s), then the measurement, all under one hold. No other job can take the GPU between
  the quiet check and the run. A host that never quiets is still measured, but MARK (`.disturbed`) is set and the
  verdict fails. The trace rows (steps 1-2) keep `quiet` before the lock: they are traces, not A/B verdicts.
- **Every outer timeout is `timeout --kill-after=30s N`.** A child that ignores the TERM (e.g. a hung nsys under
  `sample`, which forwards TERM) is killed 30 s later, together with its process group.
- **The cold-start driver** writes the engine's stderr to `<record>.stderr`, never to an undrained pipe (a chatty
  engine would otherwise block).
- **Ceilings at the measured clock:** dp4a = SMs x 64 lanes x 8 ops x f, and fp32 = SMs x 64 x 2 x f. SMs and the
  compute capability come from the trace's TARGET_INFO_GPU. The lanes come from a per-CC table, so another GPU adds a row
  and is never guessed.

## Steps, durations [estimate], and the predictions each checks

The durations are scaled from queue 63 [measured]: the 7B READY in ~2 s, 4,096-token KV8V prefill ~12.3 s [calc]. The
"checks" column lists the [calc] / [prior] values the report compares.

| # | step | duration | checks (prediction) |
|---|---|---:|---|
| 0 | CPU: unit tests, the ids / request files | 1 min | the tools pass their tests before any GPU run |
| 1 | the 7B under nsys + GPU metrics + the sampler, KV8V then fp16, then the sqlite export and the clocks per class | 5 min | see the list below |
| 2 | the 1.5B `prefillprof 4096,13500 1 512` under the same trace (1 warm-up + 1 timed per length) | 3 min | 1.5B TTFT **15.2 s at 13,500** and 2.5 s at 4,096 [calc]: matmuls 1.310e9 weights x 2 x T at 6.6 TOPS + PA2 attention 2 x 12 x 128 x 28 x T² at 1.59 TFLOP/s. That reproduces the brief's "~15 s" (the plan file does not hold that number; this derivation is mine). Also the dense engine's clocks per class |
| 3 | ncu, KV8V, 3 kernels x 2 clock modes = 6 runs, 3 launches each | 12-20 min | see the list below |
| 4 | timed: OMP ACTIVE / PASSIVE / PASSIVE / ACTIVE, 3 x 4,096:8 per process, the A/B verdict | 4 min (+ settles) | PASSIVE / ACTIVE TTFT = 1.00, "0 to a few %" [estimate, plan lever 7 / F5]; tokens identical |
| 5 | timed: persistence off / on / on / off, one cold session (4,096:8) each after 20 s idle, the state restored | 3 min | on / off TTFT = 1.00 [estimate]; cold start to READY on <= off (the plan gives a direction, no number); state restored; tokens identical |
| 6 | CPU: report.json | < 1 min | all of the above, % difference, the 15% flag |

**Total: about 30-40 min** [estimate], within the 60 min target. The ncu replay cost is the main uncertainty: q63 DR8
measured ~4 s per replayed launch with 4 metrics, and this metric set needs more passes. DR6 below measures it.

**Step 1 checks, at 4,096 tokens.** All are scaled from the plan's 13,496-token table:
- **TTFT:**
  - KV8V **12.29 s** [calc]: linear 33.5 x T / 13,496 + PA2 23.0 x (T / 13,496)².
  - fp16 **17.16 s** [calc]: the same, with PA1 = 3.3x PA2.
- **GPU seconds per class [calc]:**
  - KV8V: qgemm2 8.11 s, prefill_flash 2.12 s, rebuild_w4 1.76 s (16 of 53 rebuilds).
  - fp16: PA1 (`prefill_attention`) 7.00 s.
- **Clocks and power in qgemm2 / flash / rebuild [prior]:** SM 1,605 MHz (1,590-1,620), memory 6,001 MHz, power 50 W.
- **Ceilings at the measured clock [calc]:** dp4a 11.5 TOPS and fp32 2.9 TFLOP/s.
- **Rates:**
  - qgemm2 6.6 TOPS: 2 x 6.525e9 header weights x T / its seconds.
  - PA2 1.59 TFLOP/s: 7168 T² x 28 / its seconds.
  - rebuild 59 GB/s (F1): 16 x 6.525e9 B / its seconds.

**Step 3 checks [calc unless noted]:**
- **qgemm2, per launch:** gate **5.23 ms** (2 x 256 x 18,944 x 3,584 at 6.65 TOPS) and down **5.17 ms** (at 6.73),
  in each clock mode.
- **prefill_flash late chunk: 9.16 ms per launch.** This is the last chunk's causal FLOP (rows 3,840-4,095) at
  1.59 TFLOP/s.
- **rebuild_w4 gate / down, 67.9 MB each:**
  - locked: x5's 143-148 GB/s [prior];
  - none: the same [estimate], if F1's 59 GB/s is DMA contention rather than the clock.
- **Each profiled launch against its own nsys duration:** the trace stores both (`s3/*.skip.json` `nsys_us`). In
  `none` mode the ratio isolates profiler effects; in `locked` mode it isolates the clock.

**Launch selection (steps 1 -> 3).** ncu's `--launch-skip` counts the launches that match its kernel filter from process
start. `q64_tools.py ncuskip` takes the KV8V trace and finds the last 3 launches of the kernel inside the request's
prefill. It stores their index from process start (load included), their grids and their nsys durations.

The last 3 launches are:
- qgemm2 and rebuild_w4: gate, up, down of layer 27 of the last chunk. These are forward_prefill's last three linears
  (engine_bpts.cu:1494-1530); the trace shows qgemm2 grids 296x2, 296x2, 56x2.
- prefill_flash: layers 25-27 of the last chunk.

No shape is hard-coded. After ncu, `q64_tools.py ncu --expect` refuses a capture whose grids differ.

## Preflight dry runs (for the orchestrator, under the lock, each <= 2 min)

Commit the new files first: preflight refuses untracked files (ql_check_tree). Announce the queue to the ~/Dev/gpu
session (shared GPU).

```bash
cd /home/anarchy/Dev/nvidia
L="python3 tools/measuring_lock.py run --"; H=research/n5/results/g208/q63; S="python3 $H/q63_session.py"
T64="python3 research/n5/results/ttft/q64/q64_tools.py"; BIN=build/carthage-bpts; M=models/cbin
F=$M/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin
B7="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_NUM_THREADS=10 CARTHAGE_ROPE_TABLE=$M/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin OMP_WAIT_POLICY=ACTIVE"
KV="CARTHAGE_BPTS_KV=kv8v"; D=/tmp/claude-1000/-home-anarchy-Dev-nvidia/q64dry; mkdir -p $D
```

The dry runs:
- **DR0 (CPU):** the tools and the syntax: the tests, `bash -n` and queue_lint.
  ```bash
  python3 -m pytest -q -p no:cacheprovider tests/test_q64_tools.py && bash -n research/n5/gpu_queue64.sh && \
    python3 tools/queue_lint.py research/n5/gpu_queue64.sh
  ```
- **DR1 (< 5 s):** the sampler fields on this driver.
  - The first query: expect 1 line of 5 fields, ending in a hex reason mask.
  - The second, the queue's clock-lock check: on an idle GPU it must print exactly `Not Active`, or the queue would
    stop after its first locked ncu run. Repeat it right after DR6's locked run; it must still print `Not Active`.
  ```bash
  nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active \
    --format=csv,noheader,nounits
  nvidia-smi -i 0 --query-gpu=clocks_event_reasons.applications_clocks_setting --format=csv,noheader
  ```
- **DR2 (< 10 s):** the GPU-metrics device ID and metric set. Expect GPU 0 and a TU117 set (`tu10x`).
  ```bash
  nsys profile --gpu-metrics-devices=help; nsys profile --gpu-metrics-set=help
  ```
- **DR3 (< 5 s):** the persistence unit, its state, and passwordless sudo. Change nothing.
  - Expect `inactive` per the plan, and `sudo-ok`.
  - Also list the graphics processes: if Xorg holds the NVIDIA device, persistence cannot change cold start (record it).
  ```bash
  systemctl cat nvidia-persistenced > /dev/null && systemctl is-active nvidia-persistenced; sudo -n true && echo sudo-ok
  nvidia-smi --query-compute-apps=pid,name --format=csv; nvidia-smi | grep -i -A3 processes
  ```
- **DR4 (~1 min):** step 1 at 1,024 tokens, KV8V.
  - Check that the trace has GPU_METRICS with a GPC clock, and that every class has nsys and smi samples.
  - Then check ncuskip: qgemm2 grids `["296x2","296x2","56x2"]`, rebuild `["148x112","148x112","28x592"]`.
  ```bash
  env $B7 $KV $L timeout 300 $T64 sample $D/s.csv 100 -- nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --gpu-metrics-devices=0 --gpu-metrics-frequency=5000 --force-overwrite true -o $D/k $S $BIN 3 1056 $D/k.json \
    --sample-ms 100 1024:16 && nsys export --type sqlite --force-overwrite true -o $D/k.sqlite $D/k.nsys-rep && \
    $T64 clocks $D/k.sqlite $D/s.csv $D/k_clocks.json --session $D/k.json && \
    for k in qgemm2_kernel rebuild_w4_kernel prefill_flash_kernel; do \
      $T64 ncuskip $D/k.sqlite $k $D/k.json $D/$k.skip.json && cat $D/$k.skip.json; done
  ```
- **DR5 (~40 s):** the dense CLI at 2,048.
  - Expect one `{"S": 2048, ...}` line with `first_token >= 0`.
  - A rope error means the sidecar path is wrong.
  ```bash
  $T64 ids 13500 $D/ids.txt && env CARTHAGE_BATCH_IDS=$D/ids.txt \
    CARTHAGE_ROPE_TABLE=$M/qwen2.5-1.5b-m0.rope32768.bin $L timeout 120 build/carthage-native prefillprof \
    $M/qwen2.5-1.5b-m0.cbin 2048 1 512 | tee $D/d.log && $T64 dense $D/d.log $D/d.json 2048
  ```
- **DR6 (~2 min):** ncu with the full metric list and sections on 1 qgemm2 launch, in both modes.
  - It measures the per-launch replay cost: x 3 launches x 6 runs sets step 3's duration. If one launch takes more than
    ~60 s, drop `--section InstructionStats` first.
  - It also checks the names: an unknown metric makes ncu exit non-zero. Drop it from NCUM and record that.
  - Then check the CSV:
    - every NCUM column is present;
    - the `*issue_stalled_*_per_issue_active.ratio` columns exist (WarpStateStats);
    - the `Grid Size` column parses, and `sass__inst_executed_per_opcode` shows its format;
    - the section columns `q64_tools.SECTION_COLS` requires exist. If ncu names them differently, fix the patterns
      before the queue: otherwise every S3 summary fails.
  ```bash
  eval "$(grep -E '^NCU[MS]=' research/n5/gpu_queue64.sh)"  # the queue's own metric list and sections
  python3 $H/q63_items.py req 1024 1 $D/req.txt && \
  SK=$(python3 -c "import json; print(json.load(open('$D/qgemm2_kernel.skip.json'))['skip'])") && \
  for cc in none locked; do CCF=""; [ $cc = none ] && CCF="--clock-control none"; \
    /usr/bin/time -f "%e s" env $B7 $KV $L timeout 300 ncu --target-processes all --kernel-name "regex:^qgemm2_kernel" \
    --launch-skip $SK --launch-count 1 $CCF --metrics "$NCUM" $NCUS -f -o $D/n_$cc $BIN session $F 3 1056 \
    < $D/req.txt > $D/n_$cc.out 2> $D/n_$cc.log; tail -2 $D/n_$cc.log; \
    ncu --import $D/n_$cc.ncu-rep --csv --page raw > $D/n_$cc.csv && head -c 3000 $D/n_$cc.csv; done
  ```
- **DR7 (~1 min):** one cold run without nvidia-smi.
  ```bash
  env $B7 $KV $L timeout 120 $T64 cold $D/c.json $BIN 3 1056 1024:8 && python3 -m json.tool $D/c.json | head -20
  ```
- **DR8 (CPU):** the report on the dry-run outputs. Copy `$D/k.json` / `$D/k_clocks.json` into a scratch
  `s1/kv8v*.json`, then run the report. The rows fill, and the TTFT prediction is computed at T = 1,024. It exits 1,
  because the other steps' rows are unmeasured; that is expected here.
  ```bash
  mkdir -p $D/r/s1 && cp $D/k.json $D/r/s1/kv8v.json && cp $D/k_clocks.json $D/r/s1/kv8v_clocks.json && \
    $T64 report $D/r $D/r/report.json | head -25
  ```

Step 5 is not dry-run. It changes a system service, and DR3 checks everything it needs except the cold-start number
itself. If the orchestrator wants a dry run, the full A/B at 1,024 takes ~2 min:
`env $B7 $KV $L timeout 300 $T64 pm-ab $D/pm $BIN 3 1056 1024:8 --settle-s 20`. It restores the start state itself.

## Not mapped, or mapped with a deviation

1. **"~15 s [calc] at 13.5k for the 1.5B"** is not in the plan file (searched). The report uses my derivation (step 2
   row), which gives 15.2 s. The plan should record it.
2. **ncu "3 launches each" for qgemm2 gate and down.** One ncu filter cannot pick 3 gate *and* 3 down launches. ncu
   cannot tell down from q / o: all three use grid 56x2, and `--filter-mode per-launch-config` cannot see K. The queue
   profiles the last 3 qgemm2 launches of the prefill: gate, up, down of layer 27 in the last chunk. That gives 2
   gate-shape launches and 1 down. For 3 downs, raise `--launch-count` to 17 (from the gate of layer 25: three
   layers' gate / up / down plus q-o in between), at ~5x the ncu time. rebuild_w4 is handled the same way.
3. **prefill_flash is profiled at T = 4,096,** in the last chunk (keys up to 4,096). The prefill share it explains (40%)
   was measured at 13,496. PA2's grid is the same per chunk (4 x 29 blocks), but its per-block work grows with T, so
   the bound at 13.5k is inferred from 4k [estimate]. A 13.5k ncu row needs the 13,696 RoPE sidecar and 57 s of prefill
   per run. It is left out to keep the queue under 60 min.
4. **ncu's default mode locks clocks** (boost, falling back to base) while it profiles. The brief asks for it, and ncu
   restores the clocks afterwards. Nothing else in the queue touches clocks or power limits.
5. **The persistence A/B needs a session driver without nvidia-smi.** q63_session starts two `nvidia-smi -lms` samplers
   before the engine, and they would keep the driver initialised and hide the effect. So `q64_tools.py cold` repeats
   q63_session's request loop (its parse_req / MODEL / TOKENS are imported, not copied). It is a second copy of a small
   loop: register it (H) with the plan to add `--sample-ms 0` to q63_session.
6. **`q64_tools.py sample` overlaps `research/n5/clocked.sh`.** clocked.sh is fixed to `decodeprof`; sample is generic.
   One copy should remain (H).
7. **The persistence settle (20 s) and the GPU-metrics rate (5 kHz) are stated trace parameters, not derived.** 20 s is
   my estimate of the driver's teardown after its last client; DR3's process list shows whether anything holds the
   device. Register both as H3 rows, or derive them: a teardown probe, and the rate from the shortest kernel class in the
   trace.
8. **Power is nvidia-smi `power.draw`,** which recent drivers average over ~1 s. `power.draw.instant` may exist on this
   driver; DR1 can try it.

## FIXES rows owed (the register is a tracked file; the orchestrator adds them in the commit that lands this queue)

- Items 1, 2, 5, 6 and 7 above.
- **queue_lib's settle-then-lock gap (Codex q64 r7 #1), every queue using the pattern.** queue_lib's `settle` (via
  queue 63's `quiet`, and every `settle; step ... $L ...`) runs before `$L` takes the lock. Another job can acquire the
  GPU between the quiet check and the measurement, and the row is still accepted as quiet. Queue 64 avoids it with
  `q64_tools.py settled` inside the lock. The fix belongs in queue_lib.sh, as a settle run inside the locked command for
  every timed row; the coordinator registers it there.
- **The post-step `idle` runs after the lock is released (Codex q64 r9 #4, declined here: the same lock-gap class as
  the settle-then-lock row).** Another compliant queue can take the lock and start GPU work before `idle` runs, so this
  queue stops with "GPU not idle" although its own step was clean. That fails safe (a stop, never a false pass); the
  fix belongs in queue_lib.sh with the settle row.
- **queue_lint E38 cannot see past `timeout` options.** With `timeout --kill-after=30s N CMD`, its `AFTER_TIMEOUT`
  regex takes `--kill-after=30s` as the duration and `N` as the command, so a shell function handed to such a
  `timeout` is no longer caught (checked: `problems("f() { :; }\nstep x y timeout --kill-after=30s 60 f")` returns
  `[]`). Queue 64 hands no function to `timeout`, but the lint's protection is lost for every option-carrying timeout.
  The fix is to skip `-k` / `--kill-after[=]` / `-s` / `--signal[=]` / `--foreground` / `--preserve-status` before the
  duration.
- The ncu replay cost per launch at this metric set, from DR6. It is a model input for every later ncu queue.
- After the queue:
  - any `calc_misses` in report.json (the 15% rule), explained;
  - F1 (rebuild 59 vs 145 GB/s), F5 (OMP) and F8 (persistence), each closed or updated with q64's numbers;
  - the step-0 "done" criterion: every class row has a measured clock and a measured bound (ncu stall / pipe split).
