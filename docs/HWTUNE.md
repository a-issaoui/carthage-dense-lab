# HWTUNE - engine runtime settings from the hardware profile (design, 2026-10-17; plan item HWT1)

User requirement (2026-10-17): the engine detects the machine and picks the right configuration every time; a different
CPU / RAM / PCIe link / GPU must keep working without hand edits. Nothing machine-specific is hard-coded.

## What exists (tools/hwprofile, docs/phase4/DESIGN.md §2)
- detect.py: GPU (cc, SMs, VRAM, L2), CPU (model, cores, threads, caches, ISA), RAM, PCIe gen/width, governor, thermal.
- probe.py --quick / --full (NOT CARRIED into this tree, 2026-10-27: hwbench, fullprobe.py and hwprofile.calibrate
  were removed because their inputs never came over; `python3 -m hwprofile.probe` refuses) [2026-10-18: --full runs readbw / cuda_ctx_probe / bwtest / handoff_probe (tools/hwprofile/fullprobe.py) and hwprofile.calibrate refits every constant file into this machine's store - FOUND_ISSUES M2]: hwbench (DRAM / PCIe / VRAM / compute / launch), dram_read_vs_threads (build/readbw),
  cpu_expert_kernel, cpu_gpu_handoff -> "measured" records with provenance and conditions.
- resolve(): the profile whose identity + software + policy key matches the detected machine; a changed machine or
  changed calibration conditions -> refused (stale), never silently reused.
[RESOLVED: (1) HWT1b DONE 2026-10-17 20:44 - settings in the per-model tuning store; (2) E9 - engines detect the ISA, the arch is pinned at build, settings reach them via the worker env] Missing: (1) engine settings (CPU threads per stage, binding) are not in the profile; (2) the engines never read the
profile; (3) the harness runs the binaries with libgomp defaults (PREREG_OMP1: 12 unbound threads + 2 spinners on 12 CPUs).

## Design: three layers, each a fallback for the next
L0 derived defaults (always available, no probe; provenance "derived-from-detection"): from the detected topology
   (/sys cpu -> core map, SMT, ISA): one thread per physical core, bound to cores. A reserved core is NOT a default
   (tested as an arm). Never fails: a missing / stale profile -> L0 + a stderr line.
L1 tuned (carthage-probe --tune; CPU-only kernel sweeps + the existing probes; minutes, GPU idle, nothing else running):
   decision-oriented: representative stages first (BPTS residual_m at the shipped M / N x K, MoE CPU expert accumulate),
   T in {3, 4, 6, 8, 12} x placement {cores, threads} x wait {active, passive} x reserved core {0, 1}, quiet AND with
   concurrent load; expand only where results differ beyond noise.
   Load arms represent real bottlenecks, not one arbitrary loop: (i) scheduling interference = one runnable busy
   process (the observed stall mechanism, OMP1 S1); (ii) DRAM contention = one streaming-copy process (the residual and
   CPU experts are DRAM-bound); (iii) serving = the Python server's own host work (tokenize / detokenize / stream) at
   the measured rate. A config is judged per arm; none is collapsed into one score.
   Winner rule (fixed before any sweep is inspected): candidates timed in interleaved rounds (paired per round);
   per pair, the median of per-round ratios with a round-bootstrap 95% CI (the ROUND is the sampling unit: repeats
   inside a round are first reduced to one value per candidate; moving-block bootstrap over rounds, as in E1, for
   drift / thermal autocorrelation; block length = E1's rule, the first lag whose autocorrelation of the per-round
   ratios is < 0.2, capped at rounds // 10; if no lag up to the cap qualifies, dependence is unresolved -> UNDECIDED
   (never the capped lag as if it qualified; E1 checked 2026-10-17: no session hit its cap, max lag 30 of 92 for 0.6B
   s1); at least 20 rounds per pair is a floor, not power - too few effective blocks shows as a CI that cannot clear 2%,
   i.e. UNDECIDED -> the simpler config stays); a candidate replaces the simpler one only if
   the CI lies entirely beyond 2%. Otherwise the simpler config (fewer threads, then cores-before-threads, then
   active-before-passive) is kept - no noisy winner.
   Each "tuning" record is keyed on its own dependencies, invalidated per entry: {stage, M, N, K, quant format,
   kernel source digest, compiler, OpenMP runtime version, RAM config (channels, speed), CPU identity} + provenance
   "probed-tune" + conditions. Correctness is a hard filter: a config whose outputs differ is never selectable.
L2 runtime guard - DIAGNOSTIC ONLY in the first version (review 2026-10-17): each stage keeps a moving median of its
   own time and logs windows > 1.5x its tuned time with context (other runnable processes, CPU freq, thermal, GPU
   busy). It changes nothing. Adaptation is a separate hypothesis: only a switch to a MEASURED alternative config
   (e.g. OMP1 / L1's best-under-load), with hysteresis and fixed bounds, after its own prereg shows it helps.

## Engine side
- The launcher / harness resolves the profile (python resolve()) and passes its path as CARTHAGE_HWPROFILE; the binary
  reads "tuning" via native/hwprofile.h (extended) and, without it, computes L0 from /sys itself.
- ONE affinity mechanism, OpenMP's own: the launcher sets OMP_PLACES / OMP_PROC_BIND / OMP_WAIT_POLICY from the profile;
  a binary started without them sets them and re-execs itself once (libgomp reads them at library load, before main).
  Per region `num_threads(tune(stage, M))`. Placement verified: each worker logs sched_getcpu() once at startup.
  Re-exec is strictly one-shot: guard variable CARTHAGE_OMP_REEXEC=1 set before execv; if it is already set and the
  settings are still missing -> run on with L0-as-found + a stderr line, never exec again. execv(/proc/self/exe, the
  original argv) with the original environment plus only the added OMP_* keys; exec keeps the PID, so exit status and
  signal behaviour are the process's own. Tests: argv with spaces / empty args, guard already set, exec failure ->
  continue without re-exec, exit code and SIGTERM propagation.
- Numerics: every CPU stage must have a thread-count-independent reduction order (BPTS residual: output-column split;
  MoE: closure determinism matrix class A for 6 -> 3 threads and bound -> unbound). A stage that is not invariant may
  not be tuned (checked by tests: outputs at T = 1, 3, all equal bit-for-bit).

## Order (plan)
1. PREREG_OMP1 (DONE 2026-10-17 14:26): t10 (ACTIVE + 10 threads = logical CPUs - 2 engine spinners) adopted for the MoE
   cells; 7B repeat PREREG_OMP1R. Input to L0 (not a protocol change): the derived default must subtract the engine's
   own spinning host threads; "one per physical core" (s6) was robust but not the best. HWT1a tests both as arms.
2. HWT1a sweep: CPU-only per-stage T x placement table on this machine (after OMP1; no timing run in parallel). If the
   per-stage optimum does not differ by > 2% from one global setting, L1 stores one setting (same plumbing, less table).
3. HWT1b invariants (review 2026-10-17, after OMP2): (i) a profile "tuning" entry overrides L0 only when resolve()
   finds it valid for the current hardware + software keys; (ii) missing / stale / invalid tuning -> L0, deterministic,
   inference always starts (a stderr line, never an abort); (iii) affinity scope is explicit: the adopted MoE settings
   are OpenMP's PROCESS-level binding (OMP_PROC_BIND / OMP_PLACES, initial thread included) - worker-only affinity is a
   separate implementation and hypothesis, never introduced implicitly by the profile integration. Per-cell config of
   record after OMP2: MoE cells t10 + close / threads; the 7B t10 unbound (selective, per measured workload).
   HWT1b plumbing: hwprofile "tuning" schema + probe --tune + native loader + per-region num_threads + affinity + L0;
   tests (numerics invariance, missing / stale profile -> L0); Codex; fast check; certificate.
4. HWT1c L2: diagnostic logging ships with HWT1b; any adaptive policy only after its own prereg.
Decision after OMP1 (review 2026-10-17): the sweep answers two separate questions - (1) does per-stage config beat
ONE shared profile-derived setting in a paired end-to-end comparison; (2) does the preferred config stay competitive
under each representative load arm. If neither supports the extra complexity, one profile-derived setting ships.
Success metric (review 2026-10-17): reproducible paired end-to-end decode gain at identical outputs, without worse
behaviour under concurrent host work - not "different optimal thread counts were found".
Portability check (master plan rule): no constant in the engine names this CPU; a second machine runs probe --tune once.

## Amendment 2026-10-17 (after HWT1a; design only, the winner rule is unchanged): model-guided screen
Layers: A hardware model = tools/hwprofile detect (topology, ISA, caches, RAM); B calibration = probes + the HWT1a
stage bench (per-entry keys above); C workload model = tools/costmodel_v4.py + the per-layer critical-path floor of
bench/step5/f90/rf1_floor.py (sum over layers of max(GPU_l, CPU_l), not a sum of stage times); D validation = the paired
end-to-end rule. New step between B and D: a stage gain is sent to an end-to-end test only if its EXPOSED critical-path
bound (the cost model with the calibrated stage delta) can cross the adoption threshold; otherwise it is recorded and
not tested (memory price-against-exposed-time). Worked example, OMP2 7B: quiet residual delta 1.4 ms of a ~117 ms verify
step -> the RESIDUAL TERM can add <= 1.2% even fully exposed; dram delta ~6 ms -> <= ~5%. Binding also changes terms the
stage bench does not see (host scheduling, GPU submission), so OMP2's coverage is incomplete -> UNKNOWN -> tested; a
larger end-to-end change would be evidence of those other effects, not a violation of the bound.
Screen outcomes (review 2026-10-17): SKIP only when the model covers EVERY term the change touches and the covered bound
is below the threshold; TEST when the bound can cross it; UNKNOWN (incomplete coverage, e.g. an uncalibrated term or a
change with side effects outside the modelled stages) -> calibrate the missing term or test - never a zero bound and
never a rejection. MoE needs the per-token CPU-expert
fraction of the shipped placement (next calibration term). Contention terms stay MEASURED and labelled with their load
(HWT1a: one streaming copy halved both stages vs a 10-30% prediction) - the model screens tests out, it never selects a
winner. Results transfer between machines as model structure, never as numbers: another machine recalibrates B.

## HWT2 - every model, every step, on any machine (plan item, written 2026-10-17 19:55; user: "so every single model uses the hardware the optimal way in every step")
Goal: for every certified model x every execution step x every hardware resource, the knob that controls it has a
SOURCE that survives a hardware change: detected (L0), probed (L1, keyed), or derived by the planner / cost model from
detected + probed facts. A value measured on this laptop and written as a constant ("measured-here") is allowed only
as a tuning entry keyed to this machine (invalid elsewhere -> re-derive / re-probe), never as the engine default.
Adoption stays the paired end-to-end rule; the cost model only picks which cells to test (SKIP / TEST / UNKNOWN).

Matrix axes. Steps: load (disk -> RAM -> VRAM, pinned buffers), prefill, decode, speculative draft / verify, KV /
context growth, CPU-offloaded stages (BPTS residual, MoE CPU experts), host <-> device transfers, serving (server host
work, batching / slots), multi-model (AG2). Resources: GPU (SMs, cc, VRAM, L2), PCIe link, CPU (cores, SMT, ISA,
caches), DRAM (channels, bandwidth), disk. Models: every certified model + the 3 CPU+GPU cells.

Knob inventory (2026-10-17, from the engine's getenv list + config_of_record + kernels; classification of the
"?" rows is item HWT2a's first output):
| knob | resource / step | current source | status |
|---|---|---|---|
| OMP threads / wait (CPU stages) | CPU, residual + experts | L0 derived + tuning entry | HWT1b DONE 2026-10-17 20:44 (entries recorded, tuning/53bf983e51b40656.json) |
| OMP bind / places | CPU, MoE experts | tuning entry, MoE models ONLY (scoped per model: binding pins the main thread of every model on the engine) | HWT1b DONE 2026-10-17 20:44 |
| GEMV / qlinear launch geometry | GPU, decode + prefill | detected SM count (kernels/carthage_qlinear*.cu) | detected - OK; variant switches (CARTHAGE_GEMV*, QGEMM2) ? |
| CARTHAGE_EXPERT_GPU_MB (2250 dsv2, 1500 qwen-moe) | VRAM, MoE | planner budget (planner_s1.budget) vs record constants | ? derive-or-key |
| CARTHAGE_NE1_PLACEMENT file (dsv2) | VRAM + PCIe, MoE | SCP output measured here (routing stats + this GPU) | measured-here: regenerate on profile change |
| CARTHAGE_LO_CACHE_MB 240 (7B) | VRAM, BPTS | measured here at cap 3400 | measured-here: derive from free VRAM + cost model |
| K 3, CARTHAGE_DRAFT_TAU 0.4 (7B spec) | GPU vs CPU speed ratio | measured here | measured-here: derive from cost model |
| CARTHAGE_MAX_LEN / CTX / KMAX | VRAM, KV | per run | ? max context from VRAM (always state it) |
| CARTHAGE_DENSE_PREFILL_CHUNK | GPU, prefill | default | ? |
| CARTHAGE_MOE_RING / MOE_BATCH_MIN / STREAM_LAYERS / PIPELINE / ZERO_COPY | PCIe + VRAM, MoE / streaming | defaults | ? (ZERO_COPY depends on the link / integrated GPU) |
| CARTHAGE_EMBED_HOST | VRAM vs PCIe | default | ? |
| VRAM cap (3400 / 3600) | VRAM | policy, profile key | policy - stays explicit |
| load path (read threads, pinned staging size) | disk + PCIe, load | defaults | ? not measured |
| server host work, slots | CPU + GPU, serving | HWT1a-serving filed; slots from VRAM gate (I') | partial |

Sub-items (order):
1. HWT1b finish (DONE 2026-10-17 20:44): tuning entries scoped per model (bound only for qwen1.5-moe + dsv2-lite; every other model on
   carthage-native = L0 unbound; 7B = t10 on carthage-bpts), tests that a dense model never gets a bound entry,
   record after the fast check passes. Fast check fix: tools/fast_check.py now compares on the certificate's lineage
   (gate v3 / *.v2base) - the first post-v3 fast check failed on the pre-v3 baseline, not on the change.
2. HWT2a inventory tool (DONE 2026-10-17 21:00, docs/KNOBS.md): generates the table above from the source (getenv list, config_of_record, planner outputs),
   classifies each knob detected / probed / derived / measured-here / default, and fails CI-style on a new knob with no
   class. Every "?" row resolved with evidence (code read or measurement), not by assumption.
3. HWT2b measured-here -> derived: for each measured-here knob, either a derivation from profile facts (planner /
   cost model, validated against the measured value here: it must reproduce the shipped choice) or a re-probe trigger
   keyed like the tuning store. Order by exposed critical-path time (price-against-exposed-time): LO_CACHE_MB +
   K / TAU (7B), EXPERT_GPU_MB + NE1 placement (MoE), then the rest.
4. [STATUS 2026-10-18: steps A-C DONE 10-17 (worker, capi budget, qwen-moe-native) + dsv2-lite-native 10-18 (FI #2) + qwen3-0.6b-native (FI #40); Q3 contention = FI #17 OPEN; load path / prefill M not started] HWT2c uncovered steps: load path (time to first token after start; read threads / pinned size), prefill CPU use
   (does BPTS prefill hit the residual at large M - the M dimension is a tuning key), serving (HWT1a-serving: measure
   the server's CPU demand first), multi-model (AG2: two engines must not each take L0 = all CPUs - L0 must divide the
   allowed CPUs between co-resident engines; test with two engines running).
5. [DONE 2026-10-18 00:34, f14764d3 + 13a2fb26: affinity masks found + fixed FI #28; synthetic 2x-GPU profile passes every resolver, tests/test_synthetic_profile.py] HWT2d portability test without new hardware: run L0 + resolve under restricted affinity masks (taskset: 4 CPUs,
   no-SMT sets, odd counts) and a synthetic profile (different VRAM / SM count) -> every knob still resolves, nothing
   crashes, choices move in the predicted direction. Real second hardware stays the closure-program gate.
6. Open hypotheses kept: worker-only affinity (separate HWT1b hypothesis, only if a cell needs it); the 12-thread
   regression mechanism (not isolated); MoE per-token CPU-expert fraction (screen calibration term); HWT1c diagnostic
   L2 logging (changes nothing).
7. After HWT2 (hypothesis only, user 2026-10-17): BX1 - BPTS plane split for MoE experts / 14B dense; see the BACKLOG
   state pointer. History check first; prereg only for a new decision-relevant experiment.
Per-model status rule: a model counts as "uses the hardware optimally" only when every knob on its row has a source
class other than default / ? AND the knobs that matter by the screen have an end-to-end paired result on this machine.

## HWT2b-LO - 7B low-plane VRAM cache (design 2026-10-17 21:05; user review: constraint vs performance-selected parameter)
Facts (code + history, no new run): native/engine_bpts.cu caches whole layers from layer 0 while
`CARTHAGE_LO_CACHE_MB` (MiB) allows; one 7B layer's low planes = sum over q k v o gate up down of (k / 32) * n * 4 B =
27.78 MiB -> 240 MiB = 8 layers (222.3 MiB; 9 need 250). History: 240 was "leftover VRAM" when the engine peaked at
3015 MiB (BPTS_NATIVE step 5); sweep (R7b(3)) 240 22.85 / 350 23.21 / 460 24.61 tok/s (16 layers, peak 3606 MiB) /
570 OOM; in-cap headroom at 3400 with 240 = 66 MiB (~2 layers, <= ~1%: below the bar). The cache size is ALSO a
numerics choice: cached layers compute the residual on the GPU (one rounding), uncached on the CPU -> greedy tokens
differ (test ppl 460 6.8992 vs 240 6.8975); the certificate pins 240.
Classification: the HARDWARE CONSTRAINT is the capacity bound n_max (how many layers fit); the shipped value is a
SELECTION below the bound (numerics pinned + gain under the bar), not a capacity result. So HWT2b derives the bound,
and the selection stays a recorded decision.
1. Inputs: cap = profile policy vram_cap (MiB; the run's declared cap wins, e.g. VRAM_KILL_MB=3400); margin = profile
   policy vram_margin (20 MiB, independent of this knob); base(max_len, slots, K) = the engine's VRAM at LO 0 - from a
   NEW BPTS component model (tools/vram_model.py v3.1 is frozen and dense / MoE only) mirroring engine_bpts.cu's
   allocations (hi planes, scales / offsets, LM head, KV(max_len, slots), activations / verify rows (K), ring slot =
   largest layer's lo bytes, CUDA context); per_layer = from the .cbin layer shapes.
2. Derivation: n_max = clamp(floor((cap - margin - base) / per_layer), 0, L); budget_mb = n_max * per_layer rounded up
   to 1 MiB. Pure capacity: says nothing about speed (more cached layers move CPU work to the GPU, which the cloud
   review found is the binding side at K 3) or numerics.
3. Compatibility on this laptop: NOT equality with 240 (that would fit the margin to the answer: with margin 20 the
   bound is 9-10 layers). Required instead: (a) the BPTS component model reproduces the measured peaks within a fixed
   tolerance (+-20 MiB, declared before comparing): 3354 MiB (ctypes, max_len 2048, LO 240), 3334 (harness, 66 MiB
   headroom), 3606 (LO 460 sweep) - each at its recorded max_len / K; (b) shipped 8 <= n_max at cap 3400 (feasible);
   (c) the 570 OOM is predicted over the physical VRAM.
4. Limits: base model fails (a) -> the bound is UNKNOWN and the shipped value stays (never a guessed bound); profile
   stale / no cap -> refuse (no bound) and the shipped value stays; a bound below the shipped value on a new machine ->
   the bound wins (fit beats speed) and the result is a NEW numerical config, which needs the quality bar before any
   claim; a bound above it -> the extra layers are a performance hypothesis (screen TEST), never auto-applied, since
   they change numerics.
K, TAU, PIPELINE next, by their actual dependencies: K and TAU are acceptance x cost calibration parameters (model +
workload + CPU / GPU ratio) - they stay measured / calibrated entries keyed like the tuning store unless the cost model
predicts their optimum within its own error; PIPELINE depends on overlap / contention and stays measured. Each gets the
same 4-part write-up; a parameter the cost model cannot predict reliably is reported as such, not given a formula.
HWT2b-LO peak conditions recovered + model check FROZEN (21:11, before any BPTS VRAM model exists; user review 2026-10-17):
- Every point is `carthage-bpts session MODEL K max_len` with max_len 1024 (harness adapter_bpts.py default, the
  R7b(3) sweep explicitly), K 3 (one K 4 block: same memory); peak = nvidia-smi memory.used (DEVICE total, sampled; the
  harness also records idle_vram_mib before launch). The 3354 MiB of BPTS_NATIVE (ctypes, max_len 2048, old binary) is
  NOT comparable - dropped.
- Process memory = peak - idle is exactly repeatable: LO 240 (8 layers) 3314 MiB in all 84 harness runs (3318 with idle
  4, 3334 with idle 20); 440 (15 layers) 3552; 460 (16) 3586; sweep 350 (12) 3450 assuming the same-day idle 20 (the
  sweep did not record idle - flagged). Slope = 34 MiB per cached layer, NOT the engine's nominal 27.78: each low plane
  is its own cudaMalloc and >= 1 MiB allocations round up to 2 MiB (q 2 + o 2 + gate / up / down 10 each; k, v share a
  small-pool chunk) - so the engine's own budget loop under-counts its real VRAM by 22%. 570 (20 layers) OOM at init:
  3722 + idle > ~3723 usable - consistent as a negative control, by a small margin.
- These points CALIBRATE (slope + one base at 1024 / K 3); they do not validate the base's dependence on max_len,
  slots or K. Frozen criterion for the model built from engine_bpts.cu's allocations + the profile's probed CUDA context
  and allocation granularity (as tools/vram_model.py v3.1 does): predict 3314 MiB at (1024, K 3, 8 layers) within +-20
  and 34 +- 2 MiB per layer; the 20 MiB policy margin is never adjusted; a miss -> the bound is UNKNOWN, 240 stays.
- Generality (next, own prereg after the model is frozen): VRAM-only starts at max_len 512 / 2048 / 4096 (peak - idle,
  no timing). Until both pass, the launcher keeps the certified 240 and nothing reads the bound.
HWT2b-LO rounding rule FIXED before any prediction (21:24): the probe's measured rows (results/serving/cuda_ctx_probe.txt:
16 x 1 MiB = 16 MiB, 16 x 2 MiB = 32, 16 x 3 MiB = 64, 16 x 24 MiB = 384, 16 x <= 64 KiB = 2) are the rule: an
allocation < 1 MiB joins the small pool (pool total rounded up to 2 MiB chunks), exactly 1 MiB costs 1 MiB, > 1 MiB
rounds up to a 2 MiB multiple. tools/vram_model.py v3.1's rounded() sends exactly 1 MiB to 2 MiB - it disagrees with its
own probe on that one row (frozen, not changed; flagged). It matters here: each 7B KV buffer at max_len 1024 / 1 slot is
exactly 1 MiB (56 buffers -> 56 MiB between the two rules), so the rule is fixed now, from the measurement, not from the
outcome. CUDA context = 53.9 MiB (same probe, 73.9 used over a 20 MiB baseline). Portability gap: context and granularity
are vram_model.py constants, not profile records (the profile has no cuda_context entry) -> HWT2b item: the probe's
output becomes a keyed profile record.
HWT2b-LO conclusions kept SEPARATE (user review 2026-10-17 21:38):
- Capacity: 9 layers fit at cap 3400 (BPTSVRAM PASS: 1 slot, max_len 512-4096, this GPU / driver; slots > 1 and other
  GPUs / drivers untested). Advisory; read by nothing.
- Performance: the R7b(3) sweep shows a cache-size-dependent gain (240 -> 350 +1.6%, 350 -> 460 +6.0%; non-linear); the
  gain at 9 layers is UNMEASURED. Prior: R7b(3) priced 1-2 extra layers at <= ~1% (below the bar) - a low-priority
  screen TEST, not an expected win, and only on the relevant workload (W1 end-to-end, paired).
- Correctness: identity with the certified config is impossible by construction (every cache size other than 240
  changes greedy tokens: cached layers round on the GPU); a 9-layer config is a NEW numerical config and needs the
  quality bar (R7b(3) method: test ppl, 460 was +0.025%) as its own decision before any adoption.
- Budget safety fix (separate from all three): the loop must keep its selection semantics (nominal bytes: 240 = 8 layers);
  counting real bytes inside the loop would cache 6 layers at 240 and silently change the certified path. Fix = a
  pre-allocation check of the REAL rounded cost (vram_model_bpts rule) against cudaMemGetInfo free memory -> refuse /
  clamp with a stderr line; at 240 nothing changes (fast check must show byte identity). Engine change: own Codex +
  fast check, never during a certificate.
HWT2b-LO budget safety DONE (21:44): runtime/native_bpts.check_vram (launcher only - the engine binary and its allocation
trace are untouched, so 240 = 8 layers by construction): before cbpts_create, predicted real process VRAM + device memory
in use + profile margin vs the cap (VRAM_KILL_MB, else profile) -> RuntimeError, never a clamp, inside the validated
envelope (1 slot, max_len 512-4096, no streamed layers); outside it / model, profile or nvidia-smi unavailable /
remapped or multi-GPU / non-finite input -> one stderr line, the engine starts. Tests: 240 = 8 layers and fits; 460
refused at 3400; boundary mocked (3377.0 passes, 3377.1 refused at cap 3400, used 3, margin 20); outside envelope warns
only; unavailable never blocks; tests/test_native_bpts.py 9 / 9 on the real engine. Codex r1 3 / 3 applied.
Transient-peak caveat (user review): BPTSVRAM sampled every 0.1 s during one 64-token request after READY, so the draft
graph and the verify graphs that request used were built inside the measurement; NOT covered: graphs for other row
counts (other K, batched drafting), and spikes shorter than 0.1 s. The bound stays unused operationally until those
peaks are measured (no guessed graph constant). The check above uses the prediction as a refusal floor only.

SUPERSEDED 2026-11-02 (X5, research/x5/PLAN.md "Plan-to-launch"): the rounding rule above is replaced in
tools/vram_model_bpts.py v2 by the X5 allocation probe's (< 2 MiB first fit into shared 2 MiB chunks at 512 B, in the
engine's allocation order; >= 2 MiB own 2 MiB multiples) + a measured 14.0 MiB engine-init term. v1 matched its rows by
over-counting chunks about as much as it left out; v2 replays exactly on the GPU and predicts 1 slot / LO 240 2 MiB
higher (the measured 1 x 2048 row: v1 -2.1, v2 -0.1), so runtime/native_bpts.check_vram is 2 MiB stricter.

## HWT2b-SPEC - 7B K / TAU / PIPELINE are coupled CALIBRATION parameters, not hardware formulas (written 21:46)
Key property (unlike LO): all three are output-neutral. Speculation == plain at every K and depth (carthage-bpts test,
BPTS_NATIVE step 11) and tau is exact (TAU30 bar 1: 18 / 18 pairs identical). A wrong value on another machine costs
speed, never correctness, so the safe fallback is simply the current values.
- K = 3. Evidence: R7b(2) K sweep (12 prompts x 128): K1 21.76 / K2 22.99 / **K3 23.51** / K4 22.69 / K5 20.61 tok/s;
  tokens per pass 1.85 / 2.61 / 3.24 / 3.74 / 4.20; ms per pass 85 / 114 / 138 / 165 / 204 (draft ~22 ms per step,
  verify ~79 ms + ~5.5 ms per row). Structure: K* = argmax_K T(K) / C(K). T(K) (tokens per pass) is a property of the
  model + workload (exact verification: hardware-independent up to fp32 rounding) - measured once per model and
  workload. C(K) = verify_fixed + verify_row x (K + 1) + draft_step x (K - overlap) is HARDWARE - per-step costs a
  probe can measure. Honesty: on this machine the structure reproduces K = 3 only because it is built from the same
  sweep (calibration, not validation), and the optimum is flat (K2-K4 within 3.5%), so K is a small lever here; on a
  machine with a different draft / verify cost ratio the structure PREDICTS a shift - a screen TEST there, adopted only
  by measurement.
- TAU = 0.4. Evidence: TAU30 paired x1.048 on the certified stack (exact). It gates the draft length on the draft's
  top-1 probability: same structure, T from the acceptance-vs-p curve (model + workload; R7b(2): p < 0.2 accepted 53%,
  >= 0.6 96-100%, AUC 0.839) and C from the draft-step vs verify-row cost (hardware). The R7b(2) policy model predicted
  +2.4..+5.5% for tau 0.3-0.7 'early' gating; measured +4.8% at 0.4 - inside the model's range, one point, so the model
  is not validated for choosing tau. Stays measured.
- PIPELINE = 2 (historical; **superseded 2026-11-03: the default is 0** since x5, research/x5/results/lps_pipe_ab2.log:
  depth 2 was -1.6% on the current build; N5 G119). Evidence then: BPTS_NATIVE step 11, depth 0 24.44 / 24.58, **2 25.77 / 25.85**, 3 25.57 / 25.66 tok/s. It
  sets how many draft steps overlap the CPU residual; the gain depends on overlap under CPU / GPU contention (shared
  power budget and DRAM - CPU clocks 2.4 vs 3.4 GHz inside the pipeline), which the cost model does not represent ->
  NO formula: measured, re-measured on a new machine (a 3-point sweep, minutes).
- Coupling: K, TAU and PIPELINE interact (drafting overlaps verification; tau changes how many drafted steps run), so
  they are calibrated JOINTLY per machine, never by independent per-knob formulas.
Policy: stored as measured entries keyed like the tuning store (machine key + kernel digest + model); on a machine
without a valid entry the current values run (exact, possibly slower) + one stderr line; the cost-model structure
only proposes which (K, TAU, PIPELINE) cells to test there (screen SKIP / TEST / UNKNOWN). Nothing here changes the
shipped 3 / 0.4 / 2 (as of 2026-11-04 the engine defaults are K 3, TAU 0, PIPELINE 0: tau 0.4 is measured but
the server does not set it yet, N5 G117).

## HWT2b-MOE step 1 - expert budgets: same resource, three accountings (audit 21:51; no value changed)
Boundaries recorded first (user review): outside the BPTS check's validated envelope NOTHING is protected (the stderr
line says "not enforced"; the docs never claim protection for other slots / contexts / graph configs), and the check's
inputs must describe the same quantity (device memory.used, cap applied to device total, margin from the same profile).
Data (harness run.json, process = peak - idle; adapter max_len 1024, 1 slot):
| model | record | engine meaning | process MiB (runs) | device total vs cap 3400 |
|---|---|---|---|---|
| qwen1.5-moe | EXPERT_GPU_MB 1500 | floor(1500 / 278.4) = 5 whole GPU expert layers; 107 MiB of the budget unused (1392.7 MB gives the same 3394-3396) | 3396 (38) | 3400 = the cap exactly: the 20 MiB policy margin is NOT kept |
| dsv2-lite | 2250 + NE1 | NE1 expert CACHE size (no whole layers) - a different resource model | 3360 (33) | 3364 |
Three accountings of the same device-memory constraint: (a) config_of_record = a measured peak <= the run's cap, no
margin; (b) planner_s1 = tools/vram_model.py v3.1 at max_len L + 64 + the 20 MiB margin <= the profile cap (3600 now) -
whole expert layers only, no NE1 term; (c) gate / fast check = fixed GPU_LAYERS (qwen 2, dsv2 5), a certification
config, deliberately small. v3.1 at the harness's real max_len 1024: qwen-moe 5 layers 3398.9 vs 3396 (+2.9); dsv2 8
layers 3348.9 vs 3322 (+26.9) and 0 layers 1104.9 vs 1082 (+22.9) - over-predicts the MLA model by 23-27 MiB, outside a
+-20 band (v3.1's docstring scopes it to non-MLA); [CORRECTED 2026-10-18, FOUND_ISSUES #8: the dsv2 points were step-3 runs at max_len 640, not 1024 - at 640 the model under-predicts by 8-12 MiB, inside the band; the NE1 cache term now exists, -6 MiB on 2250 / 2400] planner input L + 64 = 1088 adds 96 MiB on qwen-moe (KV crosses 2 MiB
rounding), so at cap 3400 the planner would pick 4 layers where the record runs 5.
Conclusion: no default is derived (the budgets do not yet share one definition). Reconciliation items: (1) one context
convention (planner L + 64 vs engine max_len); (2) the margin: the qwen-moe record sits at 0 MiB margin - legal under the
run cap, below the policy margin; (3) v3.1 has no MLA-correct and no NE1 component - an MLA / NE1 term is a model
extension with its own blind check (as BPTSVRAM), not a fitted constant; (4) qwen-moe's unused 107 MiB = the filed
"sub-layer expert budget" item. Nothing changes the record or the certified configs.
HWT2b-MOE steps 2-3 (21:53; audit only, nothing changed):
- dsv2 NE1 placement file (results/step5/scp/dsv2_scp2c/placement_scp.txt, 547 lines): a MEASURED performance decision
  (SCP2C KEEP: W1 x1.230, paired session x1.33, tokens SCP == WL 12 / 12). Its content - (layer, expert) pairs ranked
  by DECODE routing counts on a disjoint same-domain calibration corpus (set B), ties by lower layer / expert - is a
  MODEL + WORKLOAD property (hardware-independent); the hardware enters only as the prefix length: the engine keeps
  the first nblk = budget / expert_raw_bytes lines (2250 MB = 513 blocks). Output-neutral under NE1 (placement
  invariance, tests/test_ne1_engine.py); NE1 itself is a numerics choice with its quality PASS (MOE6R). Not stale per
  machine; stale per model file (indices) or domain (cross-domain gain small, PREREG_SCP). PORTABILITY GAP: when the
  file has fewer lines than nblk, the engine (engine_moe.cu ne1_setup) caches only the listed pairs and leaves the rest of
  the budget unused, silently - on a GPU whose budget exceeds 547 blocks (~2400 MB) the cache stops at 547. Fix (data, no
  engine change, later): regenerate the FULL ranking (all 26 x 64 pairs, same algorithm and tie rule) from the kept
  calibration dumps; its first 547 lines must equal today's file (checked), so the certified placement is unchanged.
- CARTHAGE_MOE_BATCH_MIN 48 (rows from which a prompt takes the batched GPU path): introduced in 5baf7e21 (2026-09-29
  prompt-path commit) with NO recorded crossover measurement; the crossover (CPU experts vs PCIe streaming + GPU GEMM)
  is hardware-dependent AND numerics-defining (the batched path is close, not bit-exact, results/qwen15moe.txt), so a
  different threshold changes prompt numerics for M near it. Class: unmeasured code default. No formula; a crossover
  sweep is a screen TEST that needs the quality bar, not an identity check.
- CARTHAGE_MOE_RING 32 (prompt-path staging slots, allocated whenever any MoE layer is on the CPU): B3 measured the
  cross-layer ring as NO gain (stream-span probe: compute-bound consumption), yet it costs 32 x expert_raw_bytes of VRAM
  = ~148 MiB on qwen-moe, ~140 MiB on dsv2 (~4% of this GPU) - with no measured benefit for its size. Output-neutral
  (staging only). Hypothesis filed (screen TEST, own prereg): a smaller ring frees VRAM (e.g. more expert blocks) with
  no prompt-speed loss; until measured, 32 stays.
HWT2b-MOE placement gap FIXED (22:03; data + harness check, no engine change, record unchanged): all 1664 (layer, expert)
pairs were observed in the C2 calibration dumps, and the shipped 547-line file is exactly the first 547 entries of the
full observed ranking - so the full ranking (results/step5/scp/dsv2_scp2c/placement_scp_full.txt, tools/ne1_placement.py
full) needs no rule for unobserved pairs and its first 547 lines are byte-identical to the shipped file (refused
otherwise). tools/ne1_placement.py check refuses a file with fewer distinct valid pairs than the MOST blocks the engine
can take at the budget (smallest raw expert size: symmetric offsets are a data property only the engine scans - may
over-refuse, never accepts a short file); the phase-3 carthage adapter runs it before launch when NE1 = 1 with a file.
config_of_record keeps the 547-line file (same 513 blocks at 2250 MB - tested; repointing would break re-analysis of
OMP2 / CAP36, whose check_cfg compares the run env with the record). Engine note filed (stderr only, own fast check,
batched with other engine changes): ne1_setup prints the real block count but does not flag n < nblk [FIXED 5de0db48 warning + 179e0f9e refusal, FI #4]. 11 tests; Codex
r1 5 of 7 applied (rejected: NE1 without a file is the legitimate WL default and never short; the engine itself parses
the whole file and throws on any malformed line, so a whole-file parse mirrors it).

## HWT2c questions 1-2 - serving coverage and OpenMP initialisation (findings 22:05; nothing about serving changed yet)
1. Serving coverage: the two MoE models are not in serve/generation.py DEFAULT_MODELS, AND the serving library cannot
   carry their measured config - native/capi_dense.cpp constructs Dense with eng(path, 1, max_len, FRESH_CHUNK, 0, 0.0):
   the expert GPU budget is hard-coded 0 and the C API has no budget / NE1 placement parameter. Adding the models to the
   list alone would serve them with ZERO GPU experts (far from the measured 1500 / 2250 configs). Serving them needs a C
   API change (budget + placement through cdense_create, ABI_VERSION bump, rebuild, fast check).
2. OpenMP initialisation in serving: the server imports torch at module load (serve/generation.py:15, scheduler.py,
   api.py); torch maps ITS OWN libgomp (site-packages/torch/lib/libgomp.so.1). The native libraries need "libgomp.so.1"
   and the loader binds them to torch's already-loaded copy (verified, CPU-only: with torch imported first only torch's
   libgomp is mapped and omp_get_max_threads() = 6 = torch's default while OMP_NUM_THREADS says 10; without torch, the
   system libgomp and 10). So in production serving the 7B's CPU residual has always run with 6 threads + torch's wait
   policy - OMP1 / OMP1R / OMP2 settings are harness-only for serving too, and the tuning entries' omp_runtime key names
   a runtime serving does not load. hw.apply_omp's warning fires here (as designed). Also fixed: a hardware-detection
   failure (cudaprops RuntimeError) crashed apply_omp instead of giving L0 (invariant ii) - now L0 with the reason.
   Why "just set the env before torch" is not obviously right: torch's own intra-op parallelism would share the same
   runtime and settings; OMP_WAIT_POLICY=ACTIVE in a mostly idle server keeps workers spinning between requests (OMP1
   measured ACTIVE under continuous decode, not idle serving) - on this laptop that heat / power competes with the GPU.
   Decision for the user (architecture): (a) native engines in their own worker process without torch (clean runtime,
   per-model settings, and the natural shape for AG2 multi-model); (b) set OMP env at server start before torch (one
   process-wide setting for torch + all engines; idle spinning risk); (c) leave as is and document serving = torch's
   runtime. Question 3 (contention between co-resident engines) waits for this decision.
HWT2c step A DONE (22:19, user decision "fix the engine, the certificate never blocks a fix" -> option (a)): serving runs
every native engine in its own torch-free worker process (runtime/native_worker.py; serve/generation.py constructs
NativeWorker("dense" | "bpts") where it constructed NativeDense / NativeBpts). Verified with torch imported in the parent
(the server's situation): the worker maps the SYSTEM libgomp (/usr/lib64/libgomp.so.1.0.0, not torch's) and applies its
model's entry - the 7B worker printed "tuning {10, ACTIVE} (confirmed-e2e PREREG_OMP1R)" while the parent's torch runs
6 threads. Token identity worker == in-process (0.5B, 24 greedy tokens); callback stop exact (synchronous handshake);
callback exceptions (incl. OSError) re-raised unchanged; built-in exception types preserved; re-entrant / concurrent
calls fail fast; dead worker -> RuntimeError mentioning CUDA (the server drops and reloads). Cost: 72 us / token
round trip (0.5B +2.6%; ~0.8% on the served 1.5B at 8.6 ms / token, < 0.2% on the 7B) - JSON per token was 109 us,
binary frames 72. Extra VRAM: the worker's own CUDA context (~54 MiB, cuda_ctx_probe) on top of torch's, when torch
holds one. 13 worker tests (fake-engine protocol tests run without model files) + tau test updated; Codex r1 4 / 4, r2
5 / 6 (rejected: close() on an already-dead worker stays a quiet cleanup, as in-process close never raises).
[FIXED e2c6b842 - nothing is 'pre-existing, unrelated' (user rule)] tests/test_engine.py fails on the clean tree too (local HF cache lacks the Qwen2.5-1.5B
tokenizer vocab file).
HWT2c step B DONE (22:31): native/capi_dense.cpp takes the expert GPU budget from CARTHAGE_EXPERT_GPU_MB (same variable
and default as the CLI; was a hard-coded 0.0, so a served MoE model kept every expert on the CPU). Library rebuilt
(4a599661d089); dense models unchanged (default 0). Evidence: tests/test_native_dense.py, test_dense_draft.py,
test_ec1v1_reuse.py, test_ec1v1_lock.py, test_native_worker.py 48 / 48; EC1 v1 re-validated for the new library hash
(tools/ec1v1_validate.py, 6 / 6) so 64-row reuse is back. MoE smoke via the worker with torch in the parent: qwen-moe
@1500 MB applies its OMP2 entry (10 / ACTIVE / close / threads), device 3400 MiB (= the harness's), 64 tokens at
34.3 tok/s (one short run, not a measurement). GAP found: tools/fast_check.py / the certificate test only the CLI
binaries (carthage-native, carthage-bpts) - the SERVED libraries (libcarthage_dense.so, libcarthage_bpts.so) are covered
only by their own pytest suites + EC1 validation; [FIXED 4e9365c5 / 10f0c6b7, FI #3 / H8] filed: add the served libraries to the gate (a served-path identity
check vs the CLI on the gate items).
HWT2c step C (22:34): qwen1.5-moe is SERVABLE natively with its measured config - opt-in model id "qwen1.5-moe-native"
(serve/generation.py): native backend, max_len 1024 as measured (2048's KV would not fit beside the experts under the
cap), ModelSpec.native_env {"CARTHAGE_EXPERT_GPU_MB": "1500"} set in ITS worker only (NativeWorker env=, the server's
environment untouched - tested), OpenMP bound t10 from the machine's tuning entry (OMP2). Preflight oracle
results/hwt2c/qwen15moe_oracle.json = the harness's certification tokenizer's ChatML prompt; the serving tokenizer
reproduces it (tested), and a real stream through the spec decodes. dsv2-lite NOT served [UPDATED 2026-10-18: served as dsv2-lite-native (FI #2, e2c6b842); serving A/B = SRV1, not run]: it is the BASE model and its
template is not ChatML, so native_preflight refuses it by design - serving it needs a template-agnostic preflight
(filed). Not done yet: an end-to-end API / serving-throughput A/B of the new path (the worker's 72 us / token and the
budget are verified separately).
