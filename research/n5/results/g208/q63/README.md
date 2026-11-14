# N5 G208 stage 1: queue 63, the measurement queue (drafted 2026-11-12, not run)

`research/n5/gpu_queue63.sh` covers what is left of the design: research/n5/plans/2026-11-11_g208_stage1_design.md
H.2 Q3 / Q5 / Q6 / Q7 (Q8 opt-in), I.6, Codex rounds 3-6 and the amendments. It also runs the fp16 LO 0 baselines that Q0a
left open (q0a/README.md "not done").

Q1, Q2 and Q4 are not repeated. The stage-1 tests already ran them (engine_predictions.md section 6, [measured]).

Results go to `research/n5/results/q63/`, which the queue creates. The helpers live here:

| file | what |
|---|---|
| `q63_session.py` | one `carthage-bpts session` process: requests, TTFT / decode / prefill tok/s, tokens sha256, nvidia-smi `-lms` peaks, startup family / knobs, READY wall-clock ns |
| `q63_verdict.py` | every pass / fail (exit 1 = fail); unit tests in `tests/test_q63_verdict.py` (64 tests, CPU) |
| `q63_items.py` | the 583 ppl chunks as ppllong windows; the cap windows and their 12,288 left-truncations (Q0a's `make_items.py`, pointed elsewhere) |

Labels: [measured] comes from a file named here, [calc] is arithmetic from the code or the model, [estimate] is a judgement.

## Rules the queue follows

- **queue_lib conventions.** It uses queue_lib's preflight, step, stamp (load average in every stamp), idle, `$L` and settle.
- **Stops.** gate() stops the queue after a failed correctness step. A failed quality or speed verdict sets the sticky rc and the queue goes on.
- **VRAM.** `VRAM_KILL_MB=3600` is exported (run.py requires a declared cap). No CARTHAGE_* / OMP_* variable is exported, because run.py's env_guard refuses ambient switches. Each step passes its own environment.
- **Fingerprints (Codex r1 #7).** A stored result is reused only while its fingerprint matches; otherwise it is re-measured. The fingerprint covers:
  - the binary's sha256;
  - the .cbin's header sha256 and size;
  - the canonical arguments;
  - the CARTHAGE_* / OMP_* / CUDA_* environment, without the lock's flag or nsys / ncu's CUDA_INJECTION*;
  - the sha256 of every argument or environment value that names a file (token file, windows, RoPE sidecar).

  It lives in sessions (`have`), in ppllong runs (`q7/TAG.fp` + `TAG.rc`) and in the GSM8K run tags. `q63/bin.sha256` only records the build. Q0a's results are reused, never re-measured: the 10,240 fp16 windows (fallback reference), expected.json (fp16 tokens at 9,900) and its items.
- **The exit status** is the sticky rc (r1 #2).
- **Config.** LO 0, 1 slot, DRAFT_TAU 0.4, OMP ACTIVE / 10 (Q0a's long-context config). The served LO 240 is used only for specplain and Q8.
- **RoPE sidecar.** `CARTHAGE_ROPE_TABLE` is the frozen rope10240 sidecar up to 10,240 positions. Above that it is a 13,696-row sidecar made in step 1. The engine copies only max_len rows, and step 1 checks that its first 10,240 rows equal the frozen ones (G239).

## Steps, durations, and the questions each answers

Every duration is an [estimate] scaled from Q0a [measured]: prefill ~150 tok/s at 9,728 (64 s), a 10,240 window ~81 s,
a 3-request session ~111-122 s, ppl ~10.5 s per chunk.

| # | step | GPU | duration | answers |
|---|---|---|---:|---|
| 0 | verdict unit tests, alloc_probe build, the 583 ppl windows | no | 2 min | tool preflight (no long run before its tool's tests) |
| 1a | RoPE sidecar to 13,696 rows (tools/rope_extend.py) + the G239 byte check | yes | 1 min | the sidecar the >10,240 rows need |
| 1b | **Q3** alloc_probe replay of the G.1 sequence at 13,696, pg 0 (B) and pg 3 (A) | yes | 2 min | does the allocation rule hold to the MiB for the 3 slabs + DT1 group? (> 2 MiB: model bug, STOP) |
| 1c | specplain KV8V auto, served LO 240, 11 x 128, K3 + the family line | yes | 3 min | exactness + NaN at the served config; does auto resolve to B? |
| 1d | G233: fp16 load at 10,240 with PF-OV on / off | yes | 1 min | ENGINE_INIT 4.0 re-measure: -10.0 MiB with PF-OV off [calc]; offset 3.9 [calc] |
| 2 | **Q5** per candidate (13,696, then 13,632 / 13,568 / 13,504 only on a miss): 3 cold starts x 3 full requests (prompt N - 200, 184 tokens, K3) + 1 cold start under `nsys --cuda-memory-usage`; verdict; cert file | yes | 21 min per candidate (1 expected) | the cap; after-load vs model +-2 MiB (pred 3,583.8 at 13,696 [calc]); spread 0.0; runtime growth / reserve (round 3 #3); driver-level growth (round 5 #1); the knob vector (G244) |
| 2b | one family-A cold start at the cap (information) | yes | 2 min | does A fit the same cap? (DT1 group 0.0 MiB from 10,240 [calc]) |
| 2c | post-Q5 cap suite (tests/test_bpts_kv8v_engine.py with G208_CAP) **only if the cap is not 13,696** | yes | 60-90 min | round 3 #2 at the selected N |
| 3a | fp16 oracle W 12,288, 2 x 16 windows | yes | 55 min | the memory-rich reference (G.2: 3,679.8 after load [calc]); does it fit 4 GiB? |
| 3b | KV8V W 12,288 (or 10,240 if 3a cannot fit), 2 x 16 windows; long-NLL gate | yes | 55 min | I.6 long NLL: upper 95% bound <= +0.05 nats per corpus (see the note below the table); NaN |
| 3c | ppl, 583 chunks, fp16 then KV8V (ppllong W 512 / 256 scored); gate | yes | 2 x 68 min | I.6 ppl: upper bound of the ratio <= 1.002; the owed LO 0 fp16 ppl |
| 3d | GSM8K D (619) at LO 0, fp16 then KV8V (bench/baselines/run.py); score; gate | yes | 2 x 105 min | I.6: paired lower bound >= -2 points; the owed LO 0 fp16 D |
| 3e | diagnostic beyond 12,288: KV8V W = cap vs fp16 on the same windows left-truncated to 12,288 (non-blocking; `Q63_SKIP_DIAG=1` skips it) | yes | 117 min | M.3: quality from 12,288 to the cap |
| 4 | nsys verify attention A / B / fp16 at 9,900 (+ stats, verdict); ncu DT1R and kv8-rows, 56 launches each | yes | 18 min | B.2 bytes per pass (15% rule); DT1R's L2 hit rate ("no cross-row reuse"); no fp16 reader in KV8V |
| 5 | **Q6 timed, host quiet.** 5 interleaved rounds x {fp16, A, B} x {K3, K0}, each one process at max_len 10,240 serving 3,952 / 8,048 / 9,900 + 128 tokens; verdict; then the selected family at the cap, K3 / K0 x 3, and its nsys row | yes | 105 min | the family (round 5 #3); I.6 speed gates (K3 >= 0.98x at 4,096, >= 1.00x at 8,192 / 10,240; K0 >= 0.98x at 4,096; prefill at 9,900 >= 0.97x); K3 == K0 in every row; fp16 tokens at 9,900 == Q0a; D12 floor at the cap |
| 6 | Q8 (`Q63_Q8=1`): LO 240 x 7,360, 1 slot, by Q5's protocol | yes | 15 min | G.4's LO 240 claim |

**Note on step 3b's threshold (Codex q63 r1 #4 and r2 #1 proposed the ppl ratio 1.002; declined both times).** The
design sets the long-NLL gate in nats. Design I.6, line 600 of research/n5/plans/2026-11-11_g208_stage1_design.md:
"Threshold: per-window mean-NLL delta, 95% bootstrap upper bound <= +0.05 nats per corpus (tools/longctx_gate.py
D_NLL_MAX)". The 1.002 ratio (line 594) is the 583-chunk ppl gate, step 3c, which the queue applies there.

**Total [estimate].** About 12 h by default: 2 + 7 + 23 + 573 + 18 + 105 min.
- The 2c cap suite adds 1-1.5 h, and only if the cap is below 13,696.
- Q8 adds 15 min.
- Q7's fp16 baselines are about 3.9 h of that total: the oracle, the ppl and GSM8K.
- Accuracy-only rows (steps 1-4) take about 10.5 h, and the CPU may run reviews during them. The timed rows (step 5) take about 1.75 h, with no CPU work.

## Verdict rules (q63_verdict.py, as tested)

- **Every input number must be finite (r1 #3).** NaN or missing means FAIL. ppllong / ppl rows need rc 0 and no "non-finite" error in their stderr (r1 #10): every bpts quality mode throws "non-finite logit" on any non-finite value in a scored row (native/bpts_score.h; specplain checks every row), so such a run exits non-zero and never makes a record.
- **Q5.** A candidate N is accepted iff all of these hold:
  - 3 cold starts all exit 0 with one family (B) and one knob vector;
  - each run served exactly 3 full requests: prompt N - 200, 184 tokens (r1 #6);
  - the after-load spread is 0.0 MiB;
  - max(after-load) + reserve <= 3,600 MiB, with reserve = max(16, the largest nvidia-smi peak minus after-load over every run and request, nsys's driver-level growth after READY);
  - every peak is <= 3,600;
  - the model (vram_model_bpts + the 3,567.8 anchor) is within 2 MiB of the measured after-load;
  - an nsys record exists.

  This reads round 3 #3 and round 4 #3 together with G.2's "after-load + 16 <= 3,600": the reserve is the runtime growth beyond load, and its floor is 16 MiB.
- **Long NLL and ppl.** Both go through `tools/longctx_gate.py`'s `delta()` (4,000 resamples, seed 0, the 2.5 / 97.5 percentiles), reused by pointing its OUT at a temporary directory.
  - Long NLL passes iff the upper bound is <= 0.05 nats on each corpus. Codex r1 #4 proposed the ppl ratio of 1.002 here; the design sets the long-NLL gate in nats, at I.6 line 600: "Threshold: per-window mean-NLL delta, 95% bootstrap upper bound <= +0.05 nats per corpus (tools/longctx_gate.py D_NLL_MAX)". Its 1.002 (line 594) is the 583-chunk ppl gate only, so the nats gate is kept.
  - ppl passes iff the upper bound is <= ln(1.002), i.e. the ppl-ratio bound.
- **Q6.** `bench_stats.paired_summary` gives the bootstrap CI of the median per-round ratio.
  - The family rule is round 5 #3: K3 at 10,240, then 8,192, then 4,096; a family wins iff its lower bound over the other is > 1.01; otherwise B.
  - A speed gate passes on the median ratio >= its floor. The CI is recorded; the design does not say which statistic, so this choice is mine.
  - The gates compare against fp16 at the fixed lengths only. At the cap, the selected family's rows are informational speed plus a K3 == K0 gate: H.2 Q6 (line 483) lists fp16 "at 4,096 / 8,192 / 10,240" only, and 13,696 fp16 does not fit under the cap (3,791.8 MiB [calc]). Round 4 #1's "re-run at the Q5 cap" is read the same way (r1 #11).
  - "passes" covers the gates (r1 #1). Exit codes: 0 = pass, 1 = a gate miss or a disturbed row, 2 = inexact (the queue stops). Exactness means K3 == K0 tokens per round and request, and the fp16 tokens at 9,900 equal Q0a's `0167facc...`.
  - **Disturbed rows fail closed (r1 #5).** A timed row runs settle() twice. If the host is still loaded, the row is marked `.disturbed`, which fails the speed verdict and the cap K3 == K0 check; a rerun re-measures marked rows.
- **Q6 row shape (r2 #2, #4).** Every arm must hold exactly rounds 1-5. Every row must serve exactly the requests 3,952 / 8,048 / 9,900 with 128 tokens each, and the cap rows (prompt cap - 144) with 128 tokens.
- **Capacity: one binary (r2 #7).** The 3 cold starts must share exactly one non-null binary sha256.
- **The model's identity (r2 #6)** is the whole .cbin's sha256, cached in `q63/sha_cache.json` by (path, size, mtime_ns). A profiler-wrapped run (nsys / ncu) always reruns (r2 #3).
- **GSM8K (r1 #8, #10).** Both runs must cover every item of reports/baselines/gsm8k_D_ids.json (the count is read from the file), both run.json files must have rc 0, and the lower bound must be finite and >= -2 points. **Finite evidence (r2 #5): there is no real finite check on this path.**
  - GSM8K runs `carthage-bpts session` (bench/baselines/adapter_bpts.py:21). Its engine leaves `check_finite_logits` false (native/engine_bpts.h:153); only specplain sets it (native/bpts_main.cpp:717). Greedy argmax over a NaN row does not throw.
  - The verdict therefore requires each run's driver.log to exist and to name no non-finite logit. That is weak evidence, since the engine prints nothing on a NaN in this mode.
  - Owed: a FIXES row for an engine-side finite check in session mode. The design asserts NaN only in ppl / ppllong / specplain (I.6), and specplain runs in step 1.
- **Profilers.**
  - ncu passes iff the measured DRAM bytes per launch are within 15% of B.2: one read (kv8-rows), or M reads (DT1R without L2 reuse). A miss is reported as a model miss to explain, not a stop.
  - nsys must show no fp16 main-cache reader in a KV8V row, and must show one in the fp16 row (the name patterns check themselves).

## Preflight dry runs (for the orchestrator, under the lock, each <= 2 min, on the committed tree)

Set up first:

```bash
cd /home/anarchy/Dev/nvidia
L="python3 tools/measuring_lock.py run --"; H=research/n5/results/g208/q63; V="python3 $H/q63_verdict.py"
S="python3 $H/q63_session.py"; F=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin; BIN=build/carthage-bpts
B7="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"; KV="CARTHAGE_BPTS_KV=kv8v"
D=/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/q63dry; mkdir -p $D
```

Then run these, in order:

```bash
# DR0 (CPU): tools and syntax
python3 -m pytest -q -p no:cacheprovider tests/test_q63_verdict.py && bash -n research/n5/gpu_queue63.sh && \
  python3 tools/queue_lint.py research/n5/gpu_queue63.sh
# DR1 (~1 min): the sidecar, and its G239 check -> PASS
$L timeout 300 python3 tools/rope_extend.py $F 13696 $D/rope13696.bin && \
  $V rope $D/rope13696.bin models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin 13696
# DR2 (< 1 min): Q3 itself at 13,696, family B -> PASS (model 3,522.0 MiB [calc]); repeat with pg 3
nvcc -O2 -o $D/alloc_probe research/x5/alloc_probe.cu && \
  $L timeout 120 $D/alloc_probe $($V replay-args 13696 0) > $D/q3_0.txt && $V replay 13696 0 $D/q3_0.txt
# DR3 (~2 min): the session driver at 4,096 with Q5's 3 full requests; the capacity verdict on 3 copies -> FAIL whose
#     only why_not is "no driver-level (nsys) record" (any model / spread reason here is a real finding: KV8V B at 4,096
#     predicts 3,169.8 [calc]); then `have` with the same environment and arguments -> exit 0
env $B7 $KV $L timeout 170 $S $BIN 3 4096 $D/s.json 3896:184 3896:184 3896:184 && \
  env $B7 $KV $V have $D/s.json $BIN 3 4096 3896:184 3896:184 3896:184 && echo have-ok && \
  $V capacity $D/v.json 4096 $D/s.json $D/s.json $D/s.json --family B; python3 -m json.tool $D/v.json | grep -A3 why_not
# DR4 (~1 min): nsys driver-level memory: the sqlite tables exist (else nsysmem names what is missing); growth ~4 MiB
env $B7 $KV $L timeout 180 nsys profile --trace=cuda --cuda-memory-usage=true --sample=none --cpuctxsw=none \
  --force-overwrite true -o $D/n $S $BIN 3 4096 $D/n.json 1000:16 && \
  nsys export --type sqlite --force-overwrite true -o $D/n.sqlite $D/n.nsys-rep && $V nsysmem $D/n.sqlite $D/n.json
# DR5 (~40 s): ppllong at W 512 / 256 on 2 chunks, both arms; record + delta parse; the family line
python3 $H/q63_items.py ppl512 $D && head -2 $D/ppl512_wt2.txt > $D/p2.txt && \
  { env $B7 $L timeout 120 $BIN ppllong $F $D/p2.txt 512 256 > $D/f.jsonl 2> $D/f.err; echo $? > $D/f.rc; } && \
  { env $B7 $KV $L timeout 120 $BIN ppllong $F $D/p2.txt 512 256 > $D/k.jsonl 2> $D/k.err; echo $? > $D/k.rc; } && \
  $V family B $D/k.err && $V record $D/f.json f 512 256 "w=$D/p2.txt:$D/f.jsonl" && \
  $V record $D/k.json k 512 256 "w=$D/p2.txt:$D/k.jsonl" && $V delta $D/d.json $D/f.json $D/k.json --max-ppl-ratio 1.002
# DR6 (~110 s): does the fp16 12,288 oracle fit 4 GiB? 1 window; stderr "device used after load" (~3,680 [calc])
head -1 research/n5/results/g208/q0a/items/items_wt2_12288.txt > $D/w1.txt && \
  env $B7 CARTHAGE_ROPE_TABLE=$D/rope13696.bin $L timeout 240 $BIN ppllong $F $D/w1.txt 12288 512 > $D/o.jsonl 2> $D/o.err; \
  tail -2 $D/o.err
# DR4b (CPU): the nsys row's record must be reusable: `have` with the same environment -> exit 0 (if not, nsys
#     injected another variable into the fingerprint: add it to q63_session.fingerprint's exclusions)
env $B7 $KV $V have $D/n.json $BIN 3 4096 1000:16 && echo have-ok
# DR7 (~1 min): nsys kernel names: the fp16 row shows its reader, the B row none -> PASS twice
for v in fp16 B; do e=""; [ $v = B ] && e="$KV CARTHAGE_BPTS_ATTN=kv8"
  env $B7 $e $L timeout 120 nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite true -o $D/k_$v \
    $S $BIN 3 2048 $D/k_$v.json 1000:32 && nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true \
    --output $D/k_$v $D/k_$v.nsys-rep > /dev/null && $V nsyskern $D/k_${v}_cuda_gpu_kern_sum.csv $v 1000; done
# DR8 (~30 s per family): ncu on DT1R (A) and kv8-rows (B) at 1,000, 4 launches each. The binary runs directly under
#     ncu from a request file (python dies under ncu's injection). ncu --import's own python prints a harmless
#     "unknown encoding: utf-8-sig" traceback: the CSV is complete.
python3 $H/q63_items.py req 1000 32 $D/req_1000.txt && for fam in A B; do a=dt1; [ $fam = B ] && a=kv8
  env $B7 $KV CARTHAGE_BPTS_ATTN=$a $L timeout 120 ncu --target-processes all \
    --kernel-name "regex:decode_tiled_quant_kernel|decode_attention_rows_kernel" --launch-skip 28 --launch-count 4 \
    --metrics dram__bytes_read.sum,lts__t_sector_hit_rate.pct,launch__grid_size,gpu__time_duration.sum -f -o $D/ncu_$fam \
    $BIN session $F 3 2048 < $D/req_1000.txt > $D/ncu_$fam.out 2> $D/ncu_$fam.log && \
  ncu --import $D/ncu_$fam.ncu-rep --csv --page raw > $D/ncu_$fam.csv && $V ncu $D/ncu_$fam.csv 1000 $($V pg $D/ncu_$fam.log); done
# DR9 (~1-2 min): GSM8K wiring through run.py (3 items, KV8V LO 0): the family line in driver.log; then delete the run
python3 -c "import json; json.dump(json.load(open('reports/baselines/gsm8k_D_ids.json'))[:3], open('$D/g3.json', 'w'))" && \
  (cd bench/baselines && VRAM_KILL_MB=3600 python3 run.py carthage-bpts-q25-7b qwen2.5-7b gsm8k:$D/g3.json g208q63_dry \
  '{"env": {"CARTHAGE_LO_CACHE_MB": 0, "CARTHAGE_BPTS_KV": "kv8v"}}' 1) && \
  $V family B reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k/g208q63_dry/driver.log; \
  rm -rf reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k/g208q63_dry
```

**If DR6 fails with out of memory**, the 12,288 oracle cannot fit 4 GiB. The queue then gates long NLL at W 10,240 against Q0a's
reference (scored positions 9,728-10,239) and skips 3e. The quality claim above 10,240 is then not certifiable on this GPU.
That would need to go in the report and FIXES.

Why there is no cap knob to raise:
- The carthage-bpts CLI modes enforce no VRAM cap. `VRAM_KILL_MB` is read only by bench/baselines/run.py, tools/serve*.py and runtime/native_bpts.py.
- The draft-graph limit applies only when set_graph_limit is called (the server / capi).
- So the oracle needs only an exclusive GPU, which the lock provides.

## Dry-run results (2026-11-12, git 3b96554, build/carthage-bpts 235501e9...) [measured]

| DR | result | key numbers |
|---|---|---|
| 0 | PASS | unit tests, `bash -n`, queue_lint |
| 1 | PASS (2 s) | sidecar 13,696 rows; the first 10,240 equal rope10240 byte for byte |
| 2 | PASS (2 s) | Q3 at 13,696: measured 3,522.0 = model 3,522.0 MiB, both pg 0 and pg 3 (Q3 itself, answered) |
| 3 | PASS (69 s) | KV8V B at 4,096: after-load 3,170 vs model 3,169.8 MiB (+0.2); growth 4 MiB; only why_not: no nsys; `have` reuses the record |
| 4 / 4b | PASS (15 s) | 274 device-memory events; 3,094.0 MiB live at READY, growth after READY 0.0 (graph memory is not in nsys's events: the 20 ms sampler's 4 MiB sets the reserve); the nsys-wrapped record is reusable |
| 5 | PASS as a tool (30 s) | 5.9 s per ppl chunk (583 chunks ~57 min per arm); 2 chunks: dNLL +0.0015 [+0.0003, +0.0028] nats, above ln(1.002) = 0.0020: an early sign the ppl gate is tight |
| 6 | PASS (105 s) | **the fp16 12,288 oracle fits**: after load 3,679.9 MiB (pred 3,679.8 [calc]); 103 s per window (85.7 prefill + 17.2 scoring): 32 windows ~55 min |
| 7 | PASS (16 / 17 s) | the fp16 row shows decode_attention_rows_kernel<..false..> + prefill_attention_kernel; the B row no fp16 reader. At T 1,000 the per-pass time (2.7 ms vs 0.33 pred) is launch-bound, not a bandwidth row |
| 8 | PASS after a fix (28 / 27 s) | first attempt killed at 120 s (python dies under ncu; ~4 s per replayed launch). At T 1,000: B kv8-rows 1.06x one read (B.2 holds); A DT1R 1.39x one read with a 66.7% L2 hit rate, not the 4x of B.2's 'no reuse' bound (a model miss if 9,900 agrees) |
| 9 | PASS (33 s) | run.py KV8V LO 0, 3 items, rc 0, family B, peak 3,046 MiB; 10.7 s per item (D ~110 min per arm) |

Tool bugs the dry runs exposed, fixed test first:
1. delta's log carried longctx_gate's own "-> PASS" at 0.05 nats above the ppl gate's FAIL; it now goes to stderr.
2. The nsys verdict's verify-pass count was overwritten by the pass / fail flag; it is now `verify_passes`.
3. ncu cannot run python (`q63_session.py`). The ncu rows run `carthage-bpts session` from a request file (`q63_items.py req`), and PG comes from the startup line (`q63_verdict.py pg`).

## Design steps not mapped (or mapped with a deviation) to an existing CLI mode

1. **In-process cudaMemGetInfo stamps** (H.2 Q5: after load, after prefill, first verify, graph built, each request; round 3 #3: per allocation group).
   - No session mode prints them; only ppllong prints its own after-load and per-window figures.
   - Mapped to: nvidia-smi `-lms 20` over the whole run, a synchronous read after READY and after each request, and nsys `--cuda-memory-usage` for every allocation and free.
   - Missing: a per-phase memory stamp in `session` (e.g. under CARTHAGE_SESSION_DEBUG).
2. **`ppl` per chunk** (I.6 pairs the 583 chunks).
   - `carthage-bpts ppl` prints only the running and total ppl to 4 decimals. That is too coarse to recover per-chunk NLL: about 1 nat of error per chunk at chunk 583 [calc].
   - Mapped to: `ppllong` with W 512 and 256 scored on the same 583 chunks, the same in both arms.
   - Deviations: 256 scored tokens per chunk instead of 255, and the first 256 tokens are prefilled instead of run through 16-row verify. So the absolute ppl is not the llama-perplexity number.
   - Missing: a per-chunk NLL line in `ppl`.
3. **Per-layer max V scale x 127 after the long windows** (I.6 NaN / saturation, for information).
   - No CLI. kvtest's `kvdump` could sample it, but it is not folded in.
   - Missing: a `kvstat` op.
4. **Q8, 2 slots x 6,656** (prebuilt graphs, unequal lengths, test_bpts_batch*.py isolation at that size).
   - `multi` hard-codes max_len 256 per user, and no CLI takes slots and max_len.
   - Missing: a multi-slot mode with max_len and per-slot lengths, or a capi driver. Only Q8's LO 240 row is in the queue (opt-in).
5. **The post-Q5 cap suite under the nsys observer** (round 5 #1).
   - Step 2c runs plain pytest, and the stage-1 Q4 run at 13,696 was not under nsys.
   - Gap to register: the cap suite has no driver-level peak.
6. **Order versus rounds 3 #1 and 4 #5** (the design wants Q6 before Q5, then a persisted selection, a rebuild, and Q5 / gates through auto).
   - As asked, the queue runs Q5 and Q7 first, through auto. Auto is hard-coded to family B (engine_bpts.cu:287, decision 2), and each row asserts it.
   - If Q6 selects B, which B.2 predicts (DT1R is up to 4x the K3 attention bytes [calc]), nothing is re-run.
   - If Q6 selects A, see post-queue step 1.
7. **Q6 rounds.** The queue runs 5 interleaved rounds, not ABAB x 3, because round 5 #3 pre-registers 5 pairs.
8. **Q5 candidates.** The queue uses H.2 Q2's list: the G.2 maximum, then 3 steps of 64 below (13,696 / 13,632 / 13,568 / 13,504). The brief's 3 candidates are a subset of this list.
9. **GSM8K.** As Q0a's deviation 1, it goes through bench/baselines/run.py, which runs a `session` at the adapter's max_len of 1,024. At that size KV8V's scale slab is under 2 MiB, which is G.1's no-claim case for VRAM only; numerics are unaffected.

## After the queue (not in the queue: these need tracked-file edits)

1. **Persist the selection** (round 4 #5, `q63/q6/selection.json`).
   - **If B:** auto already resolves to B. Persisting means recording the tuning row: a dispatch.json note or a per-GPU table entry keyed by GPU and shape. No rebuild, and every result here stands.
   - **If A:** make the code change so that auto reads the recorded per-GPU default, and rebuild. The new binary needs a new results directory: rerun the KV8V rows of Q5 (2), Q7 (3b / 3c / 3d / 3e) and the cap rows (5). The fp16 rows' validity rests on the rollback tests, which hold by construction, but the binary rule still applies.
2. **Certification.** Copy `q63/q5/cert.json` (bound to the binary sha256) to a tracked place, and set CARTHAGE_BPTS_CERT in the served 7B configuration only when the I.6 gates pass.
3. **FIXES rows.** Register items 1-5 above, any 15% model miss (ncu / nsys), and any G233 / offset miss.
4. **Predictions.** Fill the predicted-vs-measured table of engine_predictions.md (sections 3 and 5) from q5/v_*.json, prof/*.verdict.json and q6/verdict.json.
5. **Announce** the ~12 h queue to the ~/Dev/gpu session (shared GPU) before starting it.
