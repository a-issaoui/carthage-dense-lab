#!/bin/bash
# N5 queue 64 (drafted 2026-11-12, not run): the TTFT plan's step 0 trace (research/n5/plans/2026-11-12_ttft_7b_prefill.md,
# "Step 0: trace first" and "Power and clocks"). A trace, not a gate: the verdicts that fail the queue are every step's
# rc 0, the persistence state restored, identical tokens inside each A/B (both levers are byte_identical), and the
# report (report.json: each plan prediction beside its measurement, % difference; a > 15% miss of a [calc] row is a
# model bug to explain and register). Plan, durations, predictions, dry runs: research/n5/results/ttft/q64/README.md.
# Helpers: research/n5/results/ttft/q64/q64_tools.py (tests/test_q64_tools.py); the 7B driver is queue 63's q63_session.py.
#  0. CPU: the helper unit tests, the token files. STOP on a failure.
#  1. nsys + GPU metrics (GPC / SYS clock at 5 kHz) + an nvidia-smi clock sampler (100 ms) around the run: the 7B, one
#     4,096-token request, LO 0, KV8V then fp16 KV. Per kernel class: launches, GPU s, SM / memory clock, power, reasons.
#  2. the dense row: qwen2.5-1.5b-m0 `prefillprof` at 4,096 and 13,500 (chunk 512) under the same trace and sampler.
#  3. ncu, KV8V, the same request: qgemm2 (gate, up, down), prefill_flash (PA2) and rebuild_w4 (gate, up, down), the
#     last 3 launches of each in the last chunk (skips derived from step 1's trace); twice: --clock-control none, then
#     ncu's default lock. Profiled grids must equal the trace's (else the step fails: other launches were profiled).
#  4. timed, host quiet: OMP_WAIT_POLICY ACTIVE vs PASSIVE, A B B A, 3 x 4,096-token requests per process (F5).
#  5. timed: persistence off vs on, A B B A, cold start to READY + TTFT with no nvidia-smi in the run (F8); the start
#     state is restored by the helper's finally and by this script's EXIT trap. Never a clock or power-limit change.
#  6. CPU: report.json.
# A stored result is reused while its fingerprint (q63_session.fingerprint: binary, model, arguments, CARTHAGE_* /
# OMP_* / CUDA_* environment, input files) holds; anything else is re-measured. The exit status is the sticky rc.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q64; mkdir -p "$R"/s1 "$R"/s2 "$R"/s3 "$R"/s4 "$R"/s5
LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3600  # E20: run.py's declared cap; the CLI modes here read no cap
export Q63_SHA_CACHE=$R/sha_cache.json  # the fingerprints' whole-file hashes (the 5 GB .cbin)
. research/n5/queue_lib.sh
. research/n5/results/ttft/q64/q64_lib.sh  # knobs_off fresh seal pm_check pm_restore pm_guard abba_fresh
busy() { st=1; stamp "queue 64 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 64 stopped after a failed step: $1 (rc 1)"; exit 1; }; }
NOTE() { echo "   $*" >> "$LOG"; }
H=research/n5/results/g208/q63; Q=research/n5/results/ttft/q64
V="python3 $H/q63_verdict.py"; S="python3 $H/q63_session.py"; T64="python3 $Q/q64_tools.py"
C1=qwen2.5-7b-bpts-gptq-had-ao-mse-gh; F=$M/$C1.cbin; BIN=build/carthage-bpts; ROPE10=$M/$C1.rope10240.bin
D15=qwen2.5-1.5b-m0; FD=$M/$D15.cbin; ROPE15=$M/$D15.rope32768.bin
BASE="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_NUM_THREADS=10 CARTHAGE_ROPE_TABLE=$ROPE10"  # q63's LO 0 config
B7="$BASE OMP_WAIT_POLICY=ACTIVE"; KV="CARTHAGE_BPTS_KV=kv8v"  # CARTHAGE_BPTS_ATTN unset = auto (family B)
P=4096; N=16; ML=$((P + N + 16))  # one request; the session needs PROMPT + N + 16 <= MAX_LEN
SMI_MS=100; SESS_MS=100  # the clock sampler's and q63_session's memory sampler's intervals (both fingerprinted, r3 #2)
GMF=5000  # GPU-metrics Hz: >= 2.8 samples in a median rebuild_w4 launch (0.56 ms, q63 n_13696) [calc]
NS="nsys profile --trace=cuda --sample=none --cpuctxsw=none --gpu-metrics-devices=0 --gpu-metrics-frequency=$GMF --force-overwrite true"
NCUM="gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__cycles_elapsed.avg.per_second,launch__grid_size"
NCUM="$NCUM,launch__registers_per_thread,sm__inst_executed.sum,sm__inst_executed_pipe_alu.sum,sm__inst_executed_pipe_fma.sum"
NCUM="$NCUM,sm__inst_executed_pipe_fp16.sum,sm__inst_executed_pipe_lsu.sum,smsp__issue_active.avg.pct_of_peak_sustained_active"
NCUM="$NCUM,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed"
NCUM="$NCUM,dram__bytes_read.sum,dram__bytes_write.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
NCUM="$NCUM,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"
NCUS="--section WarpStateStats --section Occupancy --section InstructionStats"  # stall reasons, occupancy, opcodes
kvenv() { [ "$1" = kv8v ] && echo "$KV"; }
quiet() { rm -f "$R/$1.disturbed"; settle || settle || touch "$R/$1.disturbed"; }  # as queue 63

cvd_check || exit 1  # r9 #1: before anything else runs
preflight --models "$C1 $D15"
# the persistence daemon's start state, restored on every exit path (step 5 changes it; nothing else does). Only an
# exact active / inactive is accepted, before anything changes: another state could not be restored (r1 #9)
PM0=$(pm_now)
pm_check "$PM0" || { stamp "queue 64 refused: nvidia-persistenced is '$PM0', not active or inactive (rc 1)"; exit 1; }
pm_guard  # EXIT / TERM / INT: restore $PM0, verify, retry once; else a loud stamp and rc 1 (r2 #1)
stamp "queue 64 start: $BIN=$(sha256sum "$BIN" | cut -c1-12), persistence $PM0"

# 0. CPU, fail fast
step "q64 unit tests" unit.log timeout --kill-after=30s 600 python3 -m pytest -q -p no:cacheprovider tests/test_q64_tools.py
gate "q64 unit tests"
# the deterministic token files, regenerated every run (r1 #10: cheap; a stale or corrupt copy is never reused)
step "dense ids 13,500" ids.log $T64 ids 13500 "$R/ids_13500.txt"; gate "dense ids"
step "ncu request $P:1" req.log python3 $H/q63_items.py req $P 1 "$R/req_${P}_1.txt"; gate "ncu request"

# 1. the 7B under nsys + GPU metrics + the clock sampler (accuracy-free; quiet first: its durations are compared)
for kv in kv8v fp16; do
  knobs_off; t=s1/$kv; E="$B7 $(kvenv $kv)"
  NEED_ATT=prefill_flash; [ $kv = fp16 ] && NEED_ATT=prefill_attention  # PA2 on KV8V, PA1 on fp16 (r2 #5)
  fresh $t "$E" "$t.json $t.smi.csv $t.sqlite ${t}_clocks.json" "$BIN" nsys-gm "$NS" smi_ms=$SMI_MS sess_ms=$SESS_MS \
    3 $ML $P:$N && continue
  quiet $t; r=0
  step "S1 nsys clocks $kv" $t.log $L env $E timeout --kill-after=30s 900 $T64 sample "$R/$t.smi.csv" $SMI_MS -- $NS -o "$R/$t" \
    $S "$BIN" 3 $ML "$R/$t.json" --sample-ms $SESS_MS $P:$N
  [ "$ql_rc" -eq 0 ] || r=1
  idle || busy
  step "S1 export $kv" ${t}_export.log nsys export --type sqlite --force-overwrite true -o "$R/$t.sqlite" "$R/$t.nsys-rep"
  [ "$ql_rc" -eq 0 ] || r=1
  step "S1 clocks $kv" ${t}_clocks.log $T64 clocks "$R/$t.sqlite" "$R/$t.smi.csv" "$R/${t}_clocks.json" --session "$R/$t.json" \
    --require "qgemm2,$NEED_ATT,rebuild_w4"
  [ "$ql_rc" -eq 0 ] || r=1
  [ -e "$R/$t.disturbed" ] && NOTE "S1 $kv: the host was loaded (the trace stands; its durations are marked)"
  seal $t $r
done
ql_rc=$(cat "$R/s1/kv8v.rc" 2> /dev/null || echo 1); gate "S1 KV8V (step 3 derives its ncu skips from its trace)"

# 2. the dense row: prefillprof (1 warm-up + 1 timed per length; the median line is the TTFT)
knobs_off; t=s2/dense; E="CARTHAGE_BATCH_IDS=$R/ids_13500.txt CARTHAGE_ROPE_TABLE=$ROPE15"
if ! fresh $t "$E" "$t.json $t.smi.csv $t.sqlite ${t}_clocks.json" build/carthage-native prefillprof "$FD" 4096,13500 1 512 "$NS" \
  smi_ms=$SMI_MS; then
  quiet $t; r=0
  step "S2 dense 1.5B prefill nsys" $t.log $L env $E timeout --kill-after=30s 900 $T64 sample "$R/$t.smi.csv" $SMI_MS -- $NS -o "$R/$t" \
    build/carthage-native prefillprof "$FD" 4096,13500 1 512
  [ "$ql_rc" -eq 0 ] || r=1
  idle || busy
  step "S2 export" ${t}_export.log nsys export --type sqlite --force-overwrite true -o "$R/$t.sqlite" "$R/$t.nsys-rep"
  [ "$ql_rc" -eq 0 ] || r=1
  step "S2 clocks" ${t}_clocks.log $T64 clocks "$R/$t.sqlite" "$R/$t.smi.csv" "$R/${t}_clocks.json" \
    --require "qgemm2,prefill_flash|prefill_attention"
  [ "$ql_rc" -eq 0 ] || r=1
  step "S2 TTFT lines" ${t}_parse.log $T64 dense "$R/$t.log" "$R/$t.json" 4096,13500
  [ "$ql_rc" -eq 0 ] || r=1
  seal $t $r
fi

# 3. ncu: the binary itself from a request file (python dies under ncu, q63 DR8); none = the capped clocks, locked =
#    ncu's default (boost, else base); the skips come from step 1's KV8V trace (this kernel's launches since start)
knobs_off; E="$B7 $KV"
for kk in qgemm2 flash rebuild; do
  case $kk in qgemm2) kn=qgemm2_kernel; ro=gate,up,down ;; flash) kn=prefill_flash_kernel; ro=L25,L26,L27 ;;
    rebuild) kn=rebuild_w4_kernel; ro=gate,up,down ;; esac
  step "S3 ncu skip $kk" s3/${kk}_skip.log $T64 ncuskip "$R/s1/kv8v.sqlite" $kn "$R/s1/kv8v.json" "$R/s3/${kk}.skip.json"
  gate "S3 skip $kk"
  SK=$(tail -1 "$R/s3/${kk}_skip.log")
  for cc in none locked; do
    t=s3/${kk}_$cc; CCF=""; [ $cc = none ] && CCF="--clock-control none"
    fresh $t "$E" "$t.csv $t.json" "$BIN" ncu $kn "$SK" "$R/s3/${kk}.skip.json" 3 "$CCF" "$NCUM" "$NCUS" $ML "$R/req_${P}_1.txt" && continue
    r=0
    step "S3 ncu $kk $cc" $t.log $L env $E timeout --kill-after=30s 1200 ncu --target-processes all --kernel-name "regex:^$kn" \
      --launch-skip "$SK" --launch-count 3 $CCF --metrics "$NCUM" $NCUS -f -o "$R/$t" \
      "$BIN" session "$F" 3 $ML < "$R/req_${P}_1.txt"
    [ "$ql_rc" -eq 0 ] || r=1
    idle || busy
    [ $cc = locked ] && { clocks_unlocked || { stamp "HOST CLOCKS MAY BE LOCKED after ncu $kk (locked mode): the timed \
rows would be wrong; check nvidia-smi -q -d CLOCK (rc 1)"; exit 1; }; }  # the safety pass: never time on locked clocks
    step "S3 ncu export $kk $cc" ${t}_export.log bash -c 'ncu --import "$1" --csv --page raw > "$2"' _ \
      "$R/$t.ncu-rep" "$R/$t.csv"
    [ "$ql_rc" -eq 0 ] || r=1
    step "S3 ncu summary $kk $cc" ${t}_summary.log $T64 ncu "$R/$t.csv" "$R/$t.json" --expect "$R/s3/${kk}.skip.json" \
      --roles $ro --metrics "$NCUM" --sections WarpStateStats,Occupancy,InstructionStats  # = NCUS (r4 #2)
    [ "$ql_rc" -eq 0 ] || r=1
    seal $t $r
  done
done

# 4. timed from here, host quiet: OMP wait policy, A B B A (A = ACTIVE, the served config). The block is reused only
#    whole: one stale, missing or disturbed member reruns all four (r2 #3: a mixed-age block is not an A B B A).
#    Timed rows settle INSIDE the lock (`settled`, r7 #1): no job can take the GPU between the quiet check and the run;
#    their timeout covers settle (<= 1,200 s) + the run (<= 900 s)
omp_arm() { case $1 in 1|4) echo ACTIVE ;; *) echo PASSIVE ;; esac; }
omp_env() { echo "$BASE OMP_WAIT_POLICY=$(omp_arm "$1") $KV"; }
member_fresh() { local f=s4/omp_${1}_$(omp_arm "$1").json
  env $(omp_env "$1") $V have "$R/$f" "$BIN" 3 $ML --sample-ms 100 $P:8 $P:8 $P:8 > /dev/null 2>&1 &&
    [ ! -e "$R/$f.disturbed" ]; }
knobs_off; AB=()
for i in 1 2 3 4; do AB+=("$(omp_arm $i)=$R/s4/omp_${i}_$(omp_arm $i).json"); done
if ! abba_fresh; then
  rm -f "$R"/s4/omp_*
  for i in 1 2 3 4; do
    knobs_off; f=s4/omp_${i}_$(omp_arm $i).json; E="$(omp_env $i)"
    step "S4 OMP $(omp_arm $i) run $i" ${f%.json}.log $L env $E timeout --kill-after=30s 2100 $T64 settled "$R/$f.disturbed" \
      "$QL_IDLE_LOAD" -- $S "$BIN" 3 $ML "$R/$f" --sample-ms 100 $P:8 $P:8 $P:8
    idle || busy
  done
fi
step "S4 OMP A/B verdict (tokens identical, no disturbed row)" s4/ab.log $T64 ab "$R/s4/ab.json" --expect $P:8,$P:8,$P:8 \
  "${AB[@]}"

# 5. persistence, A B B A (A = off, the installed state per the plan); one lock and one cache unit for the whole A/B:
#    pm-ab always runs all four, and its pm.json is the only record reused (r2 #3)
knobs_off; t=s5/pm; E="$B7 $KV"
if ! fresh $t "$E" "s5/pm.json" "$BIN" pm-ab 3 $ML $P:8 20; then
  step "S5 persistence A/B" s5/pm.log $L env $E timeout --kill-after=30s 2100 $T64 settled "$R/$t.disturbed" "$QL_IDLE_LOAD" -- \
    $T64 pm-ab "$R/s5" "$BIN" 3 $ML $P:8 --settle-s 20
  seal_timed $t "$ql_rc" || NOTE "S5: the host never settled (s5/pm.disturbed): the A/B fails and is not sealed"
  idle || busy
fi
pm_restore "$PM0" || { st=1; pm_loud; }
PMN=$(pm_now)  # compared raw: any other state is a failure
[ "$PMN" = "$PM0" ] || { st=1; NOTE "S5: persistence is $PMN, not the start state $PM0"; }

# 6. CPU: every prediction beside its measurement
step "S6 report (predicted vs measured, 15% rule)" report.log $T64 report "$R" "$R/report.json"
NOTE "report: $(python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print(len(r['calc_misses']), 'calc misses,', \
len(r['unmeasured']), 'unmeasured')" "$R/report.json" 2> /dev/null)"
stamp "queue 64 done (rc $st): persistence $PMN (start $PM0)"
exit "$st"
