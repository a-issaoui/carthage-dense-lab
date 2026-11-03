#!/bin/bash
# X5 serialized GPU queue 4 (2026-11-01 night): after queue 3. Build; correctness gates (7B reuse / warm C API and
# server backend, tracer, depth-0 default, regressions, validator); then the quiet L-SMP screen (depth 0 vs depth 2 with
# a capped draft grid), and a confirmation A/B only for a config that screens in. No source edits while it runs.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() {
  echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/carthage-server build/libcarthage_dense.so build/carthage-bpts build/libcarthage_bpts.so 2>/dev/null | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | cuda $(nvcc --version | grep -o 'release [0-9.]*') | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG
}
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
t() { local f="$R/q4_$(echo "$1" | tr ' /' '__').log"; stamp "$1"; lock python3 -m pytest -q -p no:cacheprovider "${@:2}" > "$f" 2>&1; echo "   rc=$? $(grep -E 'passed|failed' "$f" | tail -1)" >> $LOG; }
until grep -q "queue 3 done" $LOG; do sleep 30; done
stamp "build"; make build/libcarthage_dense.so build/carthage-server build/carthage-bpts build/libcarthage_bpts.so build/carthage-native > $R/q4_build.log 2>&1; echo "   rc=$? $(grep -ciE 'warning|error' $R/q4_build.log) warning/error lines" >> $LOG
t "7B binding" tests/test_bpts_native.py
t "7B reuse warm" tests/test_bpts_reuse.py
t "tracer on-off" tests/test_trace.py
t "regressions" tests/test_dense_lookup.py tests/test_serve.py tests/test_server_native.py tests/test_native_dense_wrapper.py tests/test_serve_gpu.py
stamp "7B specplain depth 0"; CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/l1_specplain_prompts.json 128 3 > $R/q4_specplain.log 2>&1; echo "   $(tail -1 $R/q4_specplain.log)" >> $LOG
stamp "7B specplain depth 2 + draft grid 28"; CARTHAGE_PIPELINE=2 CARTHAGE_DRAFT_GRID=28 CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/l1_specplain_prompts.json 128 3 > $R/q4_specplain_c28.log 2>&1; echo "   $(tail -1 $R/q4_specplain_c28.log)" >> $LOG
stamp "EC1 validator"; python3 tools/ec1v1_validate.py > $R/q4_validate.log 2>&1; echo "   rc=$? $(grep -E 'VALIDATED|VALIDATION' $R/q4_validate.log | tail -1)" >> $LOG
echo "L-SMP screen" > $MARK; stamp "L-SMP screen (quiet): d0a, c14, c28, c56, d0b"
cfg() { echo "{\"K\": 3, \"env\": {\"CARTHAGE_PIPELINE\": $1, \"CARTHAGE_DRAFT_GRID\": $2, \"CARTHAGE_LO_CACHE_MB\": 240, \"CARTHAGE_DRAFT_TAU\": 0.4, \"OMP_WAIT_POLICY\": \"ACTIVE\", \"OMP_NUM_THREADS\": \"10\"}}"; }
run() { for i in $(seq 240); do o=$(cd bench/baselines && VRAM_KILL_MB=3400 python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "   $o" >> $LOG; return;; esac; done; }
run carthage-bpts-q25-7b qwen2.5-7b w1 smp_d0a "$(cfg 0 0)" 3
run carthage-bpts-q25-7b qwen2.5-7b w1 smp_c14 "$(cfg 2 14)" 3
run carthage-bpts-q25-7b qwen2.5-7b w1 smp_c28 "$(cfg 2 28)" 3
run carthage-bpts-q25-7b qwen2.5-7b w1 smp_c56 "$(cfg 2 56)" 3
run carthage-bpts-q25-7b qwen2.5-7b w1 smp_d0b "$(cfg 0 0)" 3
python3 research/x5/lps_smp_screen.py > $R/lps_smp_screen.log 2>&1; cat $R/lps_smp_screen.log >> $LOG
best=$(tail -1 $R/lps_smp_screen.log)
if [ "$best" != "none" ] && [ -n "$best" ]; then
  cap=${best#smp_c}; stamp "L-SMP confirmation A/B: depth 2 + grid $cap vs depth 0 (orders c 0 0 c / 0 c c 0)"
  n=0; for order in "c 0 0 c" "0 c c 0"; do for x in $order; do n=$((n + 1))
    if [ "$x" = c ]; then run carthage-bpts-q25-7b qwen2.5-7b w1 "smpab_d2_b${n}" "$(cfg 2 "$cap")" 3; else run carthage-bpts-q25-7b qwen2.5-7b w1 "smpab_d0_b${n}" "$(cfg 0 0)" 3; fi
  done; done
  python3 research/x5/lps_pipe_ab.py smpab > $R/lps_smp_ab.log 2>&1; grep -v "raw" $R/lps_smp_ab.log >> $LOG
fi
rm -f $MARK
stamp "queue 4 done"
