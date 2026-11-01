#!/bin/bash
# X5 serialized queue 16 (2026-11-01): the served-7B OpenMP fix (the backend loads on a short-lived thread, so the
# load's spinning team is released): server probe copy on / off x2, the server regression tests, the 7B agent benchmark.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + server OMP fix | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
mkdir -p $R/agent7b_fix
echo "server probe" > $MARK
for cfg in "3 1" "0 1" "3 1" "0 1"; do set -- $cfg
  stamp "server probe copy=$1 warm=$2"; lock python3 research/x5/agent7b_server_probe.py $R/agent7b/carthage_live_r0.jsonl $R/agent7b_fix/sprobe_c$1_w$2_$(date +%s).json $1 $2 | grep TOTAL | sed 's/^/   /' >> $LOG
done
rm -f $MARK
stamp "server tests"; lock python3 -m pytest -q -p no:cacheprovider tests/test_serve.py tests/test_server_native.py tests/test_serve_gpu.py > $R/q16_server_tests.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q16_server_tests.log | tail -1)" >> $LOG
echo "agent 7B" > $MARK
stamp "agent benchmark 7B (fixed server)"; python3 tools/measuring_lock.py run -- python3 research/x5/agent_run.py 7b $R/agent7b_fix > $R/agent_7b_fix.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "import json; [print('   ', k, v) for k, v in json.load(open('$R/agent7b_fix/summary.json')).items()]" >> $LOG 2>&1
rm -f $MARK; stamp "queue 16 done"
