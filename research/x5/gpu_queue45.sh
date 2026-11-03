#!/bin/bash
# X5 serialized queue 45 (2026-11-02): plan-to-launch. (1) the chat preset re-sized by VRAM model v2 (5 x 512: 7 x 512
# fits the 3,400 cap only inside the planning margin) against 7 x 512 on the pinned chat trace, order A B B A, LO 120
# fixed (answers must equal each other and queue 42's); (2) the server's plan / cap / admission tests; (3) the full suite.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + plan-to-launch | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export OMP_WAIT_POLICY=ACTIVE VRAM_KILL_MB=3400
OUT=$R/trace_chat_preset.jsonl; rm -f $OUT
echo "q45 chat preset" > $MARK
stamp "trace chat 5x512 / 7x512"; python3 tools/measuring_lock.py run -- python3 research/x5/trace_replay.py run $OUT chat C5=5:512 C7=7:512 C7=7:512 C5=5:512 > $R/trace_chat_preset.log 2>&1; echo "   rc=$?" >> $LOG
echo "q45 plan tests" > $MARK
stamp "plan / cap / admission server tests"; python3 tools/measuring_lock.py run -- python3 -m pytest -q tests/test_serve_gpu.py -k "plan or no_cap or vram_admission" > $R/q45_plan_tests.log 2>&1; echo "   rc=$? $(tail -1 $R/q45_plan_tests.log)" >> $LOG
echo "q45 suite" > $MARK
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q45_suite > $R/q45_suite.log 2>&1; echo "   rc=$? $(tail -1 $R/q45_suite.log)" >> $LOG
rm -f $MARK; stamp "queue 45 done"
