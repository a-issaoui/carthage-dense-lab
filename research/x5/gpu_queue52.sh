#!/bin/bash
# X5 serialized queue 52 (2026-11-03): after the RoPE-sidecar fix (the engine uploads max_len rows; the VRAM model counts
# them): after-load memory per (max_len, sidecar file); the 3,600-cap pressure test again (its log slicing fixed: byte
# offsets); the gates the change touches (long context, VRAM model, planner, server plan checks, draft-graph exactness).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
lock() { python3 tools/measuring_lock.py run -- "$@"; }
export CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
C=$PWD/models/cbin/qwen2.5-7b-bpts-gptq-had; R8=$C.rope8192.bin; R10=$C.rope10240.bin
echo "q52 rope rows" > $MARK
stamp "after-load per max_len and sidecar"; lock python3 research/x5/rope_rows_mem.py $R/rope_rows_mem.jsonl 6144:$R8 6144:$R10 8192:$R8 8192:$R10 10240:$R10 > $R/rope_rows_mem.log 2>&1; echo "   rc=$?" >> $LOG
stamp "pressure at the 3600 cap (rerun)"; CARTHAGE_ROPE_TABLE=$R10 lock python3 research/x5/near_cap_pressure.py $R/cap_pressure.jsonl 3600 10240 > $R/cap_pressure_r2.log 2>&1; echo "   rc=$?" >> $LOG
stamp "gates"; lock python3 -m pytest -q -p no:cacheprovider tests/test_bpts_long.py tests/test_vram_plan.py tests/test_serve_plan.py tests/test_bpts_draft_graph.py "tests/test_serve_gpu.py::test_native_server_refuses_stale_or_mismatched_plans_before_load" "tests/test_serve_gpu.py::test_native_server_serves_a_plan_and_refuses_a_stale_prediction" > $R/q52_tests.log 2>&1; echo "   rc=$? $(tail -1 $R/q52_tests.log)" >> $LOG
rm -f $MARK; stamp "queue 52 done"
