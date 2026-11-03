#!/bin/bash
# X5 serialized queue 51 (2026-11-03): the cap policy (research/x5/PLAN.md "Cap policy"): the environment record; the
# prebuild-plan fix's GPU tests; a 10,240-row RoPE sidecar; variability of after-load / peak (5 lazy runs each of
# 4 x 1024, 1 x 2048, 5 x 512 at LO 120); the LO 0 context each cap admits (6,144 / 8,192 / 10,240, exact K3 == K0 and
# across max_len); ONE pressure test at the 3,600 cap. Nothing else on the GPU; nothing edited while it runs.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
lock() { python3 tools/measuring_lock.py run -- "$@"; }
export CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
ROPE=$PWD/models/cbin/qwen2.5-7b-bpts-gptq-had.rope10240.bin
echo "q51 cap policy" > $MARK
stamp "environment record"
{ date '+%F %T'; nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.used,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.limit --format=csv
  nvidia-smi | grep -E "CUDA Version|Driver Version"; /usr/local/cuda/bin/nvcc --version | tail -2
  grep -E '^(KILL_MB|INTERVAL)=' ~/.local/bin/vram-watchdog.sh; systemctl --user is-active vram-watchdog
  git rev-parse HEAD; git status --porcelain --untracked-files=no; sha256sum build/carthage-server build/libcarthage_bpts.so build/vram_hog models/cbin/qwen2.5-7b-bpts-gptq-had.cbin; uname -r; } > $R/q51_env.txt 2>&1
stamp "prebuild-plan tests"; lock python3 -m pytest -q -p no:cacheprovider tests/test_serve_plan.py "tests/test_serve_gpu.py::test_native_server_refuses_stale_or_mismatched_plans_before_load" "tests/test_serve_gpu.py::test_native_server_serves_a_plan_and_refuses_a_stale_prediction" > $R/q51_tests.log 2>&1; echo "   rc=$? $(tail -1 $R/q51_tests.log)" >> $LOG
stamp "rope sidecar 10240"; [ -f $ROPE ] || lock python3 tools/rope_extend.py models/cbin/qwen2.5-7b-bpts-gptq-had.cbin 10240 $ROPE > $R/q51_rope.log 2>&1; echo "   rc=$? $(tail -1 $R/q51_rope.log 2>/dev/null)" >> $LOG
for shape in "4 1024" "1 2048" "5 512"; do
  stamp "variability $shape x5"; lock python3 research/x5/post_load_growth.py $R/cap_var.jsonl $shape lazy,lazy,lazy,lazy,lazy > $R/cap_var.${shape// /x}.log 2>&1; echo "   rc=$?" >> $LOG
done
stamp "LO 0 context per cap"; CARTHAGE_ROPE_TABLE=$ROPE lock python3 research/x5/long_ctx_cap.py $R/cap_ctx.jsonl 6144:0:5900 8192:0:5900,7900 10240:0:7900,9900 > $R/cap_ctx.log 2>&1; echo "   rc=$?" >> $LOG
stamp "pressure at the 3600 cap"; CARTHAGE_ROPE_TABLE=$ROPE lock python3 research/x5/near_cap_pressure.py $R/cap_pressure.jsonl 3600 10240 > $R/cap_pressure.log 2>&1; echo "   rc=$?" >> $LOG
rm -f $MARK; stamp "queue 51 done"
