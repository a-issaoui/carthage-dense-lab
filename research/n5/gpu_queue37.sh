#!/bin/bash
# N5 queue 37 (2026-11-06): research/n15-serve-policy, G163: carthage-server --spec-policy (the recorded per-GPU-and-
# model speculation, tools/hardware_profiles/spec_policy.json: the 3B's lookup -7:0 + the 0.5B draft at K 3; the
# 1.5B's lookup alone) and E58 (--bpts --lookup refused). What changed since master: native/server_main.cpp only
# among the native sources (carthage-server rebuilt; the engine, its kernels and libcarthage_dense.so unchanged: no
# sanitizer gate, rule: engine changes only; step 1 checks it), tools/serve_spec_bench.py, the policy table, the
# tests. Fail fast:
#  0. Preflight (queue_lib): the 3B / 0.5B draft pinned, the kernels = r2's.
#  1. Area tests (tools/gate_plan.py's list for these files), one process per file (E54): the server's CLI and
#     differential tests, the policy table, the end-to-end GPU test (chat + completions == plain under the policy).
#  2. tools/serve_spec_bench.py 3B held-out, plain vs --spec-policy, 3 reps, 256 tokens (timed: the host stays quiet).
#     [calc] plain: queue 35b's C ABI 89.2 tok/s minus the server's per-token work (detokenize, one SSE event: tens of
#     us against 11.2 ms, < 0.5%): 88.9; the policy: the C ABI's x1.380 (the same tokens and passes).
#     Then tools/lookup_bench.py on the fresh set (both models; plain, -7:0, -7:0:3): the shipped per-model policy
#     out of sample ([estimate]: the two development sets' range).
#  3. The full suite on the exact tree. 4. tools/pred_check.py on q37.json.
# Invalidated by: any change to the native sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q37; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 37 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 37 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

# 1. correctness first. The release gate's binaries are queue 36d's, which gated them (E59: tools/gate_plan.py asks
# for the gate on any native/ or serving/ file, but carthage-native and libcarthage_dense.so do not link
# native/server_main.cpp): a hash mismatch means they were rebuilt, and the queue stops for the gate.
step "the release gate's binaries are the ones queue 36d gated (E59)" gated_binaries.log bash -c \
  'sha256sum build/carthage-native build/libcarthage_dense.so && sha256sum -c --strict <<< "ac307f8e028dac7b8f078c71d3a87eb7178e86c92b16c63c3d378d1a205808f5  build/carthage-native
b977824edcc35e51efe0940bda3504b0d2b46320756484b0576e95dc7bcdaa38  build/libcarthage_dense.so"'
gate "gated binaries"
# AREA: tools/gate_plan.py --tier byte_identical master HEAD's lists (native/test_bpts.cu runs in the suite)
AREA="tests/test_server_native.py tests/test_format_golden.py tests/test_lookup_policy.py tests/test_serve_gpu.py
  tests/test_serve_plan.py tests/test_serve_vram_pressure.py tests/test_token_split.py tests/test_dense_graph_warm.py
  tests/test_dense_draft.py tests/test_dense_lookup.py tests/test_dense_rope_sidecar.py tests/test_engine.py
  tests/test_spec_sim.py tests/test_trace.py tests/test_verify_stats.py tests/test_bpts_draft_graph.py
  tests/test_bpts_long.py tests/test_bpts_native.py tests/test_dispatch_table.py tests/test_dispatch_kernels.py
  tests/test_gate_plan.py tests/test_fixes_register.py"
# shellcheck disable=SC2086
step "pytest area: G163 / E58 (the server's policy, CLI, differential and end-to-end tests), a process per file" \
  fast_tests.log $L timeout "$(T "pytest area: G163" --default 3600)" python3 tools/run_suite.py "$R/area" --files $AREA
idle || busy; gate "area tests"

# 2. the served speedup (timed rows: nothing else runs)
step "serve_spec_bench 3b heldout: plain vs --spec-policy (G163)" serve_spec_bench_3b_heldout.log $L timeout \
  "$(T "serve_spec_bench 3b heldout" --default 2400)" python3 tools/serve_spec_bench.py "$PWD/models/hf/Qwen2.5-3B-Instruct" \
  "$M/qwen2.5-3b-m0.cbin" research/n5/a18/prompts_heldout.json "$R/serve_spec_bench_3b_heldout.json" \
  --config "policy=--spec-policy $PWD/tools/hardware_profiles/spec_policy.json" --reps 3
grep "^aggregate" "$R/serve_spec_bench_3b_heldout.log" | sed 's/^/   /' >> "$LOG"
idle || busy; gate "serve_spec_bench (exactness)"
# the shipped per-model policy out of sample: the fresh set (research/n5/a18/prompts_fresh.json, written before any
# result on it; G157d / G157e deprioritised on their offline headroom), through the C ABI
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin
for m in 3b 1.5b; do
  step "lookup_bench $m fresh: plain vs -7:0 vs the hybrid -7:0:3 (the policy out of sample)" lookup_bench_${m}_fresh.log \
    $L timeout "$(T "lookup_bench $m fresh" --default 1800)" python3 tools/lookup_bench.py "$M/qwen2.5-$m-m0.cbin" \
    research/n5/a18/prompts_fresh.json "$R/lookup_bench_${m}_fresh.json" --config=-7:0 --config=-7:0:3 --draft "$D" --reps 3
  grep "^aggregate" "$R/lookup_bench_${m}_fresh.log" | sed 's/^/   /' >> "$LOG"
  idle || busy; gate "lookup_bench $m fresh (exactness)"
done
unset VRAM_KILL_MB

# 3-4.
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 37" pred_check_q37.log python3 tools/pred_check.py research/n5/predictions/q37.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q37.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 37 done (rc $st)"; exit $st
