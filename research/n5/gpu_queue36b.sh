#!/bin/bash
# N5 queue 36b (2026-11-06): research/n14-verify-stats. Queue 36 again after its area step failed on the harness
# (E54: one pytest process for dense and 7B files; the dense CUDA context left the 7B tests' admission short):
# the area tests now run through tools/run_suite.py --files (one process per file). G162: the verifier's launch
# statistics (max rows, graph / eager passes; cdense_verify_stats, ABI 11), RECOMMENDED_DRAFT_K = 3; E53: the release gate's sanitizer gains a C ABI case
# (tools/capi_sanitize_case.py: stream, reuse + warm, lookup + draft, a 9-row eager pass). What changed since master
# (41e3e67): native/engine.h, native/engine_forward.cu (two counter updates per verify pass, host only), native/
# capi_dense.cpp (the getter, ABI 11; libcarthage_dense.so, carthage-native, carthage-server rebuilt), runtime/
# native_dense.py, tools/release_gate.py, tools/capi_sanitize_case.py, tools/run_suite.py (E54), the tests. Fail fast:
#  0. Preflight (queue_lib): the 1.5B / 3B / 0.5B draft pinned, the kernels = r2's (no kernel changed).
#  1. Area tests (the counters, the policy, lookup / draft exactness, the gate's unit tests, dispatch), the release gate
#     r2 --sanitize (byte-identical, shipped rows, now with E53's C ABI case), EC1 (the library was rebuilt).
#  2. The counters' cost: tools/lookup_bench.py 3B held-out, plain vs the hybrid -7:0:3, 3 reps, against queue 35b
#     (89.2 / 123.0 tok/s). Timed rows: the host stays quiet.
#  3. The full suite on the exact tree. 4. tools/pred_check.py on q36b.json.
# Invalidated by: any change to the engine sources or build (the stamps), to the models, or to tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q36b; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 36b stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ $st -eq 0 ] || { stamp "queue 36b stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
D=$M/qwen2.5-0.5b-rtn-w4g64.cbin

preflight --models "qwen2.5-1.5b-m0 qwen2.5-3b-m0 qwen2.5-0.5b-rtn-w4g64" --kernels r2

# 1. correctness first
# tools/gate_plan.py --tier byte_identical master HEAD's list (native/test_bpts.cu runs in the suite)
AREA="tests/test_verify_stats.py tests/test_lookup_policy.py tests/test_native_dense_wrapper.py tests/test_release_gate.py
  tests/test_gate_plan.py tests/test_gemv_nc_exact.py tests/test_dense_lookup.py tests/test_dense_draft.py
  tests/test_dense_graph_warm.py tests/test_dense_rope_sidecar.py tests/test_engine.py tests/test_spec_sim.py
  tests/test_trace.py tests/test_serve_gpu.py tests/test_serve_plan.py tests/test_serve_vram_pressure.py
  tests/test_bpts_draft_graph.py tests/test_bpts_long.py tests/test_bpts_native.py tests/test_dispatch_table.py
  tests/test_dispatch_kernels.py tests/test_fixes_register.py"
# shellcheck disable=SC2086
step "pytest area: G162 / E53 (counters, policy, gate, lookup / draft exactness, dispatch), a process per file" \
  fast_tests.log $L timeout "$(T "pytest area: G162" --default 2400)" python3 tools/run_suite.py "$R/area" --files $AREA
idle || busy; gate "area tests"
step "release gate r2 --sanitize (byte-identical, shipped rows, E53's C ABI case)" release_gate.log $L timeout \
  "$(T " --sanitize")" python3 tools/release_gate.py check r2 --sanitize
idle || busy; gate "release gate"
step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"

# 2. the counters' cost (timed rows: nothing else runs)
step "lookup_bench 3b heldout: plain vs the hybrid -7:0:3 (G162 cost)" lookup_bench_3b_heldout.log $L timeout \
  "$(T "lookup_bench 3b heldout" --default 1800)" python3 tools/lookup_bench.py "$M/qwen2.5-3b-m0.cbin" \
  research/n5/a18/prompts_heldout.json "$R/lookup_bench_3b_heldout.json" --config=-7:0:3 --draft "$D" --reps 3
grep "^aggregate" "$R/lookup_bench_3b_heldout.log" | sed 's/^/   /' >> "$LOG"
idle || busy; gate "lookup_bench (exactness)"
unset VRAM_KILL_MB

# 3-4.
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 36b" pred_check_q36b.log python3 tools/pred_check.py research/n5/predictions/q36b.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q36b.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 36b done (rc $st)"; exit $st
