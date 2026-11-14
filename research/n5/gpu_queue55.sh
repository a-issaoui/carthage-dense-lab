#!/bin/bash
# N5 queue 55 (2026-11-08): research/n31-g168-default-r3's gate. G168's default flip (CARTHAGE_LONG_MIN_POS unset = the
# measured kLongMinPos switch, gated by queue 54), G180 (the release gate's shipped rows straddle each model's switch,
# read from the candidate's launch plan), G181 (llama.cpp entries default to the tuned config); D12's head-to-head in
# one session (G181's reruns, G182's same-session ceiling). Fail-fast: correctness before any timed row.
#  0. Preflight. 1. The CPU area. 2. The GPU area: plans == captures, the dispatch kernels, the harness.
#  3. The release gate r2 --sanitize: the default flip changes numerics on the 1.5B / 3B at [1,024, switch), so the
#     check must differ in the shipped q25_* rows only (tfscore + llscore of each model), every other check identical,
#     the sanitizers clean. 4. flags-equal: the default == CARTHAGE_LONG_MIN_POS=auto over those rows (queue 54's gated
#     arm), so queue 54's GSM8K / NLL gates carry over. STOP on a failure.
#  5. Timed (the host stays quiet): build/membw, then per cell Carthage and llama.cpp back to back (the anchor first),
#     build/membw again. 6. EC1 (the library was rebuilt), the full suite. 7. pred_check.
# After: the read-out, then `release_gate.py freeze r3` from that clean commit (the new byte-identical reference).
# A correctness gate reads its own step's rc (ql_rc, E78).
# Invalidated by: a native source or build change (the stamps), the models, tools/run_suite.py.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q55; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
unset CARTHAGE_DT1F CARTHAGE_CACHECFG CARTHAGE_DT1F_GB CARTHAGE_TRW1 CARTHAGE_PAIR_SILUFUSE CARTHAGE_HEAD_ARGMAX \
  CARTHAGE_GEMV_PF CARTHAGE_GEMV_PF_FORCE CARTHAGE_GEMV_NC1 CARTHAGE_GEMV_NC1_PF CARTHAGE_TRI1_NC1 CARTHAGE_MAX_LEN \
  CARTHAGE_LONG_MIN_POS CARTHAGE_KV8V CARTHAGE_ROPE_TABLE OMP_PLACES OMP_PROC_BIND
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 55 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 55 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }

preflight --models "qwen2.5-0.5b-rtn-w4g64 qwen3-0.6b-head-w4g256-prod-gptq qwen2.5-1.5b-m0 qwen2.5-3b-m0"

# shellcheck disable=SC2086  # QL_AREA is a list of paths
step "pytest area (CPU)" fast_tests.log timeout "$(T "pytest area (CPU)" --default 900)" python3 tools/run_suite.py \
  "$R/area_cpu" --files $QL_AREA tests/test_release_gate.py tests/test_knobs.py tests/test_dispatch_table.py
gate "CPU area tests"
step "pytest GPU: plans == captures, dispatch kernels, the harness" gpu_tests.log $L timeout \
  "$(T "pytest GPU area" --default 2400)" python3 tools/run_suite.py "$R/area_gpu" --files tests/test_launch_plan.py \
  tests/test_dispatch_kernels.py tests/test_baselines_harness.py
idle || busy; gate "GPU area tests"
# expected FAIL (a reassociation on the shipped rows); the gate is the differing set, read from the report
# (its rc 1 is the expected FAIL verdict; a crash also exits 1 but writes no report, which the next step refuses: the
# commit's report is removed first, so a stale one cannot pass, Codex q55 #2)
RG=reports/release/check-r2-$(git rev-parse HEAD | cut -c1-12).json; rm -f "$RG"
[ ! -e "$RG" ] || { stamp "queue 55 stopped: cannot remove the stale $RG (rc 1)"; exit 1; }  # Codex q55 r2 #1
step "release gate r2 --sanitize (expected: only the shipped q25 rows differ)" release_gate.log $L timeout \
  "$(T " --sanitize" --default 6118)" bash -c '"$@"; r=$?; echo "release gate rc=$r (1 expected)"; [ $r -le 1 ]' _ \
  python3 tools/release_gate.py check r2 --sanitize
idle || busy
step "release gate r2: the differing set" release_gate_diff.log python3 -c 'import json, sys
r = json.load(open(sys.argv[1])); want = {f"q25_{m}/{c}" for m in ("1.5b", "3b") for c in ("tfscore", "llscore")}
ok = set(r["differing"]) == want and r["library_kernels_equal_executable"] and r["candidate_unchanged_during_run"] \
  and all(v == "clean" for v in r["sanitizer"].values()) and r["shipped_switch"] == {"q25_1.5b": 1515, "q25_3b": 2940}
print(r["checks"], sorted(r["differing"]), r["shipped_switch"], r["sanitizer"], f"ok={int(ok)}"); sys.exit(0 if ok else 1)' \
  "$RG"
gate "release gate differing set"
step "flags-equal: the default == CARTHAGE_LONG_MIN_POS=auto (queue 54's gated arm)" flags_equal.log $L timeout 3600 \
  python3 tools/release_gate.py flags-equal --flags CARTHAGE_LONG_MIN_POS=auto
idle || busy; gate "flags-equal"

# timed rows from here: D12's head-to-head in one session (bench/baselines/run.py, gpu.csv per run)
step "membw before" membw_before.log $L build/membw 1024
idle || busy
board() { local eng=$1 cell=$2 wl=$3 tag=$4 cfg=$5
  step "D12 $eng $wl $tag" "d12_${eng}_${wl/:/}_$tag.log" timeout "$(T "D12 run" --default 3600)" bash -c 'cd bench/baselines && for i in $(seq 120); do
    o=$(python3 run.py "$@" 3 2>&1); rc=$?; case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; exit $rc;; esac
    done; exit 1' _ "$eng" "$cell" "$wl" "${tag}_${wl/:/}" "$cfg"
  idle || busy
}
board llamacpp-q4km qwen3-0.6b w1 q55_anchor '{}'  # '{}' is the tuned config now (G181)
for w in w128 w1 wlong:2048 wlong:4096; do
  board carthage qwen3-0.6b "$w" q55 '{}'
  [ "$w" = w1 ] || board llamacpp-q4km qwen3-0.6b "$w" q55 '{}'
done
for m in 1.5b 3b; do
  for w in w128 w1 wlong:2048 wlong:4096; do
    board "carthage-m0-q25-$m" "qwen2.5-$m" "$w" q55 '{}'
    board "llamacpp-q4km-q25-$m" "qwen2.5-$m" "$w" q55 '{}'
  done
done
# the 32k comparators at the tuned config (the October fa-on rows ran ub 512; Carthage's q54 rows stand: same kernels)
for m in 1.5b 3b; do board "llamacpp-q4km-q25-$m" "qwen2.5-$m" wlong:32000 q55 '{}'; done
step "membw after" membw_after.log $L build/membw 1024
idle || busy

step "EC1 v1 validator (the library was rebuilt)" ec1v1.log $L timeout "$(T "EC1 v1")" python3 tools/ec1v1_validate.py
idle || busy; gate "EC1"
step "full suite" suite.log $L timeout "$(T "full suite")" python3 tools/run_suite.py "$R/suite"
idle || busy
step "predicted vs measured: queue 55" pred_check_q55.log python3 tools/pred_check.py research/n5/predictions/q55.json
grep -hE "MODEL BUG|UNMEASURED" "$R/pred_check_q55.log" | sed 's/^/   /' >> "$LOG"
stamp "queue 55 done (rc $st)"; exit $st
