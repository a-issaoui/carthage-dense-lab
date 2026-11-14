#!/bin/bash
# N5 queue 67 (2026-11-13): G271's measurement, prefix reuse off vs on vs warm, per engine
# (plans/2026-11-13_g271_prefix_reuse_default.md, "Script and arms", "Decision rule", review amendments).
#  0. GPU test: the startup record's new reuse fields on a real engine (test_serve_gpu spec-policy test). STOP on a failure.
#     The engines' code is unchanged since their reuse suites passed (only server_main.cpp changed), so those
#     suites are not re-run here.
#  1. the 7B: arms OFF / R / W200 / W0 x 3 interleaved passes of script S1 (results/g271/s1.json); exactness vs OFF
#     per pass (answer hashes), STOP on any difference (a P0 finding).
#  2. the dense 1.5B, then the 3B: the same (review #9: each engine measured, or its default stays).
# Budget [estimate]: 0 ~5 min, 1 ~25 min, 2 ~2 x 15 min: ~1 h. Accuracy and timing in one run: the host stays quiet.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/g271/q67; mkdir -p "$R"
LOG=research/n5/results/gpu_queue.log
exec >> "$R/queue.out" 2>&1
. research/n5/queue_lib.sh
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 67 stopped: $1 (rc 1)"; exit 1; }; }
L="python3 tools/measuring_lock.py run --"
stamp "queue 67 start (G271 prefix reuse arms)"
step "Q0 startup reuse fields (GPU test)" q0_test.log $L env CUDA_VISIBLE_DEVICES=0 timeout -k 60 900 python3 -m pytest -q \
  tests/test_serve_gpu.py -k test_native_server_spec_policy_keeps_greedy_answers
gate "the startup reuse fields"
for e in 7b 1.5b 3b; do
  step "Q1 arms $e" "arms_$e.log" $L timeout -k 60 3600 python3 research/n5/results/g271/q67_arms.py "$e" "$R/$e" --passes 3
  gate "arms $e"
done
stamp "queue 67 done"
