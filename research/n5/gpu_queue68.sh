#!/bin/bash
# N5 queue 68 (2026-11-13): GATE #1 (Tier 2, once per batch before the merge; memory tiered-validation) for the batch on
# research/n31-g168-default-r3 since the last gate: G271 (prefix reuse + warm default), G288 (qgemm2 A tile), G289
# (rebuild SWAR), G327 / G334 (host buffer), G326 / G328 tools, G333's diagnostics. Every engine change in the batch is
# byte_identical, each with its own exactness evidence (results/g288, g289, g334, g271); this gate re-checks the whole.
#  1. release gate vs r2 with --sanitize (the dense paths byte-identical + Compute Sanitizer; ~1.7 h, queue 54's budget).
#  2. EC1 v1 validation of THIS build (tools/ec1v1_validate.py): the dense engines' 64-row reuse (FIXES G337).
#  3. the full suite, one pytest process per file (tools/run_suite.py: G321's in-process CUDA is separated by
#     construction); deselected: test_bpts_kv8v_engine.py::test_multi_slot_suite_under_kv8v (FIXES G291: up to 8 h,
#     nested; KV8V is not served since G266) - the deselection is recorded in FIXES G291.
# Budget [estimate]: 1 ~1.7 h, 2 ~0.3 h, 3 ~2-2.5 h: ~4.5 h. Reason for > 3 h: the merge gate (standing rule: the full
# suite on the exact tree before a merge). A failing step stops the queue (nothing after it can pass the gate).
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q68; mkdir -p "$R"
LOG=research/n5/results/gpu_queue.log
exec >> "$R/queue.out" 2>&1
. research/n5/queue_lib.sh
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 68 stopped: $1 (rc 1)"; exit 1; }; }
L="python3 tools/measuring_lock.py run --"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { stamp "queue 68 refused: tracked changes (rc 1)"; exit 1; }
stamp "queue 68 start (GATE #1)"
step "Q1 release gate r2 --sanitize" q1_release.log $L timeout -k 60 9000 python3 tools/release_gate.py check r2 --sanitize
gate "release gate"
step "Q2 EC1 v1 validation" q2_ec1.log $L timeout -k 60 3600 python3 tools/ec1v1_validate.py
gate "EC1 validation"
step "Q3 full suite" q3_suite.log $L timeout -k 60 14400 python3 tools/run_suite.py "$R/suite" -- \
  --deselect tests/test_bpts_kv8v_engine.py::test_multi_slot_suite_under_kv8v
gate "full suite"
stamp "queue 68 done (GATE #1 passed)"
