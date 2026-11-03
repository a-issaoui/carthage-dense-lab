#!/bin/bash
# X5 queue 56 (2026-11-03), on the exact committed tree. (1) fair 7B comparison, screen 3: llama.cpp (pinned build, fa
# on, 6 threads) WITH speculation enabled (--spec-type draft-simple: queue 55 loaded the draft but the build's default
# type is none), Qwen2.5-0.5B-Instruct Q8_0 draft fully on the GPU: -ngl 16 (the most layers under the 3,400 cap with
# the draft, queue 55) x --spec-draft-n-max 3 / 4 / 6 / 8 / 12, and -ngl 14 x 4; one run each. (2) A B B A, 3 runs
# each: Carthage BPTS vs the best valid row (not over the cap, the draft accepting tokens). (3) merge validation:
# full suite, release gate r1 with Compute Sanitizer, the EC1 v1 validator, the 2 opt-in VRAM-pressure tests.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=$PWD/research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | $(sha256sum build/carthage-server build/libcarthage_bpts.so build/libcarthage_dense.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
echo "q56" > $MARK
cd bench/baselines || exit 1
export VRAM_KILL_MB=3400
l=llamacpp-q4km-q25-7b; c=carthage-bpts-q25-7b
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
cd ../.. && stamp "q56 screen 3 (speculation on)" && cd bench/baselines
run $l qwen2.5-7b w1 l1spec3_n16_d3 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-type", "draft-simple", "--spec-draft-n-max", "3"]}' 1 >> $R/q56_screen.log
run $l qwen2.5-7b w1 l1spec3_n16_d4 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-type", "draft-simple", "--spec-draft-n-max", "4"]}' 1 >> $R/q56_screen.log
run $l qwen2.5-7b w1 l1spec3_n16_d6 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-type", "draft-simple", "--spec-draft-n-max", "6"]}' 1 >> $R/q56_screen.log
run $l qwen2.5-7b w1 l1spec3_n16_d8 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-type", "draft-simple", "--spec-draft-n-max", "8"]}' 1 >> $R/q56_screen.log
run $l qwen2.5-7b w1 l1spec3_n16_d12 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-type", "draft-simple", "--spec-draft-n-max", "12"]}' 1 >> $R/q56_screen.log
run $l qwen2.5-7b w1 l1spec3_n14_d4 '{"ngl": 14, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-type", "draft-simple", "--spec-draft-n-max", "4"]}' 1 >> $R/q56_screen.log
python3 ../../research/x5/llama_spec_screen.py $l l1spec_ref l1spec3_n16_d3 l1spec3_n16_d4 l1spec3_n16_d6 l1spec3_n16_d8 l1spec3_n16_d12 l1spec3_n14_d4 > $R/q56_screen.jsonl 2>&1
best=$(python3 - "$R/q56_screen.jsonl" <<'PY'
import json, sys
from pathlib import Path
runs = Path("../../reports/baselines/runs/llamacpp-q4km-q25-7b/qwen2.5-7b/w1")
ok = []
for ln in open(sys.argv[1]):
    r = json.loads(ln)
    log = (runs / r["tag"] / "server.log")
    accepted = log.exists() and "draft acceptance" in log.read_text()
    if r.get("rc") == 0 and r.get("over_cap") is False and r.get("decode_median") and accepted:
        ok.append((r["decode_median"], r["tag"]))
print(max(ok)[1] if ok else "")
PY
)
echo "   best valid speculative row: ${best:-NONE}" >> ../../$LOG
if [ -n "$best" ]; then
  cfg=$(python3 -c "import json,sys; d=json.load(open('../../reports/baselines/runs/llamacpp-q4km-q25-7b/qwen2.5-7b/w1/$best/run.json'))['cfg']; print(json.dumps({'ngl': d['ngl'], 'extra': d['extra']}))")
  echo "$cfg" > $R/q56_best_cfg.json
  run $c qwen2.5-7b w1 l1fair_a '{}' 3 >> $R/q56_abba.log
  run $l qwen2.5-7b w1 l1fair_a "$cfg" 3 >> $R/q56_abba.log
  run $l qwen2.5-7b w1 l1fair_b "$cfg" 3 >> $R/q56_abba.log
  run $c qwen2.5-7b w1 l1fair_b '{}' 3 >> $R/q56_abba.log
fi
unset VRAM_KILL_MB
cd ../..
stamp "full suite"; timeout 14400 python3 tools/measuring_lock.py run -- python3 tools/run_suite.py $R/q56_suite > $R/q56_suite.log 2>&1; echo "   rc=$? $(tail -1 $R/q56_suite.log)" >> $LOG
stamp "release gate r1 --sanitize"; timeout 7200 python3 tools/measuring_lock.py run -- python3 tools/release_gate.py check r1 --sanitize > $R/q56_release_gate.log 2>&1; echo "   rc=$? $(tail -1 $R/q56_release_gate.log)" >> $LOG
stamp "EC1 v1 validator"; timeout 3600 python3 tools/ec1v1_validate.py > $R/q56_ec1v1.log 2>&1; echo "   rc=$? $(tail -1 $R/q56_ec1v1.log)" >> $LOG
stamp "opt-in pressure tests"; CARTHAGE_TEST_VRAM_PRESSURE=1 timeout 3600 python3 tools/measuring_lock.py run -- python3 -m pytest -q -p no:cacheprovider tests/test_serve_vram_pressure.py > $R/q56_pressure.log 2>&1; echo "   rc=$? $(tail -1 $R/q56_pressure.log)" >> $LOG
rm -f $MARK; stamp "queue 56 done"
