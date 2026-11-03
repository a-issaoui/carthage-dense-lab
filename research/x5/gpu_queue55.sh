#!/bin/bash
# X5 queue 55 (2026-11-03): fair 7B comparison, screen (queue 54 failed: the pinned build has no -cd / --draft-max; its flags are --spec-draft-*): llama.cpp (pinned build, tuned fa on / 6 threads) with its own
# speculative decoding (Qwen2.5-0.5B-Instruct Q8_0 draft, converted from /models/gpu/Qwen2.5-0.5B-Instruct, fully on the
# GPU, draft context = the slot's): -ngl 14 / 16 / 17 / 18 x --spec-draft-n-max 3 / 6 / 12, one run each (W1, 3 passages); plus the
# no-speculation reference row l1spec_ref. Judged at VRAM_KILL_MB 3400 (an over-cap row is invalid).
cd "$(dirname "$0")/../../bench/baselines" || exit 1
export VRAM_KILL_MB=3400
LOG=../../research/x5/results/gpu_queue.log; R=../../research/x5/results
l=llamacpp-q4km-q25-7b
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
echo "== $(date '+%F %T') queue 55 llama.cpp speculative screen (fixed flags) | git $(git rev-parse --short HEAD)" >> $LOG
run $l qwen2.5-7b w1 l1spec2_n14_d3 '{"ngl": 14, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "3"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n14_d6 '{"ngl": 14, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "6"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n14_d12 '{"ngl": 14, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "12"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n16_d3 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "3"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n16_d6 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "6"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n16_d12 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "12"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n17_d3 '{"ngl": 17, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "3"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n17_d6 '{"ngl": 17, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "6"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n17_d12 '{"ngl": 17, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "12"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n18_d3 '{"ngl": 18, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "3"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n18_d6 '{"ngl": 18, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "6"]}' 1 >> $R/q55_screen.log
run $l qwen2.5-7b w1 l1spec2_n18_d12 '{"ngl": 18, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "--spec-draft-n-max", "12"]}' 1 >> $R/q55_screen.log
python3 ../../research/x5/llama_spec_screen.py $l l1spec_ref $(for n in 14 16 17 18; do for d in 3 6 12; do printf "l1spec2_n%s_d%s " $n $d; done; done) > $R/q55_screen.jsonl 2>&1
echo "== $(date '+%F %T') queue 55 done" >> $LOG
