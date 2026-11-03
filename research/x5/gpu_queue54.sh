#!/bin/bash
# X5 queue 54 (2026-11-03): fair 7B comparison, screen: llama.cpp (pinned build, tuned fa on / 6 threads) with its own
# speculative decoding (Qwen2.5-0.5B-Instruct Q8_0 draft, converted from /models/gpu/Qwen2.5-0.5B-Instruct, fully on the
# GPU, draft context 1024): -ngl 14 / 16 / 17 / 18 x --draft-max 4 / 8 / 16, one run each (W1, 3 passages); plus the
# no-speculation reference row l1spec_ref. Judged at VRAM_KILL_MB 3400 (an over-cap row is invalid).
cd "$(dirname "$0")/../../bench/baselines" || exit 1
export VRAM_KILL_MB=3400
LOG=../../research/x5/results/gpu_queue.log; R=../../research/x5/results
l=llamacpp-q4km-q25-7b
run() { for i in $(seq 120); do o=$(python3 run.py "$@" 2>&1); rc=$?; o=$(echo "$o" | grep -v '^POWER' | tail -1)
  case "$o" in *"GPU BUSY"*|*"GPU busy"*) sleep 30;; *) echo "$o"; [ $rc -eq 0 ] || echo "FAILED (rc $rc): $*"; return;; esac; done; }
echo "== $(date '+%F %T') queue 54 llama.cpp speculative screen | git $(git rev-parse --short HEAD)" >> $LOG
run $l qwen2.5-7b w1 l1spec_ref '{}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n14_d4 '{"ngl": 14, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "4"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n14_d8 '{"ngl": 14, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "8"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n14_d16 '{"ngl": 14, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "16"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n16_d4 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "4"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n16_d8 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "8"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n16_d16 '{"ngl": 16, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "16"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n17_d4 '{"ngl": 17, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "4"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n17_d8 '{"ngl": 17, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "8"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n17_d16 '{"ngl": 17, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "16"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n18_d4 '{"ngl": 18, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "4"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n18_d8 '{"ngl": 18, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "8"]}' 1 >> $R/q54_screen.log
run $l qwen2.5-7b w1 l1spec_n18_d16 '{"ngl": 18, "extra": ["-md", "/models/carthage-archive/gguf/qwen2.5-0.5b-instruct-q8_0.gguf", "-ngld", "99", "-cd", "1024", "--draft-max", "16"]}' 1 >> $R/q54_screen.log
python3 ../../research/x5/llama_spec_screen.py $l l1spec_ref $(for n in 14 16 17 18; do for d in 4 8 16; do printf "l1spec_n%s_d%s " $n $d; done; done) > $R/q54_screen.jsonl 2>&1
echo "== $(date '+%F %T') queue 54 done" >> $LOG
