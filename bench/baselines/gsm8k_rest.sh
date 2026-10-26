#!/usr/bin/env bash
# GSM8K rows left after the 2026-10-26 campaign (llama.cpp's stream fix, see adapter_llamacpp.tokens)
set -u
cd "$(dirname "$0")"
export VRAM_KILL_MB=3400
LLAMA='{"fa":"on","ub":256,"threads":6}'
IDS=../../reports/baselines/gsm8k_C_ids.json
run() { python3 run.py "$@" 2>&1 | grep -v '^POWER' | tail -1; }
for q in q4km q5km q8_0; do run "llamacpp-$q" qwen3-0.6b "gsm8k:$IDS" r1 "$LLAMA" 1; done
run vllm qwen3-0.6b "gsm8k:$IDS" r1 '{"gpu_memory_utilization":0.75}' 1
echo "gsm8k done"
