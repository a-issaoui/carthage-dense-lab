#!/usr/bin/env bash
# The 2026-10-26 baseline campaign (bench/baselines/README.md): frozen configurations from the tuning pass, then every
# workload, perplexity and GSM8K. One GPU job at a time (run.py refuses to start while the GPU is busy).
set -u
cd "$(dirname "$0")"
export VRAM_KILL_MB=3400
LLAMA='{"fa":"on","ub":256,"threads":6}'   # tuning pass t0 (t1 / t3 within 0.2%; fa off -13%)
VLLM='{"gpu_memory_utilization":0.75}'     # tuning pass t0 (FLEX / TRITON attention identical)
FP16='{"env":{"CARTHAGE_KV8V":"0"}}'      # Carthage with the FP16 cache forced (reference row at long context)
IDS=../../reports/baselines/gsm8k_C_ids.json
PPL=../../reports/baselines/ppl
mkdir -p "$PPL"
run() { python3 run.py "$@" 2>&1 | grep -v '^POWER' | tail -1; }

# speed: W1 (512-token prompts), long context, closed batches
for e in carthage llamacpp-q4km llamacpp-q5km llamacpp-q8_0 llamacpp-oct02-q4km; do
  c='{}'; [[ $e == llamacpp* ]] && c=$LLAMA
  run "$e" qwen3-0.6b w1 r1 "$c" 3
done
for e in vllm vllm-0.30; do run "$e" qwen3-0.6b w1 r1 "$VLLM" 3; done
for n in 2048 4096; do
  run carthage qwen3-0.6b "wlong:$n" "r1-$n" '{}' 3
  run carthage qwen3-0.6b "wlong:$n" "fp16-$n" "$FP16" 3
  for q in q4km q5km q8_0; do run "llamacpp-$q" qwen3-0.6b "wlong:$n" "r1-$n" "$LLAMA" 3; done
  run vllm qwen3-0.6b "wlong:$n" "r1-$n" "$VLLM" 3
done
run carthage qwen3-0.6b w2 r1 '{}' 3
run llamacpp-q4km qwen3-0.6b w2 r1 "$LLAMA" 3
run vllm qwen3-0.6b w2 r1 "$VLLM" 3

# perplexity on the reference chunks
for q in q4km q5km q8_0; do
  gguf=$(python3 -c "import engines;print(engines.GGUF['$q'])")
  python3 ../../tools/measuring_lock.py run -- python3 score_llamacpp.py ../../third_party/llama.cpp/build/bin "$gguf" qwen3-0.6b \
    "$PPL/llamacpp-$q.json" -ngl 99 -fa on 2>&1 | tail -1
done
cbin=$(python3 -c "import engines;print(engines.CBIN)")
envs=$(python3 -c "import engines;print(' '.join(f'{k}={v}' for k,v in engines.ENGINES['carthage'][3]['env'].items()))")
python3 ../../tools/measuring_lock.py run -- python3 score_carthage.py "$cbin" qwen3-0.6b "$PPL/carthage.json" $envs 2>&1 | tail -1
envs_kv8v=$(echo "$envs" | sed 's/CARTHAGE_KV8V=auto/CARTHAGE_KV8V=1/')  # llscore's engine is 1,024 positions: auto = FP16
python3 ../../tools/measuring_lock.py run -- python3 score_carthage.py "$cbin" qwen3-0.6b "$PPL/carthage-kv8v.json" $envs_kv8v 2>&1 | tail -1
run vllm qwen3-0.6b score r1 "$VLLM" 1
python3 ppl_from_score.py ../../reports/baselines/runs/vllm/qwen3-0.6b/score/r1/driver.jsonl qwen3-0.6b "$PPL/vllm.json"

# GSM8K set C
run carthage qwen3-0.6b "gsm8k:$IDS" r1 '{}' 1
run carthage qwen3-0.6b "gsm8k:$IDS" fp16 "$FP16" 1
for q in q4km q5km q8_0; do run "llamacpp-$q" qwen3-0.6b "gsm8k:$IDS" r1 "$LLAMA" 1; done
run vllm qwen3-0.6b "gsm8k:$IDS" r1 "$VLLM" 1
echo "campaign done"
