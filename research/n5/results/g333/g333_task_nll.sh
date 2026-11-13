#!/bin/bash
# N5 G333 (plans/2026-11-13_g333_reassociation_gate.md): the task-text arms of R2 / R3, a diagnostic after Codex's plan
# review (codex_plan.txt). GSM8K-format text, 512-id windows, the last 256 scored, under pa1 then pa2, on queue 66's
# binary and configuration. ~41 min per arm [calc]. Usage: g333_task_nll.sh [N_WINDOWS]   (2 = the preflight)
set -u
cd "$(dirname "$0")/../../../.." || exit 1
R=research/n5/results/g333; N=${1:-400}; T=$R/task_n$N; mkdir -p "$T"
BIN=build/carthage-bpts; F=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin
[ "$(sha256sum $BIN | cut -c1-12)" = 508f5f33bdc6 ] || { echo "$BIN is not queue 66's binary" | tee "$T/stop"; exit 1; }
head -n "$N" $R/items/task512_gsm8k.txt > "$T/items.txt"
[ "$(wc -l < "$T/items.txt")" = "$N" ] || { echo "fewer than $N windows" | tee "$T/stop"; exit 1; }
for arm in pa1 pa2; do
  echo "$(date '+%F %T') $arm start, load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$T/log"
  python3 tools/measuring_lock.py run -- env CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE \
    OMP_NUM_THREADS=10 CARTHAGE_BPTS_PREFILL_ATTN=$arm timeout $((N * 12 + 300)) $BIN ppllong $F "$T/items.txt" 512 256 \
    > "$T/$arm.jsonl" 2> "$T/$arm.err"
  rc=$?; echo "$(date '+%F %T') $arm rc $rc" >> "$T/log"
  [ $rc = 0 ] && [ "$(wc -l < "$T/$arm.jsonl")" = "$N" ] && grep -q "^BPTS prefill attention: $arm$" "$T/$arm.err" ||
    { echo "$arm failed (rc $rc)" | tee "$T/stop"; exit 1; }
done
echo "$(date '+%F %T') done" >> "$T/log"
