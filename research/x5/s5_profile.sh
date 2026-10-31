#!/usr/bin/env bash
# X5 PLAN item 3 (S5a) preparation: where a verify pass of R rows spends its time, before any kernel work.
# (1) the verify cost curve with the INT8-V cache (CARTHAGE_KV8V=1: DT1R multi-row attention, row-invariant);
# (2) nsys with CUDA-graph nodes traced, R = 1 / 8 / 16 at contexts 512 and 2048: kernel time per pass by kernel.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
R=research/x5/results/s5
mkdir -p $R
lock() { for _ in $(seq 5000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?
  case "$o" in *"GPU BUSY"*) sleep 30;; *) echo "$o" | grep -v -E "^POWER|hwtune"; return $rc;; esac; done; }
for m in qwen2.5-1.5b-m0 qwen2.5-3b-m0; do for c in 512 2048; do
  j=$(lock env CARTHAGE_KV8V=1 build/x5_verify_cost models/cbin/$m.cbin $c 40 | grep "^{"); [ -n "$j" ] && echo "$m kv8v $j" >> $R/verify_cost_kv8v.txt || echo "FAILED kv8v $m $c"
done; done
cat > $R/prof.sh <<'IN'
cd "$(dirname "$0")/../../../.."
for kv in 0 1; do for R in 1 8 16; do for c in 512 2048; do
  o=research/x5/results/s5/q15_kv${kv}_R${R}_c${c}
  CARTHAGE_KV8V=$kv nsys profile -o $o --force-overwrite true -t cuda --cuda-graph-trace=node \
    build/x5_verify_cost models/cbin/qwen2.5-1.5b-m0.cbin $c 40 $R > $o.out 2>&1
  nsys stats -r cuda_gpu_kern_sum -f csv -o $o $o.nsys-rep > /dev/null 2>&1
  rm -f $o.sqlite
done; done; done
IN
lock bash $R/prof.sh
echo "s5 profile done"
