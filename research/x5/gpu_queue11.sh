#!/bin/bash
# X5 serialized GPU queue 11: after queue 10. L1-D05 go / no-go: convert Qwen2.5-0.5B (RTN W4 g64; convert.py needs
# CUDA, so it runs here, not beside another GPU job), then the VRAM fit of the 7B at LO 0 + the 0.5B engine.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD)" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
until grep -q "queue 10 done" $LOG; do sleep 30; done
stamp "convert Qwen2.5-0.5B RTN W4 g64"; lock python3 tools/convert.py /models/carthage-archive/models/Qwen2.5-0.5B-Instruct models/cbin/qwen2.5-0.5b-rtn-w4g64.cbin --bits 4 --group 64 > $R/q11_convert.log 2>&1; echo "   rc=$? $(ls -la models/cbin/qwen2.5-0.5b-rtn-w4g64.cbin 2>&1 | awk '{print $5}') bytes" >> $LOG
stamp "L1-D05 VRAM fit"; OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 lock python3 research/x5/l1_d05_vram.py > $R/q11_vram.log 2>&1; echo "   rc=$? $(grep '^{' $R/q11_vram.log | tail -1)" >> $LOG
stamp "queue 11 done"
