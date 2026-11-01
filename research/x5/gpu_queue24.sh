#!/bin/bash
# X5 serialized queue 24 (2026-11-01): P3 load benchmark at VRAM-compliant batching configs (queue 23's 4 x 1024 at LO 240
# peaked at 3,514 MiB > the 3,400 cap: invalid): 4 x 1024 at LO 120, 2 x 1024 at LO 240.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + P3 fixes | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG
  echo "   driver/gpu: $(nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate --format=csv,noheader) | load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG; }
echo "load bench" > $MARK
stamp "load benchmark 7B, VRAM-compliant batching"; OMP_WAIT_POLICY=ACTIVE python3 tools/measuring_lock.py run -- python3 research/x5/load_bench.py $R/load_bench2.jsonl carthage:4:120:1024 carthage:2:240:1024 > $R/load_bench2.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "
import json
for l in open('$R/load_bench2.jsonl'):
    d = json.loads(l); print('    %-28s rate %.1f  agg %6.2f tok/s  ttft p50 %.2f p95 %.2f s  decode p50 %.1f p5 %.1f tok/s  gap p95 %.0f ms  peak %d MiB' % (d['engine'], d['rate'], d['aggregate_tok_s'], d['ttft_p50'], d['ttft_p95'], d['decode_tok_s_p50'], d['decode_tok_s_p5'], d['gap_p95_ms'], d['peak_mib']))
" >> $LOG 2>&1
rm -f $MARK; stamp "queue 24 done"
