#!/bin/bash
# X5 serialized queue 29 (2026-11-01): P3b joining prefill in pieces: the open-loop load benchmark (4 x 1024, LO 120,
# the same Poisson arrivals) with pieces 0 (whole prefill) / 64 / 128, twice each (order A B C C B A).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + P3b | $(sha256sum build/carthage-server build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
echo "load bench pieces" > $MARK
stamp "load benchmark P3b pieces"; LOAD_RATES=0.5,1.0 OMP_WAIT_POLICY=ACTIVE python3 tools/measuring_lock.py run -- python3 research/x5/load_bench.py $R/load_piece.jsonl carthage:4:120:1024:0 carthage:4:120:1024:64 carthage:4:120:1024:128 carthage:4:120:1024:128 carthage:4:120:1024:64 carthage:4:120:1024:0 > $R/load_piece.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "
import json
for l in open('$R/load_piece.jsonl'):
    d = json.loads(l); print('    %-36s rate %.1f agg %5.1f  ttft p50 %.2f p95 %.2f  gaps p50 %.0f p95 %.0f p99 %.0f ms  lat p50 %.1f p95 %.1f s  dec p50 %.1f  peak %d' % (d['engine'], d['rate'], d['aggregate_tok_s'], d['ttft_p50'], d['ttft_p95'], d['all_gaps_p50_ms'], d['all_gaps_p95_ms'], d['all_gaps_p99_ms'], d['latency_p50'], d['latency_p95'], d['decode_tok_s_p50'], d['peak_mib']))
" >> $LOG 2>&1
rm -f $MARK; stamp "queue 29 done"
