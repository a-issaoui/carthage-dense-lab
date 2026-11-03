#!/bin/bash
# X5 serialized queue 30 (2026-11-01): P3b on agent-like long inputs (LOAD_LONG: 530-820 token prompts, 2-4 prefill
# chunks): pieces 0 / 128 / 256, order A B C C B A, 4 x 1024 at LO 120, rates 0.25 / 0.5 req/s.
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + P3b | $(sha256sum build/carthage-server | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
echo "load bench long" > $MARK
stamp "load benchmark P3b long inputs"; LOAD_LONG=1 LOAD_RATES=0.25,0.5 OMP_WAIT_POLICY=ACTIVE python3 tools/measuring_lock.py run -- python3 research/x5/load_bench.py $R/load_piece_long.jsonl carthage:4:120:1024:0 carthage:4:120:1024:128 carthage:4:120:1024:256 carthage:4:120:1024:256 carthage:4:120:1024:128 carthage:4:120:1024:0 > $R/load_piece_long.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "
import json
for l in open('$R/load_piece_long.jsonl'):
    d = json.loads(l); print('    %-36s rate %.2f agg %5.1f  ttft p50 %.2f p95 %.2f  gaps p50 %.0f p95 %.0f p99 %.0f ms  lat p50 %.1f p95 %.1f s  dec p50 %.1f  tokens %d  peak %d' % (d['engine'], d['rate'], d['aggregate_tok_s'], d['ttft_p50'], d['ttft_p95'], d['all_gaps_p50_ms'], d['all_gaps_p95_ms'], d['all_gaps_p99_ms'], d['latency_p50'], d['latency_p95'], d['decode_tok_s_p50'], d['tokens'], d['peak_mib']))
" >> $LOG 2>&1
rm -f $MARK; stamp "queue 30 done"
