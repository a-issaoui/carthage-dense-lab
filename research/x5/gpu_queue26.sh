#!/bin/bash
# X5 serialized queue 26 (2026-11-01): long-context step 0 on the 7B (research/x5/long_ctx.py): memory, prefill and
# decode by prompt length for Carthage (2048/LO240, 4096/LO120, 6144/LO0) and llama.cpp (ctx 2048 / 4096 / 6144).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) | $(sha256sum build/libcarthage_bpts.so | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
export CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10
echo "long ctx" > $MARK
stamp "long-context step 0"; python3 tools/measuring_lock.py run -- python3 research/x5/long_ctx.py $R/long_ctx.jsonl carthage:2048:240 carthage:4096:120 carthage:6144:0 llama:2048:20 llama:4096:20 llama:6144:16 > $R/long_ctx.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "
import json
for l in open('$R/long_ctx.jsonl'):
    d = json.loads(l)
    if 'failed' in d: print('    %-24s FAILED %s' % (d['engine'], d['failed'][:80])); continue
    print('    %-24s prompt %5d  mem %5d MiB  prefill %6.2f s (%6.1f tok/s)  decode %6.2f tok/s' % (d['engine'], d['prompt'], d['mem_mib'], d['prefill_s'], d['prefill_tok_s'], d['decode_tok_s']))
" >> $LOG 2>&1
rm -f $MARK; stamp "queue 26 done"
