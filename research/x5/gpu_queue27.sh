#!/bin/bash
# X5 serialized queue 27 (2026-11-01): L4 beyond 4,096 positions (extended RoPE table): Carthage 6144 / LO 0 vs
# llama.cpp ctx 6144 (-ngl 18 / 16) at 3,900 and 5,900-token prompts (memory recorded: a run over 3,400 MiB is
# invalid), then the 7B gates (native, long, batch, reuse tests; specplain).
cd "$(dirname "$0")/../.." || exit 1
LOG=research/x5/results/gpu_queue.log; MARK=research/x5/results/BENCH_ACTIVE; R=research/x5/results
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) + L4 | $(sha256sum build/libcarthage_bpts.so build/carthage-bpts | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> $LOG; }
lock() { local o rc; for i in $(seq 2000); do o=$(python3 tools/measuring_lock.py run -- "$@" 2>&1); rc=$?; [ $rc -ne 75 ] && break; sleep 5; done; echo "$o"; return $rc; }
export CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 CARTHAGE_ROPE_TABLE=$PWD/models/cbin/qwen2.5-7b-bpts-gptq-had.rope8192.bin
echo "long ctx 6k" > $MARK
stamp "long context 6144"; LONG_LENGTHS=1900,3900,5900 python3 tools/measuring_lock.py run -- python3 research/x5/long_ctx.py $R/long_ctx_6k.jsonl carthage:6144:0 llama:6144:18 llama:6144:16 > $R/long_ctx_6k.log 2>&1; echo "   rc=$?" >> $LOG
python3 -c "
import json
for l in open('$R/long_ctx_6k.jsonl'):
    d = json.loads(l)
    if 'failed' in d: print('    %-24s FAILED %s' % (d['engine'], d['failed'][:80])); continue
    print('    %-24s prompt %5d  mem %5d MiB  prefill %6.2f s (%6.1f tok/s)  decode %6.2f tok/s' % (d['engine'], d['prompt'], d['mem_mib'], d['prefill_s'], d['prefill_tok_s'], d['decode_tok_s']))
" >> $LOG 2>&1
rm -f $MARK
unset CARTHAGE_ROPE_TABLE
export CARTHAGE_LO_CACHE_MB=240
stamp "7B tests (native, long, batch, reuse)"; lock python3 -m pytest -q -p no:cacheprovider tests/test_bpts_native.py tests/test_bpts_long.py tests/test_bpts_batch.py tests/test_bpts_reuse.py tests/test_bpts_reuse_cr1.py > $R/q27_tests.log 2>&1; echo "   rc=$? $(grep -E 'passed|failed' $R/q27_tests.log | tail -1)" >> $LOG
stamp "specplain defaults on l1_specplain_prompts"; lock build/carthage-bpts specplain models/cbin/qwen2.5-7b-bpts-gptq-had.cbin $R/l1_specplain_prompts.json 128 3 > $R/q27_specplain.log 2>&1; echo "   $(tail -1 $R/q27_specplain.log)" >> $LOG
stamp "lint"; timeout 900 make lint > $R/q27_lint.log 2>&1; echo "   rc=$?" >> $LOG
stamp "queue 27 done"
