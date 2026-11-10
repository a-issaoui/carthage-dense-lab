#!/bin/bash
# N5 queue 56 (2026-11-10): G204 / G207 / G215 R1 gates (research/n5/plans/2026-11-10_7b_requant.md). Two new 7B BPTS
# files from one GPTQ run (act-order + MSE + --head): "rtn" = the converter's own RTN W4 head, "gh" = the GPTQ head
# patched in (tools/patch_w8_cbin.py --only lm_head). CPU checks done before this queue (results/g204_requant):
# round-trip 1124 / 1124 body checks, the head bytes == the GPTQ file's, the manifests equal the served file's.
# Fail-fast: exactness first, then the cheap bench (tokens / pass, tok/s; quiet host), then the full-set ppl of both.
#  1. specplain gh, rtn (speculative == plain, 11 prompts x 128, K 3). STOP on a failure.
#  2. bench K3 128 tokens, 3 runs per file, interleaved old / gh / rtn (ABBA-style rotation).
#  3. ppl 583 chunks: gh, then rtn, paired later against results/g91_ppl/full_llama.txt and full_bpts.txt.
# After: the read-out; GSM8K D only for a keep-candidate (the plan's gate 4), in its own queue.
# Invalidated by: a native source or build change (the stamps), the models.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q56; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3400  # E20
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10  # the served 7B config
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 56 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 56 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
OLD=qwen2.5-7b-bpts-gptq-had; RTN=qwen2.5-7b-bpts-gptq-had-ao-mse; GH=qwen2.5-7b-bpts-gptq-had-ao-mse-gh
P=research/x5/results/l1_specplain_prompts

preflight --models "$OLD $RTN $GH"

for v in gh rtn; do
  f=$GH; [ $v = rtn ] && f=$RTN
  step "specplain $v" "specplain_$v.log" $L timeout 1800 build/carthage-bpts specplain "$M/$f.cbin" "$P.json" 128 3
  idle || busy; gate "specplain $v"
done

# timed rows from here: the host stays quiet
for r in 1 2 3; do
  case $r in 1) order="old gh rtn" ;; 2) order="rtn gh old" ;; 3) order="old gh rtn" ;; esac
  for v in $order; do
    f=$OLD; [ $v = gh ] && f=$GH; [ $v = rtn ] && f=$RTN
    step "bench $v run $r" "bench_${v}_$r.log" $L timeout 1200 build/carthage-bpts bench "$M/$f.cbin" "$P" 128
    idle || busy
  done
done

for v in gh rtn; do
  f=$GH; [ $v = rtn ] && f=$RTN
  step "ppl $v (583 chunks)" "ppl_$v.txt" $L timeout 7200 build/carthage-bpts ppl "$M/$f.cbin" \
    models/wikitext2-test.qwen25.i32 583
  idle || busy
done
stamp "queue 56 done (rc $st)"
