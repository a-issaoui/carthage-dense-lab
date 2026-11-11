#!/bin/bash
# N5 G208 Q0a (design research/n5/plans/2026-11-11_g208_stage1_design.md, Codex rounds 4 #4 and 5 #2): the baseline
# freeze. Equality steps run the pristine binary (base) and the measurement-only binary (meas, + ppllong) in turn,
# each step its own measuring-lock run (another session shares the GPU); the long-context fp16 windows run on meas.
#   q0a_queue.sh eq        specplain (served env) + session K3 / K0 at 10,240 LO 0 (digests, VRAM) + ppl 20 chunks
#   q0a_queue.sh dry       ppllong, 1 window (the preflight timing)
#   q0a_queue.sh long C A B  ppllong windows A..B (1-based lines) of corpus C (wt2 | src) at W 10,240
# Each step appends one stamp (time, git, load average, binary sha256) to $Q/queue.log.
cd "$(dirname "$0")/../../../../.." || exit 1
Q=research/n5/results/g208/q0a; M=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin
L="python3 tools/measuring_lock.py run --"
SERVED="CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"
LONG="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 CARTHAGE_GATE_DIGEST=1
  CARTHAGE_ROPE_TABLE=models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin"
stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-bpts-g208base build/carthage-bpts-g208meas | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> "$Q/queue.log"; }
step() { local name=$1 out=$2; shift 2; stamp "$name"; local t0=$SECONDS; "$@" > "$Q/$out" 2>&1; local r=$?
  echo "   rc=$r $((SECONDS - t0)) s $(tail -1 "$Q/$out" | cut -c1-160)" >> "$Q/queue.log"; return $r; }
case "$1" in
  eq)
    for b in base meas; do
      step "specplain $b" "specplain_$b.log" env $SERVED $L build/carthage-bpts-g208$b specplain $M \
        research/x5/results/l1_specplain_prompts.json 128 3
    done
    for k in 3 0; do for b in base meas; do
      step "session K$k $b" "session_k${k}_$b.log" env $LONG $L python3 $Q/q0a_session.py build/carthage-bpts-g208$b \
        $k 10240 $Q/session_k${k}_$b.json
    done; done
    for b in base meas; do
      step "ppl 20 $b" "ppl20_$b.log" env CARTHAGE_LO_CACHE_MB=0 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10 $L \
        build/carthage-bpts-g208$b ppl $M models/wikitext2-test.qwen25.i32 20
    done ;;
  dry)
    head -1 $Q/items/items_wt2_10240.txt > $Q/items/dry_wt2_1.txt
    step "ppllong dry" "ppllong_dry.jsonl" env $LONG $L build/carthage-bpts-g208meas ppllong $M \
      $Q/items/dry_wt2_1.txt 10240 512 ;;
  long)
    c=$2; a=$3; z=$4; part=$Q/items/part_${c}_${a}_$z.txt
    sed -n "${a},${z}p" $Q/items/items_${c}_10240.txt > "$part"
    stamp "ppllong $c $a-$z"; t0=$SECONDS
    env $LONG $L build/carthage-bpts-g208meas ppllong $M "$part" 10240 512 > $Q/ppllong_fp16_${c}_${a}_$z.jsonl \
      2> $Q/ppllong_fp16_${c}_${a}_$z.err; r=$?
    echo "   rc=$r $((SECONDS - t0)) s $(tail -1 $Q/ppllong_fp16_${c}_${a}_$z.err | cut -c1-160)" >> "$Q/queue.log"
    exit $r ;;
  *) echo "usage: $0 eq | dry | long C A B" >&2; exit 2 ;;
esac
