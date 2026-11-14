#!/bin/bash
# N5 queue 60 (2026-11-11): G221 exploratory sweep - the truncated 7B draft head (plan research/n5/plans/
# 2026-11-10_g221_draft_head.md; the sidecar models/cbin/<C1>.draftvocab.bin, make_draftvocab 2, pinned).
#  1. specplain (speculative == plain, 11 prompts x 128, K 3) at N 16384 / 32768 / 65536. STOP on a failure.
#  2. timed, host quiet: the off path, old binary (build/carthage-bpts-g221old, the tree before G221) vs new, 2 runs
#     each interleaved (tolerance: new / old >= 0.99 on K3 tok/s).
#  3. timed: the exploratory sweep, 1 bench each in one rotation, off 32k 16k 64k (bench K1-K6 rows; the K3 row
#     decides), each with its peak device memory (nvidia-smi every 200 ms, in every row).
# Prediction [calc / measured inputs, FIXES G221 (4)]: off-path new / old 1.00 (+-1%); K3 tok/s vs off: 16k -2 to +1%,
# 32k -1 to +1%, 64k -1 to +0.5% (head 1.56 ms -> 0.18 / 0.36 / 0.72 ms per draft step, ~49% of passes are copy drafts
# that never run the head; tokens / pass -3.4 to -5% on chat-like prompts); peak VRAM vs off +30 / +60 / +120 MiB.
# N is chosen from step 3 only; the confirmation (3 + 3 fresh runs on the bench prompts and the 20 GSM8K train
# questions, research/n5/results/g221/confirm_ids.json) is its own queue with N frozen. Invalidated by: a native source
# or build change (the stamps), the sidecar, the model.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q60; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3500  # E20; the 64k row's predicted peak is ~3450 MiB (plan, Codex round 1 #11)
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10  # the served 7B config
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 60 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 60 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
C1=qwen2.5-7b-bpts-gptq-had-ao-mse-gh; F=$M/$C1.cbin; P=research/x5/results/l1_specplain_prompts
OLD=build/carthage-bpts-g221old
smi_start() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$R/$1.smi" 2>/dev/null & SMI=$!; }
smi_stop() {  # the step's peak device memory (every row samples, so the timing cost is the same in each)
  kill "$SMI" 2>/dev/null; wait "$SMI" 2>/dev/null
  echo "   peak device memory $(sort -n "$R/$1.smi" | tail -1) MiB" >> "$LOG"
}

preflight --models "$C1"
[ -x "$OLD" ] || { stamp "queue 60 refused: $OLD missing (rc 1)"; exit 1; }
sha256sum -c --status <(awk '$2 == "'$C1'.draftvocab.bin" {print $1 "  '"$M"'/" $2}' research/n5/models.sha256) ||
  { stamp "queue 60 refused: the draft-vocabulary sidecar does not match its pin (rc 1)"; exit 1; }

for n in 16384 32768 65536; do
  step "specplain N $n" "specplain_$n.log" $L env CARTHAGE_DRAFT_VOCAB_N=$n timeout 1800 build/carthage-bpts specplain \
    "$F" "$P.json" 128 3
  idle || busy; gate "specplain N $n"
done

# timed rows from here: the host stays quiet
for r in 1 2; do
  case $r in 1) order="old new" ;; 2) order="new old" ;; esac
  for v in $order; do
    exe=build/carthage-bpts; [ $v = old ] && exe=$OLD
    step "bench off-path $v run $r" "bench_off_${v}_$r.log" $L env CARTHAGE_DRAFT_VOCAB_N=0 timeout 1200 "$exe" bench \
      "$F" "$P" 128
    idle || busy
  done
done

for n in 0 32768 16384 65536; do
  smi_start "bench_n$n"
  step "bench N $n" "bench_n$n.log" $L env CARTHAGE_DRAFT_VOCAB_N=$n timeout 1200 build/carthage-bpts bench "$F" "$P" 128
  smi_stop "bench_n$n"
  idle || busy
done
stamp "queue 60 done (rc $st)"
