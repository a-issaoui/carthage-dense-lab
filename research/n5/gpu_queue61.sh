#!/bin/bash
# N5 queue 61 (2026-11-11): G221 confirmation, N = 32768 frozen from queue 60's exploratory sweep (FIXES G221 (6)).
#  1. specplain (speculative == plain, K 3, 128 tokens) at N 32768 on both sets: the bench prompts
#     (research/x5/results/l1_specplain_prompts, 11) and the 20 GSM8K train questions never used before
#     (research/n5/results/g221/confirm_gsm8k_train, 8-shot harness format). STOP on a failure.
#  2. timed, host quiet: 3 rotations x {bench, gsm} x {off (N 0), 32k}, bench K0..K3 (CARTHAGE_KMAX=3; G225: >= 3
#     rotations of short runs resolve ~0.3%), order alternated per rotation.
# Decision rule (frozen here, before any confirmation row; plan rounds 1 #7, 4 #2): G221 at N 32768 is accepted iff it is
# exact on both sets AND on EACH set the K3 tok/s ratio 32k / off has a 95% Welch-t lower bound > 1.0 (3 + 3 runs).
# Otherwise G221 closes with the feature off (no retry). Prediction [calc + queue 60]: bench prompts +0.3 to +0.9%,
# GSM8K +0.5 to +1.5% (its outputs are what the corpus covers best: C 99.35% at 32k).
# Invalidated by: a native source or build change (the stamps), the sidecar, the model.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q61; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3500  # E20
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10  # the served 7B config
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 61 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 61 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
C1=qwen2.5-7b-bpts-gptq-had-ao-mse-gh; F=$M/$C1.cbin
BENCH=research/x5/results/l1_specplain_prompts; GSM=research/n5/results/g221/confirm_gsm8k_train

preflight --models "$C1"
sha256sum -c --status <(awk '$2 == "'$C1'.draftvocab.bin" {print $1 "  '"$M"'/" $2}' research/n5/models.sha256) ||
  { stamp "queue 61 refused: the draft-vocabulary sidecar does not match its pin (rc 1)"; exit 1; }

for ps in bench gsm; do
  P=$BENCH; [ $ps = gsm ] && P=$GSM
  step "specplain N 32768 $ps" "specplain_$ps.log" $L env CARTHAGE_DRAFT_VOCAB_N=32768 timeout 2400 \
    build/carthage-bpts specplain "$F" "$P.json" 128 3
  idle || busy; gate "specplain $ps"
done

# timed rows from here: the host stays quiet
for r in 1 2 3; do
  case $r in 1) order="bench:0 bench:32768 gsm:32768 gsm:0" ;; 2) order="gsm:0 gsm:32768 bench:32768 bench:0" ;;
              3) order="bench:32768 bench:0 gsm:0 gsm:32768" ;; esac
  for x in $order; do
    ps=${x%%:*}; n=${x##*:}; P=$BENCH; [ $ps = gsm ] && P=$GSM
    step "bench $ps N $n run $r" "bench_${ps}_n${n}_$r.log" $L env CARTHAGE_DRAFT_VOCAB_N=$n CARTHAGE_KMAX=3 \
      timeout 1500 build/carthage-bpts bench "$F" "$P" 128
    idle || busy
  done
done
stamp "queue 61 done (rc $st)"
