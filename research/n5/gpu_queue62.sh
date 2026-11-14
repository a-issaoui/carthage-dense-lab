#!/bin/bash
# N5 queue 62 (2026-11-11): G213 b1's trace (its +0.2% vs +3.4-4.5% model miss) and G228's CUDA 13.3 toolchain A/B,
# folded into one run. The 13.3 build is a scratch worktree at HEAD (make CUDA_PATH=/usr/local/cuda-13.3; its
# carthage-native / carthage-bpts copied to build/*-cuda133); /usr/local/cuda stays 13.2.
#  1. cross-build exactness, 7B: greedy tokens of the 11 bench prompts x 32, K3 and K0, from each tree's own library
#     (research/n5/results/g228/xbuild_tokens.py): identical. STOP on a difference.
#  2. cross-build exactness, dense (qwen2.5-1.5b-m0 / 3b-m0 / the served 0.6B): detgen tokens (4 users x 128) and
#     llscore (wikitext2-test-32x128) byte-identical between the two binaries. STOP on a difference.
#  3. the 13.3 tree's GEMV instantiations vs the CPU reference (its tests/test_gemv_nc_exact.py). STOP on a failure.
#  4. b1 trace: nsys (cuda, nvtx) of bench 32 tokens, K0..K3, b1 on (CARTHAGE_STAGE_AHEAD=1) and off (=0), both EAGER.
#  5. timed, host quiet: the 7B 13.2 vs 13.3, 5 interleaved pairs, bench 64 tokens, K0..K3, b1 off (the served path).
#  6. timed: the dense A/B through tools/tier1.py research/n5/tier1/g228-dense.json (5 reps, 3 models).
# Predictions: [estimate] 13.3 / 13.2 within +-2% on every model, exact; [calc] b1's trace shows how much of the
# ~61.5 us per hand-off the plan budgeted is GPU idle that b1 removes. Invalidated by: a native source or build change.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q62; mkdir -p "$R"; LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3500  # E20
export CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10  # the served 7B config
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 62 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 62 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
W=/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad/wt_cuda133
C1=qwen2.5-7b-bpts-gptq-had-ao-mse-gh; F=$M/$C1.cbin; P=research/x5/results/l1_specplain_prompts
D06=qwen3-0.6b-head-w4g256-v4wide13-gu128safe13; DENSE="qwen2.5-1.5b-m0 qwen2.5-3b-m0 $D06"
EAGER="CUDA_MODULE_LOADING=EAGER CUDA_MODULE_DATA_LOADING=EAGER"

preflight --models "$C1 qwen2.5-1.5b-m0 qwen2.5-3b-m0 $D06"
for b in build/carthage-native-cuda133 build/carthage-bpts-cuda133 "$W/build/libcarthage_bpts.so" "$W/build/test_gemv_ref"; do
  [ -e "$b" ] || { stamp "queue 62 refused: $b missing (rc 1)"; exit 1; }
done

# 1. the 7B across builds
# the step's file holds the engine's stderr too: the result is its '{"lib"' line; a still-valid result is not re-measured
have() { grep -q '^{"lib"' "$R/$1" 2>/dev/null; }
have xb_132.json || step "7B tokens 13.2" xb_132.json $L timeout 1800 python3 research/n5/results/g228/xbuild_tokens.py "$PWD" 32
have xb_133.json || step "7B tokens 13.3" xb_133.json $L timeout 1800 python3 research/n5/results/g228/xbuild_tokens.py "$W" 32
step "7B tokens identical" xb_cmp.log python3 -c "import json,sys; a,b=(json.loads(next(l for l in open(f) if \
l.startswith('{\"lib\"')))['tokens'] for f in sys.argv[1:]); print('identical' if a == b else 'DIFFER'); sys.exit(a != b)" \
  "$R/xb_132.json" "$R/xb_133.json"
idle || busy; gate "7B cross-build tokens"

# 2. dense across builds
for m in $DENSE; do
  for v in 132 133; do
    exe=build/carthage-native; [ $v = 133 ] && exe=build/carthage-native-cuda133
    step "detgen $m $v" "detgen_${m}_$v.log" $L timeout 900 "$exe" detgen "$M/$m.cbin" "$R/detgen_${m}_$v.txt" 128
    step "llscore $m $v" "llscore_${m}_$v.txt" $L timeout 900 "$exe" llscore "$M/$m.cbin" data/wikitext2-test-32x128.llscore \
      "$R/llscore_${m}_$v.out"
  done
  step "dense identical $m" "dense_cmp_$m.log" bash -c "cmp '$R/detgen_${m}_132.txt' '$R/detgen_${m}_133.txt' && \
cmp '$R/llscore_${m}_132.out' '$R/llscore_${m}_133.out' && echo identical"
  idle || busy; gate "dense cross-build $m"
done

# 3. the 13.3 GEMV instantiations vs the CPU reference
step "13.3 GEMV exact" gemv_exact_133.log $L bash -c "cd '$W' && timeout 3000 python3 -m pytest -q tests/test_gemv_nc_exact.py"
idle || busy; gate "13.3 GEMV exact"

# 4. b1's trace (accuracy-free; the profiler)
for sa in 1 0; do
  step "nsys b1 sa=$sa" "nsys_b1_$sa.log" $L env $EAGER CARTHAGE_STAGE_AHEAD=$sa CARTHAGE_KMAX=3 timeout 1500 nsys profile \
    --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite true -o "$R/b1_sa$sa" build/carthage-bpts bench "$F" "$P" 32
  idle || busy
done

# 5. timed from here, host quiet: the 7B, 13.2 vs 13.3
for r in 1 2 3 4 5; do
  case $r in 1|3|5) order="132 133" ;; *) order="133 132" ;; esac
  for v in $order; do
    exe=build/carthage-bpts; [ $v = 133 ] && exe=build/carthage-bpts-cuda133
    step "7B bench $v run $r" "bench7b_${v}_$r.log" $L env CARTHAGE_KMAX=3 timeout 1500 "$exe" bench "$F" "$P" 64
    idle || busy
  done
done

# 6. the dense A/B
step "dense A/B (tier1 g228-dense)" dense_ab.log $L timeout 5400 python3 tools/tier1.py research/n5/tier1/g228-dense.json
idle || busy
stamp "queue 62 done (rc $st)"
