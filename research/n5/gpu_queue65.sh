#!/bin/bash
# N5 queue 65 (2026-11-12): the KV8V family-A gates on the G285 binary (CARTHAGE_BPTS_ATTN auto = family A on the
# GTX 1650), and G266's sequential GSM8K. Q6 (queue 63) selected A, whose tokens differ from B's at every Q6 length,
# so B's Q5 / Q7 evidence does not transfer (q63 README, post-queue step 1 "If A"). Accuracy and capacity only: no
# timed row (the host need not be quiet; CPU work may run beside it). Plan: research/n5/results/g208/q65/README.md.
#  0. CPU: the verdict and pooled-gate unit tests. STOP on a failure.
#  1. fail-fast GPU: the fp16 guard (the fp16 path is unchanged by G285: a fresh fp16 run at 3,952 / 8,048 / 9,900 must reproduce
#     queue 63's Q6 tokens, so q63's fp16 references stay valid on this binary), specplain KV8V auto at the served
#     config (exactness + NaN), auto resolves to family A. STOP on a failure.
#  2. Q5 at 13,696 through auto (A): 3 cold starts + nsys memory, the verdict and the certificate (bound to this
#     binary). STOP if it misses (explain the model). Then K3 == K0 at the cap, 3 rounds. STOP on a mismatch.
#  3. Q7: the long NLL at W 12,288 (wt2 + src) vs q63's fp16 oracle, the 583 ppl chunks vs q63's fp16, each through
#     auto (asserted A); a failed gate is recorded, the queue goes on to GSM8K (every row is information).
#  4. GSM8K, sequential (G266; Pocock 2 looks, 97.06% per look, margin -2 points): look 1 = set D (619) vs q63's fp16
#     D run; PASS / FAIL stop, CONTINUE runs set C (500) fp16 + KV8V-A, then look 2 (final) on C + D pooled.
# Budget [estimate from q63's stamps]: 0-2 ~35 min, 3 ~95 min, look 1 ~115 min (~4.1 h), set C ~190 min (~7.3 h).
# Reason for > 3 h: it decides the 7B's served default (KV8V TTFT -43%, G284), and the GPU is otherwise idle while the
# Claude Code backend is written (CPU). A stored result is reused while its fingerprint matches (q63's rules).
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q65; mkdir -p "$R"/q5 "$R"/q6 "$R"/q7
LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3600
export Q63_SHA_CACHE=$R/sha_cache.json
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 65 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 65 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
H=research/n5/results/g208/q63; Q63=$PWD/research/n5/results/q63
V="python3 $H/q63_verdict.py"; S="python3 $H/q63_session.py"
C1=qwen2.5-7b-bpts-gptq-had-ao-mse-gh; F=$M/$C1.cbin; BIN=build/carthage-bpts
B7="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"
SERVED="CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"
KV="CARTHAGE_BPTS_KV=kv8v"  # CARTHAGE_BPTS_ATTN unset = auto (= A on this GPU since G285)
ROPE10=$M/$C1.rope10240.bin; ROPE=$Q63/rope13696.bin; CAP=13696
rope() { if [ "$1" -gt 10240 ]; then echo "CARTHAGE_ROPE_TABLE=$ROPE"; else echo "CARTHAGE_ROPE_TABLE=$ROPE10"; fi; }
NOTE() { echo "   $*" >> "$LOG"; }
run_s() {  # as queue 63's: one q63_session.py run into $R/FILE, skipped while its stored fingerprint matches
  local name=$1 f=$2 to=$3 e=$4
  shift 4
  env $e $V have "$R/$f" "$BIN" "$@" > /dev/null 2>&1 && { ql_rc=0; return 0; }
  step "$name" "${f%.json}.log" $L env $e timeout "$to" $S "$BIN" "$1" "$2" "$R/$f" "${@:3}"
  idle || busy
}
unset CARTHAGE_BPTS_ATTN CARTHAGE_BPTS_KV CARTHAGE_TEST_AUTO_GPU  # the arms set their own (q64 r1 #2's lesson)

preflight --models "$C1"
SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
echo "$SHA" > "$R/bin.sha256"
stamp "queue 65 start: $BIN=${SHA:0:12}"
[ -s "$ROPE" ] || { stamp "queue 65 stopped: no 13,696-row RoPE sidecar at $ROPE (rc 1)"; exit 1; }

# 0. CPU, fail fast
step "q65 unit tests" unit.log timeout 600 python3 -m pytest -q -p no:cacheprovider tests/test_q63_verdict.py \
  tests/test_gsm8k_pooled.py
gate "unit tests"

# 1. fail-fast GPU
run_s "fp16 guard 3,952 / 8,048 / 9,900 K3" fp16_guard.json 900 "$B7 $(rope 10240)" 3 10240 --sample-ms 100 3952:128 8048:128 9900:128
gate "fp16 guard run"
step "fp16 guard == q63 Q6 fp16 tokens" fp16_guard_same.log $V same-tokens "$R/fp16_guard.json" \
  "$Q63/q6/q6_fp16_k3_r1.json" 3952:128 8048:128 9900:128
gate "the fp16 path changed: q63's fp16 references are not valid on this binary"
step "specplain KV8V auto (served LO 240)" specplain_kv8v.log $L env $SERVED $KV timeout 900 "$BIN" specplain "$F" \
  research/x5/results/l1_specplain_prompts.json 128 3
idle || busy; gate "specplain KV8V"
step "specplain family" specplain_family.log $V family A "$R/specplain_kv8v.log"; gate "auto resolves to family A"

# 2. Q5 at the cap through auto (A), then K3 == K0 there
P=$((CAP - 200)); E="$B7 $KV $(rope $CAP)"
for i in 1 2 3; do
  run_s "Q5 $CAP cold start $i" "q5/s_${CAP}_$i.json" 1800 "$E" 3 $CAP $P:184 $P:184 $P:184
  gate "Q5 cold start $i"
done
step "Q5 $CAP nsys memory" "q5/n_$CAP.log" $L env $E timeout 2400 nsys profile --trace=cuda --cuda-memory-usage=true \
  --sample=none --cpuctxsw=none --force-overwrite true -o "$R/q5/n_$CAP" $S "$BIN" 3 $CAP "$R/q5/n_$CAP.json" $P:184
idle || busy; gate "Q5 nsys run"
step "Q5 $CAP nsys export" "q5/n_${CAP}_export.log" nsys export --type sqlite --force-overwrite true \
  -o "$R/q5/n_$CAP.sqlite" "$R/q5/n_$CAP.nsys-rep"
gate "Q5 nsys export"
step "Q5 $CAP nsys growth" "q5/n_${CAP}_mem.json" $V nsysmem "$R/q5/n_$CAP.sqlite" "$R/q5/n_$CAP.json"
gate "Q5 nsys growth"
step "Q5 $CAP verdict" "q5/v_$CAP.log" $V capacity "$R/q5/v_$CAP.json" $CAP "$R"/q5/s_${CAP}_{1,2,3}.json \
  --nsys "$R/q5/n_${CAP}_mem.json" --family A
gate "Q5 at $CAP with family A (a miss is a model bug: explain it)"
step "Q5 certification file (cap $CAP)" q5/cert.log $V cert "$R/q5/cert.json" "$R/q5/v_$CAP.json"
gate "Q5 certificate"
for r in 1 2 3; do
  for k in 3 0; do
    run_s "cap $CAP auto K$k round $r" "q6/cap_k${k}_r$r.json" 1800 "$B7 $KV $(rope $CAP)" $k $CAP --sample-ms 100 \
      $((CAP - 144)):128
    gate "cap row K$k round $r"
  done
  step "cap K3 == K0 round $r" "q6/cap_exact_$r.log" $V same-tokens "$R/q6/cap_k3_r$r.json" "$R/q6/cap_k0_r$r.json" \
    $((CAP - 144)):128
  gate "K3 == K0 at the cap"
done
for x in "$R"/q6/cap_k[03]_r[123].json; do  # G293: the session record keeps the engine's stderr as a JSON string
  python3 -c 'import json, sys; sys.stdout.write(json.load(open(sys.argv[1]))["stderr"])' "$x" > "${x%.json}.err"
done
step "cap family" q6/cap_family.log $V family A "$R"/q6/cap_k[03]_r[123].err; gate "the cap rows ran family A"

# 3. Q7 vs queue 63's fp16 references (valid: step 1's guard)
pl() {  # as queue 63's: TAG ITEMS W SCORE TIMEOUT ENV...
  local tag=$1 items=$2 w=$3 sc=$4 to=$5 r want; shift 5
  want=$(env "$@" $V fp "$BIN" ppllong "$F" "$items" "$w" "$sc") && [ -n "$want" ] ||
    { stamp "queue 65 stopped: no fingerprint for ppllong $tag (rc 1)"; exit 1; }
  if [ "$(cat "$R/q7/$tag.fp" 2> /dev/null)" = "$want" ] && [ "$(cat "$R/q7/$tag.rc" 2> /dev/null)" = 0 ]; then
    ql_rc=0; return 0
  fi
  stamp "ppllong $tag"
  $L env "$@" timeout "$to" "$BIN" ppllong "$F" "$items" "$w" "$sc" > "$R/q7/$tag.jsonl" 2> "$R/q7/$tag.err"
  r=$?; ql_rc=$r; [ $r -eq 0 ] || st=1
  echo "$r" > "$R/q7/$tag.rc"; echo "$want" > "$R/q7/$tag.fp"
  echo "   rc=$r $(tail -1 "$R/q7/$tag.err" | cut -c1-200)" >> "$LOG"
  idle || busy
}
I12=research/n5/results/g208/q0a/items; W=12288
for c in wt2 src; do
  pl "kv8vA_w${W}_$c" "$I12/items_${c}_$W.txt" $W 512 3600 $B7 $KV "$(rope $W)"
done
step "Q7 long family" q7/long_family.log $V family A "$R"/q7/kv8vA_w${W}_{wt2,src}.err; gate "long rows ran family A"
step "Q7 long record" q7/rec_long.log $V record "$R/q7/kv8vA_w$W.json" kv8vA_w$W $W 512 \
  "wt2=$I12/items_wt2_$W.txt:$R/q7/kv8vA_w${W}_wt2.jsonl" "src=$I12/items_src_$W.txt:$R/q7/kv8vA_w${W}_src.jsonl"
step "Q7 long NLL gate (W $W, +0.05 nats)" q7/long_gate.log $V delta "$R/q7/long_gate.json" "$Q63/q7/fp16_w12288.json" \
  "$R/q7/kv8vA_w$W.json" --max-nats 0.05
P5=$Q63/items/ppl512_wt2.txt
pl kv8vA_ppl512 "$P5" 512 256 9000 $B7 $KV
step "Q7 ppl family" q7/ppl_family.log $V family A "$R/q7/kv8vA_ppl512.err"; gate "ppl rows ran family A"
step "Q7 ppl record" q7/rec_ppl.log $V record "$R/q7/kv8vA_ppl512.json" kv8vA_ppl512 512 256 \
  "wt2_583=$P5:$R/q7/kv8vA_ppl512.jsonl"
step "Q7 ppl gate (ratio <= 1.002)" q7/ppl_gate.log $V delta "$R/q7/ppl_gate.json" "$Q63/q7/fp16_ppl512.json" \
  "$R/q7/kv8vA_ppl512.json" --max-ppl-ratio 1.002

# 4. GSM8K, sequential (G266)
GR=reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k
FD=$GR/g208q63_fp16_dce12a91f3bf4c91  # q63's fp16 D run at LO 0 (valid: step 1's guard)
hgsm() { python3 -c "import json,sys; sys.exit(json.load(open(sys.argv[1])).get('rc') != 0)" "$GR/$1/run.json" 2> /dev/null; }
gsm() {  # SET TAG ENV_JSON: one run.py GSM8K run at LO 0 (it takes the lock itself), kept while its run.json says rc 0
  local s=$1 tag=$2 envj=$3
  hgsm "$tag" && { ql_rc=0; return 0; }
  step "GSM8K $s $tag" "q7/gsm8k_$tag.log" bash -c 'cd bench/baselines && exec python3 run.py \
    carthage-bpts-q25-7b qwen2.5-7b "gsm8k:../../reports/baselines/gsm8k_$1_ids.json" "$2" \
    "{\"timeout_s\": 12600, \"env\": $3}" 1' _ "$s" "$tag" "$envj"
  idle || busy
}
KJ='{"CARTHAGE_LO_CACHE_MB": 0, "CARTHAGE_BPTS_KV": "kv8v"}'; FJ='{"CARTHAGE_LO_CACHE_MB": 0}'
tagfp() {  # SET ARM: the first 16 hex of the run's fingerprint; a failed or short fingerprint stops the queue
  local f
  f=$($V fp "$BIN" gsm8k "$F" "reports/baselines/gsm8k_$1_ids.json" lo0 "$2") && [[ "$f" =~ ^[0-9a-f]{16,}$ ]] ||
    { stamp "queue 65 stopped: no GSM8K fingerprint for $1 $2 (rc 1)"; exit 1; }
  echo "${f:0:16}"
}
TKD=g208q65_kv8vA_D_$(tagfp D kv8v) || exit 1
gsm D "$TKD" "$KJ"; gate "GSM8K D run"
step "GSM8K D family" q7/gsm8k_D_family.log $V family A "$GR/$TKD/driver.log"; gate "GSM8K D ran family A"
stamp "GSM8K look 1 (D, interim)"
python3 bench/baselines/gsm8k.py pooled "$R/q7/gsm8k_look1.json" --look interim --lower -2 "D:$FD:$GR/$TKD" \
  >> "$LOG" 2>&1
L1=$?
if [ $L1 -eq 3 ]; then
  TFC=g208q65_fp16_C_$(tagfp C fp16) || exit 1
  TKC=g208q65_kv8vA_C_$(tagfp C kv8v) || exit 1
  gsm C "$TFC" "$FJ"; gate "GSM8K C fp16 run"
  gsm C "$TKC" "$KJ"; gate "GSM8K C KV8V run"
  step "GSM8K C family" q7/gsm8k_C_family.log $V family A "$GR/$TKC/driver.log"; gate "GSM8K C ran family A"
  stamp "GSM8K look 2 (C + D, final)"
  python3 bench/baselines/gsm8k.py pooled "$R/q7/gsm8k_look2.json" --look final --lower -2 "D:$FD:$GR/$TKD" \
    "C:$GR/$TFC:$GR/$TKC" >> "$LOG" 2>&1
  L2=$?
  [ $L2 -eq 0 ] || st=1
  G="look 2 rc $L2"
else
  [ $L1 -eq 0 ] || st=1
  G="look 1 rc $L1"
fi
stamp "queue 65 done (rc $st): cap $CAP family A, GSM8K $G"
exit "$st"
