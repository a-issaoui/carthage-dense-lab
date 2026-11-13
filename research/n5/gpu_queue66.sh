#!/bin/bash
# N5 queue 66 (2026-11-13): the gates that decide whether the 7B's fp16 prefill attention default flips from pa1 to pa2
# (FIXES G274; capability 3abd559, knob CARTHAGE_BPTS_PREFILL_ATTN, default pa1). Spec: the "Gates" and "Plan review"
# sections of research/n5/plans/2026-11-13_g274_fp16_prefill_pa2.md. Plan, reuse, budget, decision table and the
# preflight dry runs: research/n5/results/g274/q66/README.md. Sequential gates, cheapest fail-fast first; every gate
# that decides "no flip" stops the queue (nothing after it can change the decision).
#  0. CPU: the verdict unit tests (q66, q63, the pooled GSM8K gate). STOP on a failure.
#  1. the fp16 guard on the default path (knob unset = pa1): 3,952 / 8,048 / 9,900 : 128 at K3 / max_len 10,240 must
#     reproduce q63's Q6 fp16 r1 tokens (all three requests, G292) and name pa1, so q63's fp16 baselines (long NLL,
#     ppl512, GSM8K D) and q65's fp16 GSM8K C stay valid on this binary; the NLL side too: the first 8 ppl512 windows
#     and the first W 12,288 wt2 window must equal q63's fp16 NLLs byte for byte. STOP on a failure.
#  2. pa2: a short session's startup line names pa2. STOP on a failure.
#  3. K3 == K0 under pa2 at fp16's cap 10,240 (10,096 : 128), 3 rounds; K3 equal across rounds; all six rows pa2. STOP.
#  4. TIMED (host quiet, load average in every stamp and record): the interleaved TTFT A/B pa1 vs pa2, 5 rounds,
#     each one session serving 3,952 / 8,048 / 9,900 : 128. Flip rule: ratio of median TTFTs <= 0.85 at 3,952 and the paired
#     95% upper bound < 1.0 at every length. STOP on a miss (no flip) or an inexact row.
#  5. quality vs q63's fp16 (pa1) references: long NLL W 12,288 (wt2 + src), +0.05 nats; ppl512 (583 windows), ratio
#     <= 1.002. STOP on a miss (no flip).
#  6. GSM8K, sequential (G266: margin -2.0, Pocock 2 looks, 97.06% per look), candidate arms only: look 1 = set D pa2 vs
#     q63's fp16 D; CONTINUE -> set C pa2, look 2 (final) on C + D vs q63's D and q65's fp16 C.
# Budget [estimate from q63 / q65 stamps]: 0-3 ~15 min, 4 ~30 min, 5 ~95 min, D ~115 min (look 1 ~4.3 h),
# C ~100 min (look 2 ~5.9 h).
# Reason for > 3 h: it decides the 7B's served prefill attention (TTFT x0.73 at 3,952 [measured, g274/ttft_ab]).
# A stored result is reused while its fingerprint matches (q63's rules); a disturbed timed row is re-measured.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q66; mkdir -p "$R"/ab "$R"/q6 "$R"/q7 "$R"/items
LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3600
export Q63_SHA_CACHE=$R/sha_cache.json
. research/n5/queue_lib.sh
NOTE() { echo "   $*" >> "$LOG"; }
busy() { st=1; stamp "queue 66 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 66 stopped: $1 (rc 1)"; exit 1; }; }
H=research/n5/results/g208/q63; Q63=$PWD/research/n5/results/q63
V="python3 $H/q63_verdict.py"; S="python3 $H/q63_session.py"; A="python3 research/n5/results/g274/q66/q66_verdict.py"
C1=qwen2.5-7b-bpts-gptq-had-ao-mse-gh; F=$M/$C1.cbin; BIN=build/carthage-bpts
B7="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"  # Q0a's LO 0 config
PA2="CARTHAGE_BPTS_PREFILL_ATTN=pa2"
ROPE10=$M/$C1.rope10240.bin; ROPE=$Q63/rope13696.bin; CAP=10240  # fp16's session cap (q63 README line 90)
rope() { if [ "$1" -gt 10240 ]; then echo "CARTHAGE_ROPE_TABLE=$ROPE"; else echo "CARTHAGE_ROPE_TABLE=$ROPE10"; fi; }
REF=$Q63/q6/q6_fp16_k3_r1.json; REQ="3952:128 8048:128 9900:128"  # q63's fp16 reference and its three requests
run_s() {  # as queue 65's: one q63_session.py run into $R/FILE, skipped while its stored fingerprint matches
  local name=$1 f=$2 to=$3 e=$4
  shift 4
  env $e $V have "$R/$f" "$BIN" "$@" > /dev/null 2>&1 && [ ! -e "$R/$f.disturbed" ] && { ql_rc=0; return 0; }
  rm -f "$R/$f"  # stale or disturbed: re-measured
  step "$name" "${f%.json}.log" $L env $e timeout "$to" $S "$BIN" "$1" "$2" "$R/$f" "${@:3}"
  idle || busy
}
fpok() {  # VALUE WHAT: a fingerprint is the whole sha256 hexdigest q63_session.fingerprint prints, or the queue stops
  [[ "$1" =~ ^[0-9a-f]{64}$ ]] || { stamp "queue 66 stopped: bad fingerprint for $2: '${1:0:80}' (rc 1)"; exit 1; }
}
pl() {  # as queue 65's: TAG ITEMS W SCORE TIMEOUT ENV...
  local tag=$1 items=$2 w=$3 sc=$4 to=$5 r want; shift 5
  want=$(env "$@" $V fp "$BIN" ppllong "$F" "$items" "$w" "$sc" 2> /dev/null) ||
    { stamp "queue 66 stopped: the fingerprint tool failed for ppllong $tag (rc 1)"; exit 1; }
  fpok "$want" "ppllong $tag"  # Codex q66 r1 #2: checked before the cache lookup (rc 0 + "ERROR" stops too)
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
I12=research/n5/results/g208/q0a/items; W=12288  # q63's fp16 oracle window: it fits in ppllong (q63 README DR6)
P5=$Q63/items/ppl512_wt2.txt
quiet() {  # as queue 63's: a timed row waits for a quiet host, twice; still loaded: marked, its verdict fails
  rm -f "$R/$1.disturbed"; settle || settle || touch "$R/$1.disturbed"
}
# Codex q66 r1 #1 / r3 #2: the host is also checked DURING each timed row, per second. The load average cannot: the
# row's own engine threads are in it. A sampler (a child of this shell) records /proc/stat's busy jiffies and the CPU of
# this shell's process tree every second; foreign = busy - own. The row is marked disturbed when the 10 s baseline
# before it is not idle (>= 1 foreign core) or any 2 s window inside it reaches baseline + 1 (q66_verdict.py burst).
trow() {  # FILE NAME RUN_S-ARGS...: one timed row, sampled from 10 s before it to 2 s after it
  local f=$1 name=$2 sp t0 t1 rc; shift 2
  rm -f "$R/$f.cpu.stop"
  $A sample "$R/$f.cpu" "$$" "$R/$f.cpu.stop" &
  sp=$!
  sleep 10; t0=$(date +%s.%N)
  run_s "$name" "$f" "$@"
  rc=$ql_rc; t1=$(date +%s.%N)
  sleep 2; touch "$R/$f.cpu.stop"; wait "$sp"  # the sampler polls its stop file each second
  NOTE "row $f: load $(cut -d' ' -f1-3 /proc/loadavg)"
  $A burst "$R/$f.cpu" "$t0" "$t1" >> "$LOG" 2>&1 || touch "$R/$f.disturbed"
  ql_rc=$rc
}
unset CARTHAGE_BPTS_PREFILL_ATTN CARTHAGE_BPTS_ATTN CARTHAGE_BPTS_KV CARTHAGE_TEST_AUTO_GPU  # each arm sets its own

preflight --models "$C1"
SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
echo "$SHA" > "$R/bin.sha256"
stamp "queue 66 start: $BIN=${SHA:0:12}"
GR=reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k
FD=$GR/g208q63_fp16_dce12a91f3bf4c91    # q63's fp16 D run at LO 0 (valid: step 1's guard)
FC=$GR/g208q65_fp16_C_56e5ead33316a442  # q65's fp16 C run at LO 0 (valid: step 1's guard)
readonly REF FD FC GR  # Codex r2 #1: a reused reference path can never be overwritten by a later step
hgsm() { python3 -c "import json,sys; sys.exit(json.load(open(sys.argv[1])).get('rc') != 0)" "$1/run.json" 2> /dev/null; }
for x in "$REF" "$ROPE" "$ROPE10" "$Q63/q7/fp16_w12288.json" "$Q63/q7/fp16_ppl512.json" "$Q63/items/ppl512_wt2.txt"; do
  [ -s "$x" ] || { stamp "queue 66 stopped: a reused reference is missing: $x (rc 1)"; exit 1; }
done
if ! hgsm "$FD" || ! hgsm "$FC"; then
  stamp "queue 66 stopped: a reused fp16 GSM8K run is missing or not rc 0 (rc 1)"; exit 1
fi

# 0. CPU, fail fast
step "q66 unit tests" unit.log timeout 600 python3 -m pytest -q -p no:cacheprovider tests/test_q66_verdict.py \
  tests/test_q63_verdict.py tests/test_gsm8k_pooled.py
gate "unit tests"

# 1. the fp16 guard on the default path (knob unset)
run_s "fp16 guard (default pa1) 3,952 / 8,048 / 9,900 K3" fp16_guard.json 900 "$B7 $(rope 10240)" 3 $CAP \
  --sample-ms 100 $REQ
gate "fp16 guard run"
step "fp16 guard == q63 Q6 fp16 tokens" fp16_guard_same.log $V same-tokens "$R/fp16_guard.json" "$REF" $REQ
gate "the pa1 path changed: q63's / q65's fp16 references are not valid on this binary"
step "fp16 guard attention" fp16_guard_attn.log $A attn pa1 "$R/fp16_guard.json"; gate "the default is not pa1"
# the NLL side (the session guard proves tokens, not NLLs): the first 8 ppl512 windows and the first W 12,288 wt2 window
# on the default path must equal q63's fp16 references byte for byte (dry run: both pass on this binary, README)
head -8 "$P5" > "$R/items/guard_ppl8.txt"; head -1 "$I12/items_wt2_$W.txt" > "$R/items/guard_w${W}_wt2.txt"
pl guard_ppl8 "$R/items/guard_ppl8.txt" 512 256 600 $B7; gate "ppllong guard ppl8"
step "NLL guard ppl8 == q63 fp16_ppl512" q7/guard_ppl8_same.log $A same-nll "$R/q7/guard_ppl8.jsonl" \
  "$Q63/q7/fp16_ppl512.jsonl" 8
gate "the pa1 NLLs changed: q63's fp16 ppl512 reference is not valid on this binary"
pl guard_w$W "$R/items/guard_w${W}_wt2.txt" $W 512 600 $B7 "$(rope $W)"; gate "ppllong guard W $W"
step "NLL guard W $W == q63 fp16_w12288 wt2" q7/guard_w${W}_same.log $A same-nll "$R/q7/guard_w$W.jsonl" \
  "$Q63/q7/fp16_w12288_wt2.jsonl" 1
gate "the pa1 NLLs changed: q63's fp16 W $W reference is not valid on this binary"
step "NLL guard attention" q7/guard_attn.log $A attn pa1 "$R/q7/guard_ppl8.err" "$R/q7/guard_w$W.err"
gate "the NLL guard rows did not run pa1"

# 2. pa2 is effective
run_s "pa2 startup line" pa2_startup.json 300 "$B7 $(rope 10240) $PA2" 3 $CAP --sample-ms 100 512:16
gate "pa2 startup run"
step "pa2 startup attention" pa2_startup_attn.log $A attn pa2 "$R/pa2_startup.json"; gate "pa2 is not effective"

# 3. K3 == K0 under pa2 at fp16's cap (the last rows, as queue 65's), deterministic across rounds
P=$((CAP - 144))
for r in 1 2 3; do
  for k in 3 0; do
    run_s "cap pa2 K$k round $r" "q6/cap_k${k}_r$r.json" 1800 "$B7 $(rope $CAP) $PA2" $k $CAP --sample-ms 100 $P:128
    gate "cap row K$k round $r"
  done
  step "cap K3 == K0 round $r" "q6/cap_exact_$r.log" $V same-tokens "$R/q6/cap_k3_r$r.json" "$R/q6/cap_k0_r$r.json" \
    $P:128
  gate "K3 == K0 under pa2 at the cap"
  [ $r = 1 ] && continue
  step "cap K3 round $r == round 1" "q6/cap_det_$r.log" $V same-tokens "$R/q6/cap_k3_r1.json" "$R/q6/cap_k3_r$r.json" \
    $P:128
  gate "pa2 is not deterministic across processes"
done
step "cap attention" q6/cap_attn.log $A attn pa2 "$R"/q6/cap_k[03]_r[123].json; gate "the cap rows ran pa2"

# 4. TIMED from here to its verdict, host quiet (G40: the load average is in every stamp and session record)
stamp "queue 66 timed block (TTFT A/B): keep the host quiet"
for r in 1 2 3 4 5; do
  case $r in 1|3|5) order="pa1 pa2" ;; *) order="pa2 pa1" ;; esac
  for a in $order; do
    f=ab/${a}_r$r.json
    env $B7 "$(rope 10240)" CARTHAGE_BPTS_PREFILL_ATTN=$a $V have "$R/$f" "$BIN" 3 $CAP --sample-ms 100 $REQ \
      > /dev/null 2>&1 && [ ! -e "$R/$f.disturbed" ] && continue
    rm -f "$R/$f"  # stale or disturbed: re-measured (before quiet(), so run_s cannot keep it)
    quiet "$f"
    trow "$f" "TTFT A/B $a round $r" 1800 "$B7 $(rope 10240) CARTHAGE_BPTS_PREFILL_ATTN=$a" 3 $CAP --sample-ms 100 $REQ
    gate "TTFT A/B row $a round $r"
  done
done
step "TTFT A/B verdict (flip rule)" ab/verdict.log $A ttft "$R/ab" "$R/ab/verdict.json" "$REF"
gate "the TTFT flip rule (ab/verdict.json: a miss = pa1 stays; disturbed = rerun quiet; inexact = explain)"

# 5. quality vs q63's fp16 (pa1) references (valid: step 1's guards); the CPU may run reviews from here
for c in wt2 src; do
  pl "pa2_w${W}_$c" "$I12/items_${c}_$W.txt" $W 512 3600 $B7 $PA2 "$(rope $W)"
  gate "ppllong pa2 W $W $c"
done
step "Q7 long attention" q7/long_attn.log $A attn pa2 "$R"/q7/pa2_w${W}_{wt2,src}.err; gate "long rows ran pa2"
step "Q7 long record" q7/rec_long.log $V record "$R/q7/pa2_w$W.json" pa2_w$W $W 512 \
  "wt2=$I12/items_wt2_$W.txt:$R/q7/pa2_w${W}_wt2.jsonl" "src=$I12/items_src_$W.txt:$R/q7/pa2_w${W}_src.jsonl"
gate "long record"
step "Q7 long NLL gate (W $W, +0.05 nats)" q7/long_gate.log $V delta "$R/q7/long_gate.json" "$Q63/q7/fp16_w12288.json" \
  "$R/q7/pa2_w$W.json" --max-nats 0.05
gate "the long NLL gate (pa1 stays)"
pl pa2_ppl512 "$P5" 512 256 9000 $B7 $PA2; gate "ppllong pa2 ppl512"
step "Q7 ppl attention" q7/ppl_attn.log $A attn pa2 "$R/q7/pa2_ppl512.err"; gate "ppl rows ran pa2"
step "Q7 ppl record" q7/rec_ppl.log $V record "$R/q7/pa2_ppl512.json" pa2_ppl512 512 256 \
  "wt2_583=$P5:$R/q7/pa2_ppl512.jsonl"
gate "ppl record"
step "Q7 ppl gate (ratio <= 1.002)" q7/ppl_gate.log $V delta "$R/q7/ppl_gate.json" "$Q63/q7/fp16_ppl512.json" \
  "$R/q7/pa2_ppl512.json" --max-ppl-ratio 1.002
gate "the ppl gate (pa1 stays)"

# 6. GSM8K, sequential (G266), the candidate arms only
gsm() {  # SET TAG ENV_JSON: one run.py GSM8K run at LO 0 (it takes the lock itself), kept while its run.json says rc 0
  local s=$1 tag=$2 envj=$3
  hgsm "$GR/$tag" && { ql_rc=0; return 0; }
  step "GSM8K $s $tag" "q7/gsm8k_$tag.log" bash -c 'cd bench/baselines && exec python3 run.py \
    carthage-bpts-q25-7b qwen2.5-7b "gsm8k:../../reports/baselines/gsm8k_$1_ids.json" "$2" \
    "{\"timeout_s\": 12600, \"env\": $3}" 1' _ "$s" "$tag" "$envj"
  idle || busy
}
PJ='{"CARTHAGE_LO_CACHE_MB": 0, "CARTHAGE_BPTS_PREFILL_ATTN": "pa2"}'
tagfp() {  # SET ARM: the first 16 hex of the run's fingerprint; a failed or malformed fingerprint stops the queue
  local f
  f=$($V fp "$BIN" gsm8k "$F" "reports/baselines/gsm8k_$1_ids.json" lo0 "$2" 2> /dev/null) ||
    { stamp "queue 66 stopped: the fingerprint tool failed for GSM8K $1 $2 (rc 1)"; exit 1; }
  fpok "$f" "GSM8K $1 $2"
  echo "${f:0:16}"
}
TPD=g274q66_pa2_D_$(tagfp D pa2) || exit 1
gsm D "$TPD" "$PJ"; gate "GSM8K D pa2 run"
step "GSM8K D attention" q7/gsm8k_D_attn.log $A attn pa2 "$GR/$TPD/driver.log"; gate "GSM8K D ran pa2"
stamp "GSM8K look 1 (D, interim)"
python3 bench/baselines/gsm8k.py pooled "$R/q7/gsm8k_look1.json" --look interim --lower -2 "D:$FD:$GR/$TPD" \
  >> "$LOG" 2>&1
L1=$?
if [ $L1 -eq 3 ]; then
  TPC=g274q66_pa2_C_$(tagfp C pa2) || exit 1
  gsm C "$TPC" "$PJ"; gate "GSM8K C pa2 run"
  step "GSM8K C attention" q7/gsm8k_C_attn.log $A attn pa2 "$GR/$TPC/driver.log"; gate "GSM8K C ran pa2"
  stamp "GSM8K look 2 (C + D, final)"
  python3 bench/baselines/gsm8k.py pooled "$R/q7/gsm8k_look2.json" --look final --lower -2 "D:$FD:$GR/$TPD" \
    "C:$FC:$GR/$TPC" >> "$LOG" 2>&1
  L2=$?
  [ $L2 -eq 0 ] || st=1
  G="look 2 rc $L2"
else
  [ $L1 -eq 0 ] || st=1
  G="look 1 rc $L1"
fi
stamp "queue 66 done (rc $st): TTFT flip rule passed, quality passed, GSM8K $G (rc 0 = flip pa2)"
exit "$st"
