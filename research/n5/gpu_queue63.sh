#!/bin/bash
# N5 queue 63 (drafted 2026-11-12, Codex q63 round 1 applied): G208 stage 1's measurement queue
# (research/n5/plans/2026-11-11_g208_stage1_design.md H.2 Q3 / Q5 / Q6 / Q7, I.6, Codex rounds 3-6, the amendments) plus
# the fp16 LO 0 baselines Q0a left open (its README "not done": the 583-chunk ppl, GSM8K D at LO 0, the 12,288 fp16
# long-context oracle). Q1 / Q2 / Q4 were run by the stage-1 tests (engine_predictions.md section 6) and are not
# repeated. Plan, durations, dry runs and what is not mapped: research/n5/results/g208/q63/README.md. Every verdict:
# research/n5/results/g208/q63/q63_verdict.py (tests/test_q63_verdict.py).
#  0. CPU: the verdict unit tests, alloc_probe, the ppl windows. STOP on a failure.
#  1. fail-fast GPU: the RoPE sidecar to 13,696 rows (G239 check), Q3 allocation replay (both families), specplain
#     KV8V at the served config (exactness + NaN), G233's PF-OV / offset probe. STOP on a correctness failure.
#  2. Q5 capacity, top down from 13,696 / 13,632 / 13,568 / 13,504 through auto (= family B until the Q6 row exists,
#     asserted): 3 cold starts (nvidia-smi 20 ms) + 1 under nsys --cuda-memory-usage; the first passing candidate is the
#     cap and its CARTHAGE_BPTS_CERT file is written. STOP if none passes (a model bug to explain). One family-A cold
#     start at the cap (information). If the cap is not 13,696, the cap-dependent engine suite reruns at it.
#  3. Q7 accuracy-only: the fp16 12,288 oracle first (does it fit?), KV8V 12,288 windows, the 583 ppl chunks (fp16 +
#     KV8V), GSM8K D at LO 0 (fp16 + KV8V), the non-blocking diagnostic beyond 12,288 (Q63_SKIP_DIAG=1 skips it).
#  4. profilers (not timed): nsys verify attention A / B / fp16 at 9,900, ncu DT1R / kv8-rows bytes + L2 hit rate.
#  5. timed LAST, host quiet: Q6 fp16 / A / B x K3 / K0 at 4,096 / 8,192 / 10,240, 5 interleaved rounds; the
#     round-5 #3 family rule and the I.6 gates (vs fp16 at the fixed lengths only: fp16 cannot hold the cap, design
#     H.2 Q6); then the selected family at the cap (3 rounds, K3 == K0, informational speed) and its nsys row.
#  6. optional (Q63_Q8=1): Q8's LO 240 x 7,360 row by Q5's protocol (the 2-slot row has no CLI mode: README).
# Predictions: engine_predictions.md (after-load +-2 MiB, B.2 bytes, the 15% rule) [calc]. A stored result is reused
# only while its fingerprint (binary, model header + size, arguments, CARTHAGE_* / OMP_* env, input files) matches
# (Codex r1 #7); anything else is re-measured. The queue's exit status is the sticky rc.
cd "$(dirname "$0")/../.." || exit 1
R=$PWD/research/n5/results/q63; mkdir -p "$R"/q5 "$R"/q6 "$R"/q7 "$R"/prof "$R"/items
LOG=research/n5/results/gpu_queue.log; M=$PWD/models/cbin
exec >> "$R/queue.out" 2>&1
export VRAM_KILL_MB=3600  # E20: run.py's declared cap (the machine's 3,600); the carthage-bpts CLI modes read no cap
export Q63_SHA_CACHE=$R/sha_cache.json  # the fingerprints' whole-file hashes (the 5 GB .cbin), keyed by path / size / mtime
. research/n5/queue_lib.sh
busy() { st=1; stamp "queue 63 stopped: the GPU is not idle after a step (rc 1)"; exit 1; }
gate() { [ "$ql_rc" -eq 0 ] || { stamp "queue 63 stopped after a failed correctness step: $1 (rc 1)"; exit 1; }; }
H=research/n5/results/g208/q63; Q0A=research/n5/results/g208/q0a
V="python3 $H/q63_verdict.py"; S="python3 $H/q63_session.py"
C1=qwen2.5-7b-bpts-gptq-had-ao-mse-gh; F=$M/$C1.cbin; BIN=build/carthage-bpts
B7="CARTHAGE_LO_CACHE_MB=0 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"  # Q0a's LO 0 config
SERVED="CARTHAGE_LO_CACHE_MB=240 CARTHAGE_DRAFT_TAU=0.4 OMP_WAIT_POLICY=ACTIVE OMP_NUM_THREADS=10"
KV="CARTHAGE_BPTS_KV=kv8v"  # CARTHAGE_BPTS_ATTN unset = auto
ROPE10=$M/$C1.rope10240.bin; ROPE=$R/rope13696.bin
NCUM="dram__bytes_read.sum,lts__t_sector_hit_rate.pct,launch__grid_size,gpu__time_duration.sum"
rope() { if [ "$1" -gt 10240 ]; then echo "CARTHAGE_ROPE_TABLE=$ROPE"; else echo "CARTHAGE_ROPE_TABLE=$ROPE10"; fi; }
venv() { case $1 in A) echo "$KV CARTHAGE_BPTS_ATTN=dt1" ;; B) echo "$KV CARTHAGE_BPTS_ATTN=kv8" ;; esac; }  # fp16: unset
NOTE() { echo "   $*" >> "$LOG"; }
# run_s NAME FILE TIMEOUT "ENV" [--wrap PROFILER... --] K MAX_LEN [--sample-ms MS] REQ...: one q63_session.py run
# into $R/FILE (its log next to it), skipped while the stored record's fingerprint equals this call's; a profiler-wrapped
# run always reruns (Codex r2 #3: its .nsys-rep / .ncu-rep carries no fingerprint of its own)
run_s() {
  local name=$1 f=$2 to=$3 e=$4 pre=()
  shift 4
  if [ "$1" = --wrap ]; then shift; while [ "$1" != -- ]; do pre+=("$1"); shift; done; shift; fi
  [ ${#pre[@]} -eq 0 ] && env $e $V have "$R/$f" "$BIN" "$@" > /dev/null 2>&1 && { ql_rc=0; return 0; }
  step "$name" "${f%.json}.log" $L env $e timeout "$to" "${pre[@]}" $S "$BIN" "$1" "$2" "$R/$f" "${@:3}"
  idle || busy
}
quiet() {  # r1 #5: a timed row waits for a quiet host, twice; still loaded: the row is marked and its verdict fails
  rm -f "$R/$1.disturbed"; settle || settle || touch "$R/$1.disturbed"
}

preflight --models "$C1"
SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
echo "$SHA" > "$R/bin.sha256"
stamp "queue 63 start: $BIN=${SHA:0:12}"

# 0. CPU, fail fast
step "q63 verdict unit tests" unit.log timeout 600 python3 -m pytest -q -p no:cacheprovider tests/test_q63_verdict.py
gate "verdict unit tests"
[ -x "$R/alloc_probe" ] || step "alloc_probe build" alloc_build.log nvcc -O2 -o "$R/alloc_probe" research/x5/alloc_probe.cu
[ -x "$R/alloc_probe" ] || { stamp "queue 63 stopped: no alloc_probe (rc 1)"; exit 1; }
step "ppl 512 windows" items_ppl.log python3 $H/q63_items.py ppl512 "$R/items"; gate "the 583 ppl windows"

# 1. fail-fast GPU
[ -s "$ROPE" ] || step "RoPE sidecar 13,696" rope.log $L timeout 900 python3 tools/rope_extend.py "$F" 13696 "$ROPE"
idle || busy
step "RoPE sidecar check (G239)" rope_check.log $V rope "$ROPE" "$ROPE10" 13696
gate "RoPE sidecar"
for pg in 0 3; do  # family B (no DT1 scratch) and family A at P 3 (Q2's probe)
  step "Q3 alloc replay 13,696 pg $pg" "q3_probe_$pg.txt" $L timeout 300 "$R/alloc_probe" $($V replay-args 13696 $pg)
  idle || busy
  step "Q3 verdict pg $pg" "q3_verdict_$pg.log" $V replay 13696 $pg "$R/q3_probe_$pg.txt"
  gate "Q3 replay pg $pg (a > 2 MiB miss is a model bug: explain before the capacity rows)"
done
step "specplain KV8V auto (served LO 240)" specplain_kv8v.log $L env $SERVED $KV timeout 900 "$BIN" specplain "$F" \
  research/x5/results/l1_specplain_prompts.json 128 3
idle || busy; gate "specplain KV8V"
step "specplain family" specplain_family.log $V family B "$R/specplain_kv8v.log"; gate "auto resolves to family B"
for o in 1 0; do
  run_s "G233 load, PF-OV $o" "q5/pfov_$o.json" 600 "$B7 CARTHAGE_PF_OVERLAP=$o $(rope 10240)" 3 10240
done
step "G233 verdict" q5/pfov_verdict.log $V offset "$R/q5/pfov_1.json" "$R/q5/pfov_0.json"  # a miss: register, no stop

# 2. Q5 capacity, top down (H.2 Q5; rounds 3 #3, 4 #3, 4 #5, 5 #1)
CAP=""; st_pre=$st
for N in 13696 13632 13568 13504; do
  P=$((N - 200)); E="$B7 $KV $(rope $N)"
  for i in 1 2 3; do
    run_s "Q5 $N cold start $i" "q5/s_${N}_$i.json" 1800 "$E" 3 $N $P:184 $P:184 $P:184
  done
  run_s "Q5 $N nsys memory" "q5/n_$N.json" 2400 "$E" --wrap nsys profile --trace=cuda --cuda-memory-usage=true \
    --sample=none --cpuctxsw=none --force-overwrite true -o "$R/q5/n_$N" -- 3 $N $P:184
  step "Q5 $N nsys export" "q5/n_${N}_export.log" nsys export --type sqlite --force-overwrite true \
    -o "$R/q5/n_$N.sqlite" "$R/q5/n_$N.nsys-rep"
  step "Q5 $N nsys growth" "q5/n_${N}_mem.json" $V nsysmem "$R/q5/n_$N.sqlite" "$R/q5/n_$N.json"
  step "Q5 $N verdict" "q5/v_$N.log" $V capacity "$R/q5/v_$N.json" $N "$R"/q5/s_${N}_{1,2,3}.json \
    --nsys "$R/q5/n_${N}_mem.json" --family B
  [ "$ql_rc" -eq 0 ] && { CAP=$N; break; }
done
[ -n "$CAP" ] || { stamp "queue 63 stopped: no capacity candidate passed Q5 (4 misses: explain the model) (rc 1)"; exit 1; }
[ "$st" -eq "$st_pre" ] || NOTE "Q5: candidates above $CAP missed (q5/v_*.json)"
st=$st_pre  # a miss above the cap is the protocol (the next candidate down), not a failure
step "Q5 certification file (cap $CAP)" q5/cert.log $V cert "$R/q5/cert.json" "$R/q5/v_$CAP.json"
run_s "Q5 family A at $CAP (information)" "q5/a_$CAP.json" 1800 "$B7 $(venv A) $(rope $CAP)" 3 $CAP $((CAP - 200)):184
if [ "$CAP" != 13696 ]; then  # round 3 #2: the cap-dependent cases ran at 13,696 in the stage-1 tests; rerun at the cap
  step "post-Q5 cap suite at $CAP" q5/cap_suite.log $L env G208_CAP=$CAP timeout 10800 python3 -m pytest -q \
    -p no:cacheprovider tests/test_bpts_kv8v_engine.py
  idle || busy; gate "post-Q5 cap suite at $CAP"
fi

# 3. Q7 accuracy-only (the CPU may run reviews meanwhile)
pl() {  # TAG ITEMS W SCORE TIMEOUT ENV...: one ppllong run -> q7/TAG.{jsonl,err,rc,fp}; kept while its fingerprint holds
  local tag=$1 items=$2 w=$3 sc=$4 to=$5 r want; shift 5
  want=$(env "$@" $V fp "$BIN" ppllong "$F" "$items" "$w" "$sc")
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
I12=$Q0A/items
# 3a. the fp16 oracle at 12,288 (~3,680 MiB after load [calc]: above the 3,600 policy cap, under the ~3,723 MiB the
#     device allocates; the CLI enforces no cap, the lock gives the exclusive GPU). An OOM falls back to W 10,240.
ORACLE=1
for c in wt2 src; do
  pl "fp16_w12288_$c" "$I12/items_${c}_12288.txt" 12288 512 3600 $B7 "$(rope 12288)"
  [ "$ql_rc" -eq 0 ] || ORACLE=0
done
[ $ORACLE = 1 ] || NOTE "the fp16 12,288 oracle did not complete ($(grep -l -i 'out of memory' "$R"/q7/fp16_w12288_*.err 2>/dev/null | wc -l) OOM): the gate falls back to W 10,240 vs Q0a"
W=12288; [ $ORACLE = 1 ] || W=10240
for c in wt2 src; do
  pl "kv8v_w${W}_$c" "$I12/items_${c}_$W.txt" $W 512 3600 $B7 $KV "$(rope $W)"
done
step "Q7 long family" q7/long_family.log $V family B "$R"/q7/kv8v_w${W}_{wt2,src}.err
step "Q7 long record kv8v" q7/rec_kv8v.log $V record "$R/q7/kv8v_w$W.json" kv8v_w$W $W 512 \
  "wt2=$I12/items_wt2_$W.txt:$R/q7/kv8v_w${W}_wt2.jsonl" "src=$I12/items_src_$W.txt:$R/q7/kv8v_w${W}_src.jsonl"
if [ $ORACLE = 1 ]; then
  step "Q7 long record fp16" q7/rec_fp16.log $V record "$R/q7/fp16_w12288.json" fp16_w12288 12288 512 \
    "wt2=$I12/items_wt2_12288.txt:$R/q7/fp16_w12288_wt2.jsonl" "src=$I12/items_src_12288.txt:$R/q7/fp16_w12288_src.jsonl"
  REF=$R/q7/fp16_w12288.json
else
  REF=$Q0A/ppllong_fp16_w10240.json
fi
# I.6 (design line 600): "per-window mean-NLL delta, 95% bootstrap upper bound <= +0.05 nats per corpus" (README note)
step "Q7 long NLL gate (W $W, +0.05 nats)" q7/long_gate.log $V delta "$R/q7/long_gate.json" "$REF" "$R/q7/kv8v_w$W.json" \
  --max-nats 0.05
# 3b. ppl, the 583 chunks paired per chunk (ppllong W 512, 256 scored: `ppl` prints no per-chunk NLL; README)
P5=$R/items/ppl512_wt2.txt
pl fp16_ppl512 "$P5" 512 256 9000 $B7
pl kv8v_ppl512 "$P5" 512 256 9000 $B7 $KV
step "Q7 ppl family" q7/ppl_family.log $V family B "$R/q7/kv8v_ppl512.err"
for a in fp16 kv8v; do
  step "Q7 ppl record $a" "q7/rec_ppl_$a.log" $V record "$R/q7/${a}_ppl512.json" ${a}_ppl512 512 256 \
    "wt2_583=$P5:$R/q7/${a}_ppl512.jsonl"
done
step "Q7 ppl gate (ratio <= 1.002)" q7/ppl_gate.log $V delta "$R/q7/ppl_gate.json" "$R/q7/fp16_ppl512.json" \
  "$R/q7/kv8v_ppl512.json" --max-ppl-ratio 1.002
# 3c. GSM8K D at LO 0 through bench/baselines/run.py (it takes the lock itself); a tag carries the run's fingerprint
GR=reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k; GD=reports/baselines/gsm8k_D_ids.json
TF=g208q63_fp16_$($V fp "$BIN" gsm8k "$F" "$GD" lo0 fp16 | cut -c1-16)
TK=g208q63_kv8v_$($V fp "$BIN" gsm8k "$F" "$GD" lo0 kv8v | cut -c1-16)
hgsm() { python3 -c "import json,sys; sys.exit(json.load(open(sys.argv[1])).get('rc') != 0)" "$GR/$1/run.json" 2> /dev/null; }
hgsm $TF || step "GSM8K D fp16 LO 0" q7/gsm8k_fp16.log bash -c 'cd bench/baselines && exec python3 run.py \
  carthage-bpts-q25-7b qwen2.5-7b gsm8k:../../reports/baselines/gsm8k_D_ids.json "$1" \
  "{\"timeout_s\": 12600, \"env\": {\"CARTHAGE_LO_CACHE_MB\": 0}}" 1' _ "$TF"
idle || busy
hgsm $TK || step "GSM8K D KV8V LO 0" q7/gsm8k_kv8v.log bash -c 'cd bench/baselines && exec python3 run.py \
  carthage-bpts-q25-7b qwen2.5-7b gsm8k:../../reports/baselines/gsm8k_D_ids.json "$1" \
  "{\"timeout_s\": 12600, \"env\": {\"CARTHAGE_LO_CACHE_MB\": 0, \"CARTHAGE_BPTS_KV\": \"kv8v\"}}" 1' _ "$TK"
idle || busy
step "GSM8K family" q7/gsm8k_family.log $V family B "$GR/$TK/driver.log"
step "GSM8K score" q7/gsm8k_score.log python3 bench/baselines/gsm8k.py score --set D "$R/q7/gsm8k_score.json" \
  "$GR/$TF" "$GR/$TK"
step "GSM8K gate (lower bound >= -2 points)" q7/gsm8k_gate.log $V gsm8k "$R/q7/gsm8k_score.json" "$GD" -2
# 3d. diagnostic beyond 12,288 (I.6, M.3; reported, never blocking): KV8V windows of the cap vs fp16 on the same
#     windows left-truncated to 12,288, the same 512 scored tokens
if [ "${Q63_SKIP_DIAG:-0}" != 1 ] && [ $ORACLE = 1 ]; then
  [ -s "$R/items/items_src_${CAP}_last12288.txt" ] || step "cap windows $CAP" items_cap.log \
    python3 $H/q63_items.py cap $CAP "$R/items"
  st_d=$st
  for c in wt2 src; do
    pl "kv8v_w${CAP}_$c" "$R/items/items_${c}_$CAP.txt" $CAP 512 4800 $B7 $KV "$(rope $CAP)"
    pl "fp16_trunc12288_$c" "$R/items/items_${c}_${CAP}_last12288.txt" 12288 512 3600 $B7 "$(rope 12288)"
  done
  $V record "$R/q7/kv8v_w$CAP.json" kv8v_w$CAP $CAP 512 "wt2=$R/items/items_wt2_$CAP.txt:$R/q7/kv8v_w${CAP}_wt2.jsonl" \
    "src=$R/items/items_src_$CAP.txt:$R/q7/kv8v_w${CAP}_src.jsonl" > "$R/q7/diag.log" 2>&1 &&
  $V record "$R/q7/fp16_trunc12288.json" fp16_trunc12288 12288 512 \
    "wt2=$R/items/items_wt2_${CAP}_last12288.txt:$R/q7/fp16_trunc12288_wt2.jsonl" \
    "src=$R/items/items_src_${CAP}_last12288.txt:$R/q7/fp16_trunc12288_src.jsonl" \
    --sha-from "wt2=$R/items/items_wt2_$CAP.txt" --sha-from "src=$R/items/items_src_$CAP.txt" >> "$R/q7/diag.log" 2>&1 &&
  $V delta "$R/q7/diag_gate.json" "$R/q7/fp16_trunc12288.json" "$R/q7/kv8v_w$CAP.json" --max-nats 0.05 \
    >> "$R/q7/diag.log" 2>&1
  NOTE "diagnostic beyond 12,288 (non-blocking, M.3): rc $? $(tail -1 "$R/q7/diag.log" | cut -c1-160)"
  st=$st_d
fi

# 4. profilers (not timed rows)
for v in A B fp16; do
  run_s "nsys verify attention $v" "prof/nsys_$v.json" 1800 "$B7 $(venv $v) $(rope 10240)" --wrap nsys profile \
    --trace=cuda --sample=none --cpuctxsw=none --force-overwrite true -o "$R/prof/nsys_$v" -- 3 10240 9900:128
  step "nsys stats $v" "prof/nsys_${v}_stats.log" nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true \
    --output "$R/prof/nsys_$v" "$R/prof/nsys_$v.nsys-rep"
  step "nsys verdict $v" "prof/nsys_${v}_verdict.log" $V nsyskern "$R/prof/nsys_${v}_cuda_gpu_kern_sum.csv" $v 9900
  [ $v = fp16 ] && continue
  gate "nsys $v: no fp16 main-cache reader (and the fp16 row shows one)"
  # the binary itself under ncu, fed a request file: python dies under ncu's injection (DR8, 2026-11-12); each replayed
  # launch costs ~4 s [measured, DR8: device memory is backed up per replay], so 28 launches (one verify pass's layers)
  [ -s "$R/prof/req_9900.txt" ] || python3 $H/q63_items.py req 9900 64 "$R/prof/req_9900.txt"
  step "ncu $v at 9,900" "prof/ncu_$v.log" $L env $B7 $(venv $v) "$(rope 10240)" timeout 2400 ncu --target-processes all \
    --kernel-name "regex:decode_tiled_quant_kernel|decode_attention_rows_kernel" --launch-skip 224 --launch-count 28 \
    --metrics "$NCUM" -f -o "$R/prof/ncu_$v" "$BIN" session "$F" 3 10240 < "$R/prof/req_9900.txt"
  idle || busy
  step "ncu export $v" "prof/ncu_${v}_export.log" bash -c 'ncu --import "$1" --csv --page raw > "$2"' _ \
    "$R/prof/ncu_$v.ncu-rep" "$R/prof/ncu_$v.csv"
  step "ncu verdict $v (B.2, 15%)" "prof/ncu_${v}_verdict.log" bash -c '"$1" "$2" ncu "$3" 9900 "$("$1" "$2" pg "$4")"' _ \
    python3 "$H/q63_verdict.py" "$R/prof/ncu_$v.csv" "$R/prof/ncu_$v.log"  # a miss: register, no stop
done

# 5. timed from here, host quiet (G40: the load average is in every stamp; quiet() before each row)
for r in 1 2 3 4 5; do
  case $r in 1|3|5) order="fp16 A B" ;; *) order="B A fp16" ;; esac
  for v in $order; do
    for k in 3 0; do
      f=q6/q6_${v}_k${k}_r$r.json
      env $B7 $(venv $v) "$(rope 10240)" $V have "$R/$f" "$BIN" $k 10240 --sample-ms 100 3952:128 8048:128 9900:128 \
        > /dev/null 2>&1 && [ ! -e "$R/$f.disturbed" ] && continue
      rm -f "$R/$f"  # stale or disturbed: re-measured
      quiet $f
      run_s "Q6 $v K$k round $r" $f 1800 "$B7 $(venv $v) $(rope 10240)" $k 10240 --sample-ms 100 3952:128 8048:128 9900:128
    done
  done
done
step "Q6 verdict (family rule, I.6 speed gates, K3 == K0, fp16 == Q0a)" q6/verdict.log $V speed "$R/q6" \
  "$R/q6/verdict.json" "$Q0A/expected.json"
[ "$ql_rc" -ne 2 ] || { stamp "queue 63 stopped after a failed correctness step: Q6 exactness (rc 1)"; exit 1; }
FAM=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['family'])" "$R/q6/selection.json")
NOTE "Q6 selected family $FAM (q6/selection.json; persisting it is a post-queue step: README)"
# the cap rows: the selected family only, informational speed (fp16 cannot hold the cap: H.2 Q6 lists fp16 at
# 4,096 / 8,192 / 10,240 only); K3 == K0 there is a correctness gate
for r in 1 2 3; do
  for k in 3 0; do
    f=q6/cap_${FAM}_k${k}_r$r.json
    env $B7 $(venv $FAM) "$(rope $CAP)" $V have "$R/$f" "$BIN" $k $CAP --sample-ms 100 $((CAP - 144)):128 \
      > /dev/null 2>&1 && [ ! -e "$R/$f.disturbed" ] && continue
    rm -f "$R/$f"  # stale or disturbed: re-measured
    quiet $f
    run_s "Q6 cap $CAP $FAM K$k round $r" $f 1800 "$B7 $(venv $FAM) $(rope $CAP)" $k $CAP --sample-ms 100 $((CAP - 144)):128
  done
  step "Q6 cap K3 == K0 round $r" "q6/cap_exact_$r.log" $V same-tokens "$R/q6/cap_${FAM}_k3_r$r.json" \
    "$R/q6/cap_${FAM}_k0_r$r.json" $((CAP - 144)):128
  gate "K3 == K0 at the cap (a disturbed cap row fails it too: rerun the queue on a quiet host)"
done
run_s "nsys at the cap $FAM (D12 floor)" "prof/nsys_cap_$FAM.json" 1800 "$B7 $(venv $FAM) $(rope $CAP)" --wrap nsys profile \
  --trace=cuda --sample=none --cpuctxsw=none --force-overwrite true -o "$R/prof/nsys_cap_$FAM" -- 3 $CAP $((CAP - 144)):128
step "nsys stats cap" "prof/nsys_cap_stats.log" nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true \
  --output "$R/prof/nsys_cap_$FAM" "$R/prof/nsys_cap_$FAM.nsys-rep"
step "nsys verdict cap" "prof/nsys_cap_verdict.log" $V nsyskern "$R/prof/nsys_cap_${FAM}_cuda_gpu_kern_sum.csv" $FAM \
  $((CAP - 144))

# 6. optional Q8 (Q63_Q8=1): LO 240 x 7,360, 1 slot, by Q5's protocol (a claim only if it passes; G.4)
if [ "${Q63_Q8:-0}" = 1 ]; then
  N=7360; P=$((N - 200)); E="$SERVED $KV $(rope $N)"
  for i in 1 2 3; do
    run_s "Q8 LO 240 $N cold start $i" "q5/lo240_${N}_$i.json" 1800 "$E" 3 $N $P:184 $P:184 $P:184
  done
  run_s "Q8 LO 240 nsys" "q5/lo240_n_$N.json" 2400 "$E" --wrap nsys profile --trace=cuda --cuda-memory-usage=true \
    --sample=none --cpuctxsw=none --force-overwrite true -o "$R/q5/lo240_n_$N" -- 3 $N $P:184
  step "Q8 nsys export" q5/lo240_export.log nsys export --type sqlite --force-overwrite true \
    -o "$R/q5/lo240_n_$N.sqlite" "$R/q5/lo240_n_$N.nsys-rep"
  step "Q8 nsys growth" q5/lo240_mem.json $V nsysmem "$R/q5/lo240_n_$N.sqlite" "$R/q5/lo240_n_$N.json"
  step "Q8 LO 240 verdict" q5/lo240_v.log $V capacity "$R/q5/lo240_v_$N.json" $N "$R"/q5/lo240_${N}_{1,2,3}.json \
    --nsys "$R/q5/lo240_mem.json" --family B --lo 240
fi
stamp "queue 63 done (rc $st): cap $CAP, family $FAM, oracle $ORACLE"
exit "$st"  # Codex r1 #2: the sticky rc is the queue's exit status
