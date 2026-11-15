#!/bin/bash
# N32 queue y (2026-11-15, budget 10 min, accuracy only: no timed row): the elastic KV's served long conversation
# after G397, and the context limit above 8,192 (G378 e).
#   1. results/n32/qx/long_conv.py at --max-len 8192 with CARTHAGE_KV_ELASTIC=0 and 1 (queue x run 1 passed this
#      before the G397 fix; run 2 skipped it): the four answers equal.
#   2. the elastic layout at --max-len 16384 with a fifth prompt past 8,192 positions.
#      Predictions [calc]: startup 1,021 expert blocks at kv_cap 1,024 as at 8,192 (the slab is the same size:
#      the fit at 16,384 holds ~419 blocks under a 1,536 MiB KV); the first four answers equal step 1's; the fifth
#      (~9,100 tokens) is served (HTTP 400 at 8,192); VRAM used within 20 MiB of step 1's.
#   3. probes, allowed to fail: one short request at --max-len 24576 and 32768 (the slab holds the KV of ~27,000
#      positions [calc: 2,537 MiB / 96 MiB per 1,024]; 32,768 should be refused or fall back to the fixed layout).
# Decision rule: 1 fails -> the elastic default is reverted (G380 b). 2 passes -> the E2E harness and the docs
#   move to --max-len 16384 after one timed E2E row prices it (the next queue); 2 fails -> registered, 8,192 stays.
# Run 1 (ce04b481): 1 passed; 2 and 3 were refused at load in 2 s each: the cbin stores 8,192 RoPE rows. Run 2
#   (QY_FROM=2) repeats 2 and 3 with the sidecar of tools/rope_extend.py (32,768 rows, bit-equal on the stored rows).
# Run 2: 16,384 as predicted (1,017 blocks, four answers equal, 9,100 tokens served, VRAM equal); 24,576 loads
#   (1,015 blocks, 92 at full context); 32,768 dies in cudaMalloc at load (G400).
# Run 3 (QY_FROM=3, ~10 min): the 24,576 window filled to ~22,400 tokens in the fixed and the elastic layout.
#   Predictions [calc]: answers equal; growths to 13,312 / 21,504 / 23,552; VRAM used <= 3,586 MiB in both.
# Run: python3 tools/measuring_lock.py run -- bash research/n5/gpu_queue_n32y.sh. Env: QY_OUT (results/n32/qy), QY_FROM, QY_ROPE.
set -u
cd "$(dirname "$0")/../.." || exit 2
R=${QY_OUT:-research/n5/results/n32/qy}
L=research/n5/results/n32/qx/long_conv.py
mkdir -p "$R"
load() { cut -d' ' -f1-3 /proc/loadavg; }
echo "== start $(date +%T) git $(git rev-parse --short HEAD) load $(load)" | tee -a "$R/queue.log"
step() {  # NAME ARGS...: one conversation, its lines into the queue log
    local n=$1; shift
    timeout --kill-after=30 900 python3 "$L" "$R/long_$n.json" "$@" > "$R/long_$n.log" 2>&1
    local r=$?
    echo "== long conversation $n rc $r $(date +%T) load $(load)" | tee -a "$R/queue.log"
    grep -A12 "^long_conv: ok\|^long_conv: the" "$R/long_$n.log" | cut -c1-300 | tee -a "$R/queue.log"
    [ "$r" = 0 ] || tail -c 1500 "$R/long_$n.log" | tee -a "$R/queue.log"
    return "$r"
}
X=CARTHAGE_ROPE_TABLE=${QY_ROPE:-/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.rope32768.bin}
if [ "${QY_FROM:-1}" = 1 ]; then
    step fixed CARTHAGE_KV_ELASTIC=0 || exit 3
    step elastic CARTHAGE_KV_ELASTIC=1 || exit 3
fi
if [ "${QY_FROM:-1}" = 3 ]; then  # run 3: the whole 24,576 window in both layouts (~22,400 tokens at 3.3 chars a token)
    A="MAX_LEN=24576 FILES=native/engine.h,native/engine_moe.cu CUTS=40000,66000,74000,3000 CROSS=8192,16384,20480"
    step fixed24k "$X" CARTHAGE_KV_ELASTIC=0 $A || exit 5
    step elastic24k "$X" CARTHAGE_KV_ELASTIC=1 $A || exit 5
    python3 - "$R" <<'PY' | tee -a "$R/queue.log"
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/long_{m}24k.json")) for m in ("fixed", "elastic"))
same = [x["text"] == y["text"] and x["usage"] == y["usage"] for x, y in zip(a["turns"], b["turns"], strict=True)]
print("== 24,576: answers equal", same, "elastic", b["startup"], b["vram_used_mib_after_each_turn"],
      "fixed", a["startup"], a["vram_used_mib_after_each_turn"])
sys.exit(0 if all(same) and b["startup"]["kv_mode"] == "elastic" and a["startup"]["kv_mode"] == "fixed" else 4)
PY
    rc=${PIPESTATUS[0]}
    echo "== end $(date +%T) rc $rc" | tee -a "$R/queue.log"
    exit "$rc"
fi
step elastic16k "$X" CARTHAGE_KV_ELASTIC=1 MAX_LEN=16384 CUTS=9000,15500,22500,3000,30000 CROSS=4096,6144,8192
r16=$?
step probe24k "$X" CARTHAGE_KV_ELASTIC=1 MAX_LEN=24576 CUTS=3000 CROSS=
step probe32k "$X" CARTHAGE_KV_ELASTIC=1 MAX_LEN=32768 CUTS=3000 CROSS=
python3 - "$R" "$r16" <<'PY' | tee -a "$R/queue.log"
import json, sys
R, r16 = sys.argv[1], int(sys.argv[2])
a, b = (json.load(open(f"{R}/long_{m}.json")) for m in ("fixed", "elastic"))
same = [x["text"] == y["text"] and x["usage"] == y["usage"] for x, y in zip(a["turns"], b["turns"], strict=True)]
ok = all(same) and b["startup"]["kv_mode"] == "elastic" and a["startup"]["kv_mode"] == "fixed"
print("== 8,192: answers equal", same, "elastic", b["startup"], "fixed", a["startup"])
if r16 == 0:
    c = json.load(open(f"{R}/long_elastic16k.json"))
    same16 = [x["text"] == y["text"] and x["usage"] == y["usage"] for x, y in zip(b["turns"], c["turns"])]
    print("== 16,384: first four equal", same16, "startup", c["startup"], "fifth", c["turns"][4]["usage"],
          "VRAM", c["vram_used_mib_after_each_turn"], "against", b["vram_used_mib_after_each_turn"])
else:
    print("== 16,384: the conversation failed, rc", r16)
sys.exit(0 if ok else 4)
PY
rc=${PIPESTATUS[0]}
echo "== end $(date +%T) rc $rc" | tee -a "$R/queue.log"
exit "$rc"
