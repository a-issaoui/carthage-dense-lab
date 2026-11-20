#!/bin/bash
# arms.sh: N5 G532's breaker actions on native KAT, one E2E-2 row per arm in ABC order (count = the stage 7 behaviour,
# end, nudge), each the stage 7 command (research/n5/results/n35/stage7/README.md: e2e1.py run --engine kat --suite
# e2e2 --variant run,short,terse --task-timeout 375, thinking off) restricted to the five loop tasks and two guards.
# The arm reaches the server through the harness's E2E1_SERVER_ARGS (recorded in each record's server_cmd); the
# metrics poller is stage 7's, by path. Each row runs under tools/measuring_lock.py; the RAM floor is checked first.
set -u
R=$(git rev-parse --show-toplevel) || exit 2
cd "$R" || exit 2
OUT=research/n5/results/n35/breaker
S7=research/n5/results/n35/stage7/tools
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
TASKS=ringbuffer,weekdays,movefn,undo,template,slugify,getpath
mkdir -p "$OUT"
stamp() { echo "== $* $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) mem_avail_gib $(free -g | awk '/Mem:/{print $7}') builds $(pgrep -c 'make|nvcc|cmake|ninja|cc1plus|pytest|codex') gpu_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a "$OUT/queue.log"; }
for arm in ${ARMS:-count end nudge}; do
  W=/var/tmp/carthage-e2e/breaker/$arm
  [ -e "$W" ] && { echo "== $W exists: stop" | tee -a "$OUT/queue.log"; exit 2; }
  stamp "start $arm git $(git rev-parse --short HEAD) server_sha $(sha256sum build/carthage-server | cut -c1-12)"
  avail=$(free -g | awk '/Mem:/{print $7}'); [ "$avail" -ge 19 ] || { echo "== RAM $avail GiB < 19: stop" | tee -a "$OUT/queue.log"; exit 3; }
  python3 "$S7/metrics_poll.py" "$OUT/metrics_$arm.jsonl" 2 7200 e2e1-dummy-loopback-key & POLL=$!
  E2E1_SERVER_ARGS="--repeat-turn $arm" timeout --kill-after=60 7200 python3 tools/measuring_lock.py run -- \
     python3 "$E2E" run --engine kat --suite e2e2 --variant run,short,terse --task-timeout 375 --tasks "$TASKS" \
     --work "$W" --out "$OUT/e2e2_$arm.json" > "$OUT/e2e2_$arm.log" 2>&1
  r=$?
  touch "$OUT/metrics_$arm.jsonl.stop"; wait $POLL 2>/dev/null; rm -f "$OUT/metrics_$arm.jsonl.stop"
  stamp "end $arm rc $r"
  grep "^e2e1:" "$OUT/e2e2_$arm.log" | tee -a "$OUT/queue.log"
  [ "$r" = 0 ] || { echo "== $arm rc $r: stop" | tee -a "$OUT/queue.log"; exit 1; }
  # the server ran the arm: its startup line names it (fail fast before the next arm)
  ran=$(python3 -I -c 'import json,sys; print((json.load(open(sys.argv[1])).get("server_startup") or {}).get("repeat_turn"))' "$OUT/e2e2_$arm.json")
  echo "== $arm: server repeat_turn $ran" | tee -a "$OUT/queue.log"
  case "$ran" in "$arm"|"$arm:"*) ;; *) echo "== $arm: the server did not run the arm: stop" | tee -a "$OUT/queue.log"; exit 1;; esac
done
