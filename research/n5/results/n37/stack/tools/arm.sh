#!/bin/bash
# arm.sh NAME VARIANT : one arm of the stack-fix A/B (prediction.md) through e2e1.py on 16 E2E-2 tasks, under the GPU
# lock, like stage 7 apart from the variant, the task list and the permission fix. Waits for the lock (up to 3 h),
# checks RAM (>= 19 GiB) and a quiet host before the load; one rerun on an infrastructure failure.
# Environment: E2E1_SERVER = the stage 7 server binary (a copy outside the tree, its sha256 recorded below).
set -u
N=$1; V=$2
cd "$(dirname "$0")/../../../../../.." || exit 2
S=research/n5/results/n37/stack
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
TASKS=config,inventory,logstats,movefn,paginate,ringbuffer,table,template,undo,version,weekdays,winner,wordfreq,duration,wrap,defaults
mkdir -p "$S"
stamp() { echo "== $* $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) mem_avail_gib $(free -g | awk '/Mem:/{print $7}') vartmp_free_gb $(df -BG --output=avail /var/tmp | tail -1 | tr -d ' G') builds $(pgrep -c 'make|nvcc|cmake|ninja|cc1plus|pytest|codex') gpu_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a "$S/queue.log"; }
waited=0
while ! python3 tools/measuring_lock.py check > /dev/null 2>&1 || [ "$(pgrep -c 'make|nvcc|cmake|ninja|cc1plus')" != 0 ]; do
  [ $waited -ge 10800 ] && { stamp "lock still held after 3 h: stop"; exit 4; }
  timeout 60 tail -f /dev/null; waited=$((waited + 60))
done
for attempt in 1 2; do
  W=/var/tmp/carthage-e2e/stack/$N.a$attempt
  stamp "start $N attempt $attempt variant $V lock_wait_s $waited server_sha $(sha256sum "$E2E1_SERVER" | cut -c1-12)"
  avail=$(free -g | awk '/Mem:/{print $7}'); [ "$avail" -ge 19 ] || { stamp "RAM $avail GiB < 19: stop"; exit 3; }
  timeout --kill-after=60 14000 python3 tools/measuring_lock.py run -- python3 "$E2E" run --engine kat --suite e2e2 \
     --thinking off --variant "$V" --tasks "$TASKS" --task-timeout 375 --work "$W" --out "$S/e2e2_$N.a$attempt.json" \
     > "$S/e2e2_$N.a$attempt.log" 2>&1
  r=$?
  stamp "end $N attempt $attempt rc $r"
  grep "^e2e1:" "$S/e2e2_$N.a$attempt.log" | tee -a "$S/queue.log"
  infra=$(python3 -I -c '
import json,sys
try: d=json.load(open(sys.argv[1]))
except Exception as e: print("no record"); sys.exit()
bad=[]
if d.get("proxy_failures"): bad.append("proxy_failures")
if any(t.get("skipped") for t in d["tasks"]): bad.append("skipped")
if any(any(u.get("http_status")!=200 for u in t.get("turns",[])) for t in d["tasks"]): bad.append("http_non200")
if any(t.get("outside_connects") or not t.get("strace_present",True) for t in d["tasks"]): bad.append("sandbox")
print(",".join(bad))' "$S/e2e2_$N.a$attempt.json")
  echo "== infra '$infra'" | tee -a "$S/queue.log"
  [ "$r" = 0 ] && [ -z "$infra" ] && { cp "$S/e2e2_$N.a$attempt.json" "$S/e2e2_$N.json"; exit 0; }
  [ "$r" = 75 ] && { stamp "lock taken by another job between the check and the run: wait again"; exec "$0" "$@"; }
  echo "== $N attempt $attempt: infrastructure failure (rc $r, $infra)" | tee -a "$S/queue.log"
done
exit 1
