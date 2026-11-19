#!/bin/bash
# row.sh NAME : one native KAT E2E-2 row through e2e1.py, like-for-like with n34/qa kat_off; one rerun on infra failure.
set -u
N=$1; S=<notes>
cd <repo-root> || exit 2
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
OUT=research/n5/results/n35/stage7
mkdir -p "$OUT"
stamp() { echo "== $* $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) mem_avail_gib $(free -g | awk '/Mem:/{print $7}') vartmp_free_gb $(df -BG --output=avail /var/tmp | tail -1 | tr -d ' G') builds $(pgrep -c 'make|nvcc|cmake|ninja|cc1plus|pytest|codex' ) gpu_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a "$S/queue.log"; }
for attempt in 1 2; do
  W=/var/tmp/carthage-e2e/stage7/$N.a$attempt
  stamp "start $N attempt $attempt git $(git rev-parse --short HEAD) server_sha $(sha256sum build/carthage-server | cut -c1-12)"
  avail=$(free -g | awk '/Mem:/{print $7}'); [ "$avail" -ge 19 ] || { echo "== RAM $avail GiB < 19: stop" | tee -a "$S/queue.log"; exit 3; }
  python3 $S/metrics_poll.py "$S/metrics_$N.a$attempt.jsonl" 2 16000 e2e1-dummy-loopback-key & POLL=$!
  timeout --kill-after=60 14000 python3 tools/measuring_lock.py run -- python3 "$E2E" run --engine kat --suite e2e2 \
     --variant run,short,terse --task-timeout 375 --work "$W" --out "$S/e2e2_$N.a$attempt.json" > "$S/e2e2_$N.a$attempt.log" 2>&1
  r=$?
  touch "$S/metrics_$N.a$attempt.jsonl.stop"; wait $POLL 2>/dev/null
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
  echo "== $N attempt $attempt: infrastructure failure (rc $r, $infra)" | tee -a "$S/queue.log"
done
exit 1
