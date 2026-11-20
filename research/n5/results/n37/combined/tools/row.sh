#!/bin/bash
# row.sh NAME SUITE [VARIANT] : one full row of the combined arm (prediction.md: breaker `end`, the read-only git fix,
# validator + selfcheck + lessons) through e2e1.py, under the GPU lock. Like n37/stack/tools/arm.sh apart from the
# whole suite, the provenance file and no rerun of a finished row (a row that ran is kept as it is).
# Environment: E2E1_SERVER = the reviewed server binary (a copy outside the tree, its sha256 recorded below).
# ROW_TASKS (optional) = a task subset, for the preflight only.
set -u
N=$1; SUITE=$2; V=${3:-run,short,terse,validator,selfcheck,lessons}
cd "$(dirname "$0")/../../../../../.." || exit 2
S=${ROW_DIR:-research/n5/results/n37/combined}  # ROW_DIR: the results directory of a later experiment that reuses this script
E2E=research/n5/results/claude_backend/e2e1/e2e1.py
mkdir -p "$S"
[ -e "$S/$N.json" ] && { echo "== $N exists: not run again" | tee -a "$S/queue.log"; exit 0; }
stamp() { echo "== $* $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) mem_avail_gib $(free -g | awk '/Mem:/{print $7}') models_free_gb $(df -BG --output=avail /models | tail -1 | tr -d ' G') builds $(pgrep -c 'make|nvcc|cmake|ninja|cc1plus')" | tee -a "$S/queue.log"; }
[ "$(df -BG --output=avail /models | tail -1 | tr -d ' G')" -ge 20 ] || { stamp "free disk under 20 GB: stop"; exit 3; }
waited=0
while ! python3 tools/measuring_lock.py check > /dev/null 2>&1 || [ "$(pgrep -c 'make|nvcc|cmake|ninja|cc1plus')" != 0 ]; do
  [ $waited -ge 10800 ] && { stamp "lock still held after 3 h: stop"; exit 4; }
  timeout 60 tail -f /dev/null; waited=$((waited + 60))
done
avail=$(free -g | awk '/Mem:/{print $7}'); [ "$avail" -ge 19 ] || { stamp "RAM $avail GiB < 19: stop"; exit 3; }
# provenance the harness record does not carry: the runtime commit, the harness and suite files, the host
python3 -I - "$S/$N.provenance.json" "$E2E" "$E2E1_SERVER" <<'PY'
import hashlib, json, os, platform, subprocess, sys
out, e2e, server = sys.argv[1:4]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def sh(*c): return subprocess.run(c, capture_output=True, text=True).stdout.strip()
d = os.path.dirname(e2e)
json.dump({"git_head": sh("git", "rev-parse", "HEAD"), "git_dirty_tracked": sh("git", "status", "--porcelain", "-uno").splitlines(),
           "harness_sha256": {f: sha(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".py")},
           "server_sha256": sha(server), "server_args": os.environ.get("E2E1_SERVER_ARGS", ""),
           "kat_cbin": os.path.basename(os.environ.get("E2E1_KAT_CBIN", "kat-dev.cbin")),
           "gpu": sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv,noheader"),
           "kernel": platform.release(), "cpu_governor": open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
               if os.path.exists("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") else None,
           "thp": open("/sys/kernel/mm/transparent_hugepage/enabled").read().strip(),
           "loadavg_start": open("/proc/loadavg").read().split()[:3]}, open(out, "w"), indent=1)
PY
W=/var/tmp/carthage-e2e/$(basename "$S")/$N
stamp "start $N suite $SUITE variant $V lock_wait_s $waited server_sha $(sha256sum "$E2E1_SERVER" | cut -c1-12)"
timeout --kill-after=60 16000 python3 tools/measuring_lock.py run -- python3 "$E2E" run --engine kat --suite "$SUITE" \
   --thinking off --variant "$V" --task-timeout 375 ${ROW_TASKS:+--tasks "$ROW_TASKS"} --work "$W" --out "$S/$N.run.json" > "$S/$N.log" 2>&1
r=$?
stamp "end $N rc $r"
grep "^e2e1:" "$S/$N.log" | tee -a "$S/queue.log"
[ "$r" = 75 ] && { stamp "lock taken between the check and the run: wait again"; exec "$0" "$@"; }
infra=$(python3 -I -c '
import json,sys
try: d=json.load(open(sys.argv[1]))
except Exception as e: print("no record"); sys.exit()
bad=[]
if d.get("proxy_failures"): bad.append("proxy_failures")
if any(t.get("skipped") for t in d["tasks"]): bad.append("skipped")
if any(any(u.get("http_status")!=200 for u in t.get("turns",[])) for t in d["tasks"]): bad.append("http_non200")
if any(t.get("outside_connects") or not t.get("strace_present",True) for t in d["tasks"]): bad.append("sandbox")
print(",".join(bad))' "$S/$N.run.json")
echo "== infra '$infra'" | tee -a "$S/queue.log"
[ "$r" = 0 ] && [ -z "$infra" ] && { mv "$S/$N.run.json" "$S/$N.json"; exit 0; }
echo "== $N: infrastructure failure (rc $r, $infra); the record stays as $N.run.json" | tee -a "$S/queue.log"
exit 1
