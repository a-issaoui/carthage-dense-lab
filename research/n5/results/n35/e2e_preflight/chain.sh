#!/usr/bin/env bash
# Stage 7 preflight chain, run whole under one hold of the measuring lock:
#   python3 tools/measuring_lock.py run -- bash research/n5/results/n35/e2e_preflight/chain.sh
# 1. probe_server.py (KAT up through the harness, metrics, a two-turn restore); 2. evolve.py's baseline arm on the
# three dry tasks; 3. one search row on the dry set, only if the chain has used less than SEARCH_IF_UNDER_S so far
# (the preflight's GPU budget is about 75 min [estimate]). Scoring runs after, outside the lock (CPU only).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../../.." && pwd)"
E="$root/research/n5/results/n36/evolve"
W=/var/tmp/carthage-e2e
VARIANT="${VARIANT:-nohdr,run,short,terse}"  # the KAT reference rows' variant (n34/qd/e2e2_kat_k6.json)
SEARCH_IF_UNDER_S="${SEARCH_IF_UNDER_S:-2520}"
export E2E1_SERVER="$here/kat_server.sh"
# 1,050 blocks of 1.594 MiB [calc]: the 1,058 the elastic fit holds at the full window less 8, so the fixed layout lands
# about 13 MiB under the cap less the reserve (refused_startup.log: the auto fit overshoots by 1.8 MiB)
export KAT_EXPERT_GPU_MB="${KAT_EXPERT_GPU_MB:-1674}"
cd "$root"
t0=$(date +%s)
stamp() { echo "$(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg) avail_gib $(free -g | awk '/Mem/{print $7}') -- $*"; }
stamp "chain start, git $(git rev-parse --short HEAD)"
avail=$(free -g | awk '/Mem/{print $7}'); disk=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
if [ "$avail" -lt 19 ] || [ "$disk" -lt 20 ]; then stamp "refused: available RAM ${avail} GiB (< 19) or /var/tmp ${disk} GB (< 20)"; exit 3; fi
stamp "probe"
python3 "$here/probe_server.py" --work "$W/probe" --out "$here/probe_server.json"; rc=$?; stamp "probe rc $rc"
[ "$rc" -eq 0 ] || { stamp "stop: the probe failed, the rows would fail the same way"; exit 4; }
stamp "baseline dry"
python3 "$E/evolve.py" run --arm baseline --engine 30b --set dry --variant "$VARIANT" --config "$E/config.json" \
    --work "$W/base_dry" --out "$here/base_dry.json"; stamp "baseline rc $?"
el=$(( $(date +%s) - t0 ))
if [ "$el" -lt "$SEARCH_IF_UNDER_S" ]; then
    stamp "search dry (elapsed ${el} s)"
    python3 "$E/evolve.py" run --arm evolve --engine 30b --set dry --variant "$VARIANT" --config "$E/config.json" \
        --work "$W/search_dry" --out "$here/search_dry.json"; stamp "search rc $?"
else
    stamp "search dry skipped: elapsed ${el} s >= ${SEARCH_IF_UNDER_S} s"
fi
stamp "chain end, $(( $(date +%s) - t0 )) s"
