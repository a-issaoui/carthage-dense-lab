#!/usr/bin/env bash
# N5 G621 b: does carthage-server start KAT-Coder-V2.5-Dev under its default memory fit? One bring-up, no request:
# the server is started as the E2E harness starts it (serve_30b's flags, research/n5/results/claude_backend/e2e1/e2e1.py:708,
# with kat_server.sh's KAT arguments and no explicit expert budget: CARTHAGE_EXPERT_GPU_MB unset, the auto fit), its
# startup line is read, the server is stopped, and the line is checked against the prediction:
#   predicted [calc, native/expert_fit.h on the measured 1,897.8 MiB before the fit]: decision "serving"; 1,057 blocks
#   at max_len 24,576 (1,345 resident at the first 1,024-position step); device after load 3,583.8 MiB, at or below
#   the 3,600 MiB cap less the 16 MiB reserve (before G621: 1,058 / 1,346 and 3,585.8 MiB, refused).
# Run it whole (it takes the measuring lock itself; about 1 min of GPU, a 51.6 s load [measured, findings.json]):
#   bash research/n5/results/n35/fit/check_kat_admission.sh
# Writes results/startup.log (the server's stderr) and results/check.json here; exit 0 iff the start passes and the
# prediction holds.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../../.." && pwd)"
if [ -z "${CARTHAGE_GPU_LOCK_HELD:-}" ]; then
    exec python3 "$root/tools/measuring_lock.py" run -- bash "${BASH_SOURCE[0]}" "$@"
fi
KAT_DIR="${KAT_DIR:-/models/carthage-archive/models/KAT-Coder-V2.5-Dev}"
KAT_CBIN="${KAT_CBIN:-/models/carthage-archive/cbin-kat-dev/kat-dev.cbin}"
MAX_LEN="${MAX_LEN:-24576}"
LOAD_TIMEOUT_S="${LOAD_TIMEOUT_S:-600}"
out="$here/results"
mkdir -p "$out"
log="$out/startup.log"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
printf 'g621-admission-check-key\n' > "$work/key"
chmod 600 "$work/key"
port="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
echo "$(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg) git $(git -C "$root" rev-parse --short HEAD) -- start" >&2
env -u CARTHAGE_ROPE_TABLE -u CARTHAGE_EXPERT_GPU_MB -u CARTHAGE_NE1 -u CARTHAGE_KV_ELASTIC CARTHAGE_Q35_LAYOUT=1 \
    VRAM_KILL_MB=3600 "$root/build/carthage-server" --model-dir "$KAT_DIR" --api-key-file "$work/key" --port "$port" \
    --model-id kat-coder-v2.5-dev --rate-per-minute 0 --cbin "$KAT_CBIN" --max-len "$MAX_LEN" --reuse 512 --no-warm \
    --messages-greedy > /dev/null 2> "$log" &
pid=$!
t0=$(date +%s)
while kill -0 "$pid" 2> /dev/null && ! grep -q 'carthage-server: startup ' "$log"; do
    if [ $(( $(date +%s) - t0 )) -ge "$LOAD_TIMEOUT_S" ]; then echo "no startup line in ${LOAD_TIMEOUT_S} s" >&2; break; fi
    sleep 1
done
kill -TERM "$pid" 2> /dev/null || true
for _ in $(seq 1 30); do kill -0 "$pid" 2> /dev/null || break; sleep 1; done
kill -KILL "$pid" 2> /dev/null || true
wait "$pid" 2> /dev/null || true
echo "$(date '+%F %T') load $(cut -d' ' -f1-3 /proc/loadavg) -- stopped after $(( $(date +%s) - t0 )) s" >&2
python3 - "$log" "$out/check.json" <<'EOF'
import json, re, sys
text = open(sys.argv[1]).read()
line = next((ln for ln in text.splitlines() if ln.startswith("carthage-server: startup ")), None)
kv = re.search(r"KV: elastic in steps of (\d+) positions, (\d+) expert blocks at (\d+) positions, (\d+) at (\d+)", text)
ne1 = re.search(r"NE1: (\d+) expert blocks \(([\d.]+) MiB\)", text)
s = json.loads(line[len("carthage-server: startup "):]) if line else {}
pred = {"decision": "serving", "blocks_at_max_len": 1057, "blocks_at_first_step": 1345, "device_after_load_mib": 3583.8}
meas = {"decision": s.get("decision"), "reason": s.get("reason"), "cap_mib": s.get("cap_mib"),
        "reserve_mib": s.get("reserve_mib"), "device_before_load_mib": s.get("device_before_load_mib"),
        "device_after_load_mib": s.get("device_after_load_mib"), "expert_cache_blocks": s.get("expert_cache_blocks"),
        "kv_mode": s.get("kv_mode"), "kv_cap": s.get("kv_cap"),
        "blocks_at_first_step": int(kv[2]) if kv else None, "blocks_at_max_len": int(kv[4]) if kv else None,
        "ne1_line_blocks": int(ne1[1]) if ne1 else None}
under = (s.get("device_after_load_mib") is not None and s.get("cap_mib") is not None
         and s["device_after_load_mib"] + s["reserve_mib"] <= s["cap_mib"])
ok = (meas["decision"] == "serving" and under and meas["kv_mode"] == "elastic"
      and meas["blocks_at_max_len"] == pred["blocks_at_max_len"] and meas["blocks_at_first_step"] == pred["blocks_at_first_step"])
after = meas["device_after_load_mib"]
rec = {"what": "N5 G621 b: KAT on carthage-server under the default fit (VRAM_KILL_MB=3600, reserve 16, max_len "
               "24,576, the auto expert cache), one bring-up, no request",
       "labels": {"predicted": "calc (native/expert_fit.h on the measured 1,897.8 MiB before the fit)", "measured": "measured"},
       "predicted": pred, "measured": meas, "under_cap_less_reserve": under,
       "device_miss_mib": round(after - pred["device_after_load_mib"], 1) if after is not None else None,
       "pass": ok, "startup_line": line}
json.dump(rec, open(sys.argv[2], "w"), indent=1)
print(json.dumps(rec, indent=1))
sys.exit(0 if ok else 1)
EOF
