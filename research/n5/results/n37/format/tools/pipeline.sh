#!/bin/bash
# The format study's CPU steps, each skipped when its output exists. Starts only on a quiet host with no GPU job and
# no queue waiting for one (another agent's queues need >= 19 GiB free and earlyoom kills at 8%).
set -u
F=<scratch>/format
V=/var/tmp/kat_format
export CUDA_VISIBLE_DEVICES=
quiet() {
  python3 <repo-root>/tools/measuring_lock.py check >/dev/null 2>&1 || return 1
  pgrep -f "carthage-server|carthage-native|e2e1.py|breaker/queue.sh|tools/arms.sh|arm.sh" >/dev/null && return 1
  [ "$(free -g | awk '/Mem:/{print $7}')" -ge 22 ] || return 1
}
ok=0
while [ $ok -lt 120 ]; do if quiet; then ok=$((ok + 10)); else ok=0; fi; sleep 10; done
st() { echo "== $(date +%T) $* load $(cut -d' ' -f1-3 /proc/loadavg) avail_gib $(free -g | awk '/Mem:/{print $7}')"; }
st start
[ -f $V/calib.pt ] || { nice -n 19 python3 $F/calib.py $V/calib.pt --seqs 8 --len 2048 --threads 8 > $V/calib.log 2>&1 || { st calib failed; exit 1; }; }
st calib done
for h in full a b; do [ -f $V/imp_$h.pt ] || python3 $F/make_imp.py $V/calib.pt $V/imp_$h.pt $h; done
[ -f $V/proxy.json ] || { nice -n 19 python3 $F/proxy.py $V/imp_a.pt $V/imp_b.pt $V/proxy.json --threads 8 > $V/proxy.log 2>&1 || { st proxy failed; exit 1; }; }
st proxy done
[ -f $V/evaldry.ok ] || { Q35_THREADS=8 nice -n 19 python3 $F/evalfit.py $V/evaldry $V/imp_full.pt $F/rows_fit.json --dry > $V/evaldry.log 2>&1 && touch $V/evaldry.ok || { st evaldry failed; exit 1; }; }
st evaldry done
Q35_THREADS=8 nice -n 19 python3 $F/evalfit.py $V/evalfit $V/imp_full.pt $F/rows_fit.json > $V/evalfit.log 2>&1 || { st evalfit failed; exit 1; }
st evalfit done
