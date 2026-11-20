#!/bin/bash
# the decode ABBA alone, once the host is quiet (load < 2 for 120 s, no pytest, no GPU job)
ok=0
while [ $ok -lt 120 ]; do
  l=$(cut -d' ' -f1 /proc/loadavg)
  if awk -v l=$l 'BEGIN{exit !(l<2.0)}' && ! pgrep -f "[p]ytest" >/dev/null && python3 <repo-root>/tools/measuring_lock.py check >/dev/null 2>&1; then ok=$((ok+10)); else ok=0; fi
  sleep 10
done
cd <repo-root> && python3 tools/measuring_lock.py run -- python3 <scratch>/format/gpu_queue.py /models/carthage-archive/cbin-kat-dev/kat-dev-d8s.cbin /var/tmp/kat_format/gpu
echo rc=$?
