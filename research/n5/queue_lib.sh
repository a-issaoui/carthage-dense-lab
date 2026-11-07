# shellcheck shell=bash disable=SC2034  # L, st and ql_rc are read by the sourcing queue
# N5 E43 / E44: the shared queue library. A queue sets R (its results dir, created by the queue) and LOG, then sources
# this file: `. research/n5/queue_lib.sh`. It replaces the inline copies queues 19-24b carried (H: one implementation).
#   stamp NAME                 one queue-log line: commit, tracked changes, load average, binary hashes (N5 G40)
#   step NAME LOGFILE CMD...   stamp, run CMD into $R/LOGFILE, log its rc and last line; a failure sets st=1
#                              (sticky: the queue's rc); ql_rc = this step's own rc, which a correctness gate reads
#                              (N5 E78: queue 43's failed D20 drill stopped it at the release gate, which had passed)
#   T STEP [--default S]       the step's timeout (tools/step_timeout.py, E29)
#   bench CMD...               run CMD and print its JSON output path (E36); wraps the lock, never the reverse (E38)
#   idle                       wait up to 10 min for no compute process on the GPU (G153); 1 if busy or the probe fails
#   settle                     before a timed row: wait up to 10 min for the 1-minute load average to fall below the
#                              preflight's idle value + 1 (one runnable process above idle); logs the wait, or
#                              'disturbed' and returns 1 if it never fell (E67)
#   $QL_AREA                   the inventory tests every queue's CPU area step starts with (E65: a hand-picked list
#                              dropped test_knobs.py)
#   preflight [--models "a b"] [--kernels TAG] [--wait-s N]
#                              refuse (exit 1) unless: queue_lint passes on $0 (E38); no changed, untracked (E43) or
#                              ignored source file outside results / reports; the build stamps match; test_dt1_ref is
#                              fresh; the GPU lock is the one shared with the original tree (E44); each named model
#                              matches research/n5/models.sha256 (E40); the kernels equal release TAG's; and no foreign
#                              compute process holds the GPU (G39, waiting up to --wait-s, default 2 h).
# Every check writes its refusal to $LOG and exits; nothing here starts a GPU process.

L="python3 tools/measuring_lock.py run --"; st=0; ql_rc=0
BINS="build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/carthage-bpts"
QL_MODELS=research/n5/models.sha256
QL_DEFAULT_LOCKDIR="$HOME/.cache/carthage/measuring"
QL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
QL_AREA="tests/test_knobs.py tests/test_dispatch_table.py tests/test_fixes_register.py tests/test_launch_table.py"
QL_IDLE_LOAD=""

settle() {  # the 1-minute average decays e-fold per minute: 9 -> 1 in ~2.2 min, so 10 min covers a racecheck's tail
  local limit t0=$SECONDS l
  limit=$(awk -v l="${QL_IDLE_LOAD:-0}" 'BEGIN { print l + 1 }')
  while :; do
    l=$(cut -d' ' -f1 /proc/loadavg)
    awk -v l="$l" -v m="$limit" 'BEGIN { exit !(l < m) }' && break
    [ $((SECONDS - t0)) -lt 600 ] || { echo "   settle: load $l still >= $limit after 600 s: the next row is disturbed" >> "$LOG"; return 1; }
    sleep 15
  done
  echo "   settle: load $l < $limit after $((SECONDS - t0)) s" >> "$LOG"
}

stamp() { echo "== $(date '+%F %T') $1 | git $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | wc -l) tracked changes | load $(cut -d' ' -f1-3 /proc/loadavg) | $(sha256sum build/carthage-native build/libcarthage_dense.so build/libcarthage_bpts.so build/carthage-server build/test_dt1_ref | awk '{printf "%s=%s ", $2, substr($1,1,12)}')" >> "$LOG"; }
step() { local name=$1 log=$2; shift 2; stamp "$name"; "$@" > "$R/$log" 2>&1; local r=$?; ql_rc=$r; [ $r -eq 0 ] || st=1; echo "   rc=$r $(grep -v '^POWER' "$R/$log" | tail -1 | cut -c1-200)" >> "$LOG"; }
T() { python3 tools/step_timeout.py "$@" 2>> "$R/timeouts.log" || echo none; }  # "none": timeout refuses (rc 125)
bench() { "$@"; local r=$?; echo "-> ${*: -1}"; return $r; }

ql_pids() { timeout 60 python3 -c "import sys; sys.path.insert(0, 'tools'); import gpu_probe; print(' '.join(map(str, gpu_probe.compute_pids())))"; }

idle() {  # G153: a killed step's orphan must not overlap the next one; a hung or failed probe counts as busy
  local i f
  for i in $(seq 120); do
    f=$(ql_pids) || { echo "   GPU probe failed or hung (counted as busy)" >> "$LOG"; return 1; }
    [ -z "$f" ] && return 0; sleep 5
  done
  echo "   GPU still busy after 10 min: $f" >> "$LOG"; return 1
}

ql_refuse() { echo "   REFUSED: $*" >> "$LOG"; exit 1; }

# each check is its own function so tests/test_queue_lib.py can run it alone
ql_check_tree() {  # tools/tree_check.py: NUL-delimited paths, a git failure refuses (Codex lib r1 #2 / #3 / #7)
  local o
  o=$(python3 "$QL_ROOT/tools/tree_check.py" 2>&1) || ql_refuse "the tree is not its commit (E43): $(echo $o)"
}
ql_check_lock() {  # E44: ~/Dev/gpu's lock uses the same default; another directory would split the lock silently
  local got want
  [ -n "${CARTHAGE_LOCKDIR+x}" ] || return 0
  got=$(realpath -m -- "$CARTHAGE_LOCKDIR") && want=$(realpath -m -- "$QL_DEFAULT_LOCKDIR") && [ -n "$got" ] ||
    ql_refuse "CARTHAGE_LOCKDIR=$CARTHAGE_LOCKDIR could not be resolved (E44)"  # Codex lib r1 #6
  [ "$got" = "$want" ] ||
    ql_refuse "CARTHAGE_LOCKDIR=$CARTHAGE_LOCKDIR is not the lock shared with the original tree ($QL_DEFAULT_LOCKDIR) (E44)"
}
ql_check_models() {  # $1: model names (no .cbin); each must have a pinned hash and match it
  local m want got
  [ -n "${M:-}" ] || ql_refuse "preflight --models: M (the models directory) is not set (E83)"
  for m in $1; do
    want=$(awk -v f="$m.cbin" '$2 == f {print $1}' "$QL_MODELS")
    [ -n "$want" ] || ql_refuse "$m has no pinned sha256 in $QL_MODELS (E40)"
    got=$(sha256sum "$M/$m.cbin" 2>/dev/null | cut -d' ' -f1)
    [ "$got" = "$want" ] || ql_refuse "$M/$m.cbin is not the pinned model ($want) (E40)"
  done
}
ql_check_build() {
  local b o
  for b in $BINS; do o=$(python3 tools/src_stamp.py check "$b" 2>&1) || ql_refuse "$b: $o"; done
  # N5 E82 / E85: the reference binaries by their content stamps too (mtimes move on a checkout that rewrites the same
  # content); the GEMV ones gate every quantised linear (tests/test_gemv_nc_exact.py, tests/test_hb_exact.py)
  for b in build/test_dt1_ref build/test_gemv_ref build/test_hb_ref; do
    o=$(python3 tools/src_stamp.py check "$b" 2>&1) || ql_refuse "$b: $o"
  done
}

ql_wait_idle() {  # $1 seconds: probe at once, sleep <= 30 s between probes, probe once more at the deadline (Codex lib r1 #1 / #5)
  local wait_s=$1 deadline f n=0
  [[ "$wait_s" =~ ^[0-9]+$ ]] || ql_refuse "preflight: --wait-s must be a whole number of seconds, not '$wait_s'"
  wait_s=$((10#$wait_s))  # Codex lib r2 #3: "08" is not octal here
  deadline=$((SECONDS + wait_s))
  while :; do
    f=$(ql_pids) || ql_refuse "the GPU probe failed or hung (a failed probe is not an idle GPU)"
    [ -z "$f" ] && return 0
    [ $n -eq 0 ] && echo "   waiting for foreign GPU processes: $f" >> "$LOG"; n=$((n + 1))
    [ $SECONDS -lt $deadline ] || ql_refuse "foreign GPU processes after $wait_s s: $f"  # G39
    sleep $(( deadline - SECONDS < 30 ? deadline - SECONDS : 30 ))
  done
}

preflight() {
  local models="" kernels="" wait_s=7200 o
  while [ $# -gt 0 ]; do
    case $1 in
      --models|--kernels|--wait-s) [ $# -ge 2 ] || ql_refuse "preflight: $1 needs a value"  # Codex lib r1 #4
        case $1 in --models) models=$2 ;; --kernels) kernels=$2 ;; --wait-s) wait_s=$2 ;; esac; shift 2 ;;
      *) ql_refuse "preflight: unknown option $1" ;;
    esac
  done
  stamp "preflight"
  QL_IDLE_LOAD=$(cut -d' ' -f1 /proc/loadavg)
  o=$(python3 tools/queue_lint.py "$0" 2>&1) || ql_refuse "$o"
  ql_check_tree
  ql_check_lock
  ql_check_build
  ql_check_models "$models"
  [ -z "$kernels" ] || { o=$(python3 tools/release_gate.py kernels "$kernels" 2>&1) || ql_refuse "the kernels differ from release $kernels: $(echo "$o" | head -3)"; }
  ql_wait_idle "$wait_s"
  echo "   preflight OK: clean tree at $(git rev-parse --short HEAD), queue_lint clean, shared lock, models pinned (${models:-none}), $(echo $BINS | wc -w) stamps match, kernels: ${kernels:-not compared}, GPU idle" >> "$LOG"
}
