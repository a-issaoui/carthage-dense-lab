# shellcheck shell=bash disable=SC2086  # $e is a list of NAME=VALUE words, split on purpose (as queue 63's run_s)
# N5 queue 64's shell helpers, sourced by research/n5/gpu_queue64.sh after queue_lib.sh (tests/test_q64_tools.py runs
# them alone). The caller sets R (the results dir), V (q63_verdict.py, for `fp`) and st (the sticky rc).
#   knobs_off            unset every engine / OpenMP knob an arm sets, so no arm inherits a stray value (Codex q64 r1 #2)
#   fresh TAG "ENV" "OUTS" ARGS...
#                        true while $R/TAG.fp equals this call's fingerprint (computed under ENV), $R/TAG.rc is 0 and
#                        every OUTS file (relative to $R) is non-empty (r1 #5); FP is left set for seal. On a miss
#                        TAG.rc and TAG.fp are deleted before the producer runs, so an interrupted rerun never
#                        revives the old record over overwritten outputs (r4 #1); the declared OUTS are deleted
#                        too, so a producer that fails early leaves nothing of the old run behind (r5 #3)
#   seal TAG RC          record RC and FP for TAG; a non-zero RC sets st=1
#   seal_timed TAG RC    seal, unless $R/TAG.disturbed exists: then the unit fails (st=1, rc 1) and any stored
#                        record is removed, so a disturbed timed row is never reused (r3 #1)
#   pm_check STATE       true only for an exact `active` / `inactive` (r1 #9: anything else is refused, never restored)
#   pm_restore STATE     set nvidia-persistenced to STATE and verify `systemctl is-active`; one retry; 1 if still not
#                        STATE (r2 #1)
#   pm_guard             install the EXIT / TERM / INT restore of $PM0: a failed restore stamps "HOST STATE NOT
#                        RESTORED" and exits 1 (the caller defines stamp)
#   pm_now               the unit's state, bounded by a timeout
#   cvd_check            refuse (stamp, 1) if CUDA_VISIBLE_DEVICES is set at all (r9 #1)
#   clocks_unlocked      true only if GPU 0's clocks are not held by an applications-clocks lock (after a locked ncu)
#   abba_fresh           true only if member_fresh (the caller's) holds for all of runs 1-4: an A B B A block is reused
#                        whole or rerun whole (r2 #3)

knobs_off() {
  unset ${!CARTHAGE_BPTS_*} ${!CARTHAGE_PF_*} ${!CARTHAGE_LO_*} CARTHAGE_DRAFT_TAU CARTHAGE_ROPE_TABLE \
    CARTHAGE_BATCH_IDS OMP_WAIT_POLICY OMP_NUM_THREADS
}

all_present() {  # r6 #1: every declared output exists and is non-empty (a loop's status is only its last test)
  local o
  for o in $1; do [ -s "$R/$o" ] || return 1; done
}

fresh() {
  local tag=$1 e=$2 outs=$3 o
  shift 3
  FP=$(env $e $V fp "$@") && [ "$(cat "$R/$tag.fp" 2> /dev/null)" = "$FP" ] &&
    [ "$(cat "$R/$tag.rc" 2> /dev/null)" = 0 ] && all_present "$outs" && return 0
  rm -f "$R/$tag.rc" "$R/$tag.fp"
  for o in $outs; do rm -f "$R/$o"; done  # r5 #3: a failed producer must not leave the old outputs to be reported
  return 1
}

seal() { echo "$2" > "$R/$1.rc"; echo "$FP" > "$R/$1.fp"; [ "$2" -eq 0 ] || st=1; }

seal_timed() {
  if [ -e "$R/$1.disturbed" ]; then rm -f "$R/$1.rc" "$R/$1.fp"; st=1; return 1; fi
  seal "$1" "$2"
}

pm_check() { case $1 in active|inactive) return 0 ;; *) return 1 ;; esac; }

# every systemctl / sudo call is bounded (the safety pass): a wedged daemon must not hang the EXIT trap
pm_now() {
  timeout --kill-after="${QL_PM_KILL:-10}s" "${QL_PM_TIMEOUT:-60}" systemctl is-active nvidia-persistenced 2> /dev/null
}

pm_restore() {
  local want=$1 cmd=stop i
  [ "$want" = active ] && cmd=start
  for i in 1 2; do
    timeout --kill-after="${QL_PM_KILL:-10}s" "${QL_PM_TIMEOUT:-60}" sudo -n systemctl "$cmd" nvidia-persistenced \
      2> /dev/null
    [ "$(pm_now)" = "$want" ] && return 0
  done
  return 1
}

pm_loud() {
  stamp "HOST STATE NOT RESTORED: nvidia-persistenced is '$(pm_now)', the start state was '$PM0': restore it by hand (rc 1)"
}

pm_guard() {
  trap 'pm_restore "$PM0" || { pm_loud; exit 1; }' EXIT
  trap 'exit 143' TERM INT
}

# r9 #1: the engine's GPU and the sampler's (`nvidia-smi -i 0`) must be one device: CUDA_VISIBLE_DEVICES set at all
# (even empty) could renumber the engine's, so the queue refuses to start
cvd_check() {
  [ -z "${CUDA_VISIBLE_DEVICES+x}" ] && return 0
  stamp "queue 64 refused: CUDA_VISIBLE_DEVICES is set ('$CUDA_VISIBLE_DEVICES'); the sampler reads physical GPU 0: unset it (rc 1)"
  return 1
}

# the safety pass: ncu's default mode locks the clocks while it profiles; a KILLed ncu cannot unlock them. True only
# if nvidia-smi reads the applications-clocks event reason as exactly "Not Active" on GPU 0 (read-only)
clocks_unlocked() {
  local v
  v=$(timeout --kill-after=10s 30 nvidia-smi -i 0 --query-gpu=clocks_event_reasons.applications_clocks_setting \
    --format=csv,noheader 2> /dev/null) || return 1
  [ "$v" = "Not Active" ]
}

abba_fresh() { local i; for i in 1 2 3 4; do member_fresh "$i" || return 1; done; }
