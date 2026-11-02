#!/usr/bin/env bash
# VRAM watchdog for the 4 GB GTX 1650. Every INTERVAL s:
#  - if total VRAM > LOG_MB: append a snapshot of the top GPU processes to LOG (so the
#    NEXT climb names the real culprit instead of guessing);
#  - if total VRAM > KILL_MB: kill the single largest NON-DESKTOP GPU process (never
#    gnome-shell/Xwayland/the compositor) to avert a desktop freeze, then cool down.
set -u
LOG="${VRAM_LOG:-$HOME/.local/state/vram-watch.log}"
LOG_MB="${VRAM_LOG_MB:-2000}"
KILL_MB="${VRAM_KILL_MB:-3600}"   # 2026-10-16 user: raised from 3400 (A1 cap -> 3600; pool 3723 MiB)
INTERVAL="${VRAM_INTERVAL:-5}"
MAXLOG=5000000   # rotate at ~5 MB
# processes we must NEVER kill (desktop/session infra)
DESKTOP='gnome-shell|Xwayland|Xorg|gdm|mutter|kwin|plasmashell|ptyxis|gnome-session|pipewire|/systemd|serve\.main|carthage'

log() { printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

# per-GPU-process table: "pid mem_mib type name..."
gpu_procs() {
  nvidia-smi 2>/dev/null | awk '
    /Processes:/{p=1} p && /[0-9]+MiB/ {
      gsub(/\|/," ");
      mem=0; for(i=1;i<=NF;i++) if($i ~ /MiB$/){mem=$i+0; brk=i}
      name=""; for(i=6;i<brk;i++) name=name (name==""?"":" ") $i;
      print $4, mem, $5, name
    }'
}

log "watchdog start (log>${LOG_MB}MiB, kill>${KILL_MB}MiB, every ${INTERVAL}s)"
cooldown=0
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  [ -z "${used:-}" ] && { sleep "$INTERVAL"; continue; }
  # rotate log if huge
  [ -f "$LOG" ] && [ "$(stat -c%s "$LOG" 2>/dev/null || echo 0)" -gt "$MAXLOG" ] && : > "$LOG"

  if [ "$used" -gt "$LOG_MB" ]; then
    log "VRAM=${used}MiB — top GPU processes:"
    gpu_procs | sort -k2 -nr | head -6 | while read -r pid mem type name; do
      log "    pid=$pid mem=${mem}MiB type=$type $name"
    done
  fi

  if [ "$used" -gt "$KILL_MB" ] && [ "$cooldown" -le 0 ]; then
    # biggest NON-desktop GPU process
    target=$(gpu_procs | grep -vE "$DESKTOP" | sort -k2 -nr | head -1)
    if [ -n "$target" ]; then
      tpid=$(echo "$target" | awk '{print $1}'); tmem=$(echo "$target" | awk '{print $2}')
      tname=$(echo "$target" | cut -d' ' -f4-)
      # Protect Carthage inference server — nvidia-smi shows it as "python3"
      # so check the full cmdline via /proc before pulling the trigger
      fullcmd=$(cat /proc/"$tpid"/cmdline 2>/dev/null | tr '\0' ' ')
      if echo "$fullcmd" | grep -qE "serve\.main|carthage|8097"; then
        log "!!! VRAM=${used}MiB > ${KILL_MB} — pid=$tpid is Carthage serve (${tmem}MiB) — PROTECTED, skipping"
      else
        # 2026-11-02 (TOCTOU fix): the total above and the process list are separate samples - a culprit that exits
        # between them left a bystander as the "largest" (it SIGTERMed a 56 MiB pytest while a 416 MiB process had
        # just released its memory). Re-check right before the kill: the total still over the line, the target still
        # on the GPU, its command line unchanged - else nothing is killed.
        now=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
        still=$(gpu_procs | awk -v p="$tpid" '$1 == p')
        nowcmd=$(cat /proc/"$tpid"/cmdline 2>/dev/null | tr '\0' ' ')
        if [ -z "${now:-}" ] || [ "$now" -le "$KILL_MB" ] || [ -z "$still" ] || [ "$nowcmd" != "$fullcmd" ]; then
          log "--- VRAM=${used}MiB > ${KILL_MB} cleared before the kill (now ${now:-?}MiB; pid=$tpid $( [ -n "$still" ] && echo still on the GPU || echo gone)) — NOT killing"
        else
          log "!!! VRAM=${used}MiB > ${KILL_MB} (rechecked ${now}MiB) — SAFETY-KILL pid=$tpid (${tmem}MiB) $tname"
          kill -TERM "$tpid" 2>/dev/null; sleep 3; kill -KILL "$tpid" 2>/dev/null
          cooldown=6   # ~30s cooldown (6 * 5s) before another kill
        fi
      fi
    else
      log "!!! VRAM=${used}MiB > ${KILL_MB} but only desktop procs on GPU — NOT killing"
    fi
  fi
  [ "$cooldown" -gt 0 ] && cooldown=$((cooldown-1))
  sleep "$INTERVAL"
done
