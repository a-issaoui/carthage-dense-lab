#!/usr/bin/env bash
# Stage 7 preflight (2026-11-19): KAT-Coder-V2.5-Dev on carthage-server behind the E2E harness, with no tracked file
# changed. e2e1.py has no KAT engine; its `30b` engine is the only native MoE path, so this wrapper is given as
# E2E1_SERVER and turns the 30B's command into KAT's:
#   - the arguments after the 30B's own: --model-dir / --cbin / --model-id take the last value given, so KAT's tokenizer
#     and template directory (stage 3, N5 G520) and the KAT file win; --no-warm, since the 30B command passes --warm and
#     the server refuses an explicit --warm on a family with recurrent state (native/server_main.cpp:2539); --reuse 512
#     stays: on KAT any nonzero --reuse means snapshot reuse on the R = 512 grid (stage 6 P3, 2d28c1c1);
#   - the environment: start_server drops every CARTHAGE_* variable of the caller, so CARTHAGE_Q35_LAYOUT=1 is set here,
#     and CARTHAGE_ROPE_TABLE (the 30B's RoPE sidecar, set by serve_30b past 8,192 rows) is removed: KAT computes RoPE
#     from its config. VRAM_KILL_MB=3600 (serve_30b) is kept.
# The window is E2E1_MAX_LEN_30B (24,576 by default, KAT's measured window).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../../.." && pwd)"
KAT_DIR="${KAT_DIR:-/models/carthage-archive/models/KAT-Coder-V2.5-Dev}"
KAT_CBIN="${KAT_CBIN:-/models/carthage-archive/cbin-kat-dev/kat-dev.cbin}"
# KAT_EXPERT_GPU_MB (optional): an explicit expert-cache budget (CARTHAGE_EXPERT_GPU_MB). Needed on 2026-11-19 because
# the auto fit (native/engine_load.cu:1056 expert_fit) left the device 1.8 MiB above its target, so the post-load
# admission refused KAT under the 3,600 MiB cap with any reserve (refused_startup.log). An explicit budget turns the
# elastic KV slab off (native/engine_moe.cu:782): fixed fp16 KV at the whole window plus the given cache; it needs
# CARTHAGE_NE1=1 (native/engine_load.cu:581, 588: otherwise the budget means whole GPU expert layers, refused for KAT).
extra=()
if [ -n "${KAT_EXPERT_GPU_MB:-}" ]; then extra=(CARTHAGE_EXPERT_GPU_MB="$KAT_EXPERT_GPU_MB" CARTHAGE_NE1=1); fi
exec env -u CARTHAGE_ROPE_TABLE CARTHAGE_Q35_LAYOUT=1 "${extra[@]}" "$root/build/carthage-server" "$@" \
    --model-dir "$KAT_DIR" --cbin "$KAT_CBIN" --model-id kat-coder-v2.5-dev --no-warm
