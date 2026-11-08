#!/bin/bash
# N5 E89 (2), queue 51: one 128-token decode at context 128 while nvidia-smi samples the SM clock and its event reasons
# every 50 ms. Usage: clocked.sh QUERY CSV MODEL.cbin. The sampler is killed however the decode ends (Codex q51 r1 #1:
# a timeout of the decode must orphan neither it nor the decode).
q=$1 csv=$2 model=$3
nvidia-smi --query-gpu="$q" --format=csv,nounits -lms 50 > "$csv" & smi=$!
dec=
trap 'kill "$smi" $dec 2>/dev/null; wait 2>/dev/null' EXIT
trap 'exit 143' TERM INT
build/carthage-native decodeprof "$model" 128 128 & dec=$!
wait "$dec"
