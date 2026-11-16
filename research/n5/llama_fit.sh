# shellcheck shell=bash
# llama_fit GGUF CAP_MIB PORT OUTDIR NGL_MAX: the largest -ngl whose device memory after load and a 64-token completion
# at -c 8192 stays within CAP_MIB (the display included), tried downwards from NGL_MAX. Sets fit (-1: none) and
# fit_tok_s (the server's own predicted tok/s at that -ngl); logs each try to OUTDIR/queue.log and OUTDIR/fit_ngl*.
# First used inline by queue n32j; shared from queue n32k on (one implementation).
llama_fit() {
    local g=$1 cap=$2 port=$3 out=$4 ngl=$5 pid ok used tok
    fit=-1; fit_tok_s=0
    while [ "$ngl" -ge 0 ]; do
        setpriv --pdeathsig TERM /usr/local/bin/llama-server -m "$g" --host 127.0.0.1 --port "$port" -c 8192 -np 1 \
            --temp 0 --seed 0 -ngl "$ngl" > "$out/fit_ngl$ngl.log" 2>&1 &
        pid=$!
        ok=0
        for _ in $(seq 600); do
            kill -0 "$pid" 2>/dev/null || break
            if curl -s -m 2 "http://127.0.0.1:$port/health" | grep -q '"ok"'; then ok=1; break; fi
            sleep 1
        done
        used=0
        if [ "$ok" = 1 ]; then
            curl -sf -m 300 "http://127.0.0.1:$port/completion" -H 'Content-Type: application/json' \
                -d '{"prompt": "def quicksort(a):", "n_predict": 64, "temperature": 0, "seed": 0}' \
                > "$out/fit_ngl$ngl.json" || ok=0
            # the server's own rate: a body without it is not a completed fit
            tok=$(python3 -I -c 'import json, sys; v = float(json.load(open(sys.argv[1]))["timings"]["predicted_per_second"]); assert 0 < v < 1e6; print("%.2f" % v)' \
                "$out/fit_ngl$ngl.json" 2>/dev/null) || ok=0
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)  # the fullest GPU
        fi
        kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
        echo "== fit ngl $ngl ok $ok device_mib $used $(date +%T)" | tee -a "$out/queue.log"
        if [ "$ok" = 1 ] && [ "$used" -le "$cap" ]; then fit=$ngl; fit_tok_s=$tok; break; fi
        ngl=$((ngl - 1))
    done
    [ "$fit" -ge 0 ] || return 1
    echo "== fit ngl $fit predicted_tok_s $fit_tok_s" | tee -a "$out/queue.log"
}

# llama_fit_moe SERVER GGUF CAP_MIB PORT OUTDIR CTX N_MAX [ARGS...] (N5 G443): every layer on the GPU (-ngl 99) and the
# routed experts of the first N layers on the CPU (--n-cpu-moe N): the smallest N whose device memory after load and a
# 64-token completion at -c CTX stays within CAP_MIB (fewer CPU layers: faster), searched down from N_MAX (every
# layer's experts on the CPU) and stopped at the first N that does not fit (a lower N only uses more). Sets fit_n (-1:
# none) and fit_tok_s; logs each try to OUTDIR/queue.log and OUTDIR/fitmoe_n*.
llama_fit_moe() {
    local srv=$1 g=$2 cap=$3 port=$4 out=$5 ctx=$6 nmax=$7 n pid ok used tok
    shift 7
    fit_n=-1; fit_tok_s=0
    for n in $(seq "$nmax" -1 0); do
        setpriv --pdeathsig TERM "$srv" -m "$g" --host 127.0.0.1 --port "$port" -c "$ctx" -np 1 --temp 0 --seed 0 \
            -ngl 99 --n-cpu-moe "$n" "$@" > "$out/fitmoe_n$n.log" 2>&1 &
        pid=$!
        ok=0
        for _ in $(seq 900); do
            kill -0 "$pid" 2>/dev/null || break
            if curl -s -m 2 "http://127.0.0.1:$port/health" | grep -q '"ok"'; then ok=1; break; fi
            sleep 1
        done
        used=0
        if [ "$ok" = 1 ]; then
            curl -sf -m 300 "http://127.0.0.1:$port/completion" -H 'Content-Type: application/json' \
                -d '{"prompt": "def quicksort(a):", "n_predict": 64, "temperature": 0, "seed": 0}' \
                > "$out/fitmoe_n$n.json" || ok=0
            tok=$(python3 -I -c 'import json, sys; v = float(json.load(open(sys.argv[1]))["timings"]["predicted_per_second"]); assert 0 < v < 1e6; print("%.2f" % v)' \
                "$out/fitmoe_n$n.json" 2>/dev/null) || ok=0
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
        fi
        kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
        echo "== fitmoe n $n ok $ok device_mib $used tok_s ${tok:-0} $(date +%T)" | tee -a "$out/queue.log"
        if [ "$ok" = 1 ] && [ "$used" -le "$cap" ]; then fit_n=$n; fit_tok_s=$tok; else break; fi
    done
    [ "$fit_n" -ge 0 ] || return 1
    echo "== fitmoe n $fit_n predicted_tok_s $fit_tok_s" | tee -a "$out/queue.log"
}
