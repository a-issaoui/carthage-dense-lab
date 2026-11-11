"""G208 stage-1 v2 ledger: the final KV8V allocation order (CPU only, reads the .cbin header).
Order = BptsEngine::init's, with the KV group replaced by 3 slabs (K fp16, V int8, V scales fp16) and the DT1
scratch + tickets appended LAST (after the draft vocabulary), as the V1 / GER / G221 'LAST' convention."""
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, "/home/anarchy/Dev/nvidia/tools")
import vram_model_bpts as vm
M = "/home/anarchy/Dev/nvidia/models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
MIB = 2**20
_H = vm.header(M); vm.header = lambda p: _H; h = _H; c = h["config"]; KVH, D, L, NH = c["kv_heads"], c["head_dim"], c["layers"], c["heads"]
orig = vm.allocations
MAXR = 16
def mk(P, fmt):
    def f(h, max_len, slots, lo, stream_layers=0, dvocab_n=None):
        g, cached = orig(h, max_len, slots, lo, stream_layers, dvocab_n)
        rows = KVH * max_len * slots          # cache rows per layer
        if fmt == "kv8v":
            g["kv"] = [L * rows * D * 2, L * rows * D, L * rows * (D // 32) * 2]
            g["dt1"] = [MAXR * NH * P * (2 + D) * 4, MAXR * KVH * 4]   # dt1_scratch_floats(H, P) per row, KVH tickets per row
        return g, cached
    return f
OFF = 3567.8 - vm.predict(M, 10240, 1, 0.0)["process_mib_exact"]   # measured after-load minus the model at 10,240
print("model at 10,240 LO0 =", round(vm.predict(M, 10240, 1, 0.0)["process_mib_exact"], 1), "OFF =", round(OFF, 2))
CAP, RES = 3600.0, 16.0
def after(n, slots, lo): return vm.predict(M, n, slots, lo)["process_mib_exact"] + OFF
def maxn(lo, slots=1, step=64, cap=CAP, res=RES):
    best = None
    for n in range(2048, 30000, 256):
        if after(n, slots, lo) + res <= cap: best = n
    if best is None: return None
    for n in range(max(2048, best - 256), best + 1024, step):
        if after(n, slots, lo) + res <= cap: best = n
    return best
for P in (1, 3, 7, 10, 14, 32):
    vm.allocations = mk(P, "kv8v")
    n64 = maxn(0.0); n1 = maxn(0.0, step=1) if P in (3, 7, 32) else None
    p = vm.predict(M, n64, 1, 0.0)
    print(f"KV8V P{P:2d} LO0 1 slot: max_len(64-step) {n64} after-load {after(n64,1,0.0):.1f} kv {p['groups_mib']['kv']} dt1 {p['groups_mib'].get('dt1')} 1-step {n1}")
vm.allocations = mk(3, "kv8v")
for n in (10240, 12288, 13504, 13568, 13632, 13696, 13760):
    p = vm.predict(M, n, 1, 0.0)
    print("KV8V P3", n, "after-load", round(after(n, 1, 0.0), 1), {k: v for k, v in p["groups_mib"].items() if v})
print("KV8V P3 LO240 1 slot max:", maxn(240.0), " 2 slots LO0 max/slot:", maxn(0.0, 2), " 2 slots LO240:", maxn(240.0, 2))
print("KV8V P3: 2 slots at 6,848:", round(after(6848, 2, 0.0), 1))
vm.allocations = orig
print("fp16 per-layer LO0 max (cap rule):", maxn(0.0), "; 2 slots:", maxn(0.0, 2))
for n in (10240, 12288, 12800, 13056):
    print("fp16 per-layer", n, "after-load", round(after(n, 1, 0.0), 1))
