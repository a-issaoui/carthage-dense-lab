import sys
sys.path.insert(0, "/home/anarchy/Dev/nvidia/tools")
import vram_model_bpts as vm
M = "/home/anarchy/Dev/nvidia/models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"
MIB = 2**20
h = vm.header(M); c = h["config"]; KVH, D, L, NH = c["kv_heads"], c["head_dim"], c["layers"], c["heads"]
orig = vm.allocations
def mk(P, slab, fp16=False):
    def f(h, max_len, slots, lo, stream_layers=0, dvocab_n=None):
        g, cached = orig(h, max_len, slots, lo, stream_layers, dvocab_n)
        kvn = KVH * max_len * D * slots
        if fp16:
            g["kv"] = [kvn * 2 * L, kvn * 2 * L] if slab else g["kv"]
        elif slab:
            g["kv"] = [kvn * 2 * L, kvn * L, (kvn // 32) * 2 * L]
        else:
            g["kv"] = sum(([kvn * 2, kvn, (kvn // 32) * 2] for _ in range(L)), [])
        if P: g["misc"] = g["misc"] + [16 * NH * P * (2 + D) * 4, max(16 * KVH, NH) * 4]
        return g, cached
    return f
OFF = 3567.8 - vm.predict(M, 10240, 1, 0.0)["process_mib_exact"]
CAP, RES = 3600, 16
def maxn(lo, slots=1):
    best = None
    for n in range(8192, 40000, 64):
        p = vm.predict(M, n, slots, lo)
        if p["process_mib_exact"] + OFF + RES <= CAP: best = (n, p)
    return best
for name, f in [("fp16 per-layer", mk(0, False, True)), ("fp16 slab", mk(0, True, True)),
                ("kv8v per-layer P4", mk(4, False)), ("kv8v slab P4", mk(4, True)), ("kv8v slab P8", mk(8, True)), ("kv8v slab P32", mk(32, True))]:
    vm.allocations = f
    for lo in (0.0, 240.0):
        b = maxn(lo)
        if b: print(f"{name:20s} LO{int(lo):3d}: max_len {b[0]:6d} model {b[1]['process_mib_exact']:.1f} after-load {b[1]['process_mib_exact']+OFF:.1f} kv {b[1]['groups_mib']['kv']} rope {b[1]['groups_mib']['rope']} misc {b[1]['groups_mib']['misc']} act {b[1]['groups_mib']['activations']} lo {b[1]['groups_mib']['lo_cache']}")
        else: print(f"{name:20s} LO{int(lo):3d}: none >= 8192")
vm.allocations = mk(4, True)
for n in (10240, 12288, 14080, 14336):
    p = vm.predict(M, n, 1, 0.0); print("slab P4", n, round(p["process_mib_exact"] + OFF, 1), p["groups_mib"])
for n in (4096, 6144, 8192):
    print("slab P4 LO240", n, round(vm.predict(M, n, 1, 240.0)["process_mib_exact"] + OFF, 1))
print("2 slots:", maxn(0.0, 2)[0])
