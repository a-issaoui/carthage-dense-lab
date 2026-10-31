"""(3) cross-layer exact shared basis: numerical rank of dequantized W4 matrices (1.5B m0) and of two layers stacked.
rank([Wa; Wb]) == rank(Wa) + rank(Wb) means the row spaces share no direction at all, so no exact shared basis
can store them in fewer coefficients."""
import json, struct, numpy as np
p = "/home/anarchy/Dev/nvidia/models/cbin/qwen2.5-1.5b-m0.cbin"
f = open(p, "rb"); hd = f.read(16); n = struct.unpack("<Q", hd[8:16])[0]; h = json.loads(f.read(n))
off = 16 + n; off += (256 - off % 256) % 256
mm = np.memmap(p, dtype=np.uint8, mode="r"); t, li = h["tensors"], h["linears"]
def arr(name, dt):
    e = t[name]; return np.frombuffer(mm[off + e["offset"]: off + e["offset"] + e["nbytes"]], dtype=dt).reshape(e["shape"])
def deq(name):
    l = li[name]; N, K, G = l["n"], l["k"], l["group"]; assert l["bits"] == 4
    qw = arr(name + ".qweight", np.uint32); sc = arr(name + ".scales", np.float16).astype(np.float64).reshape(K // G, N)
    of = arr(name + ".offsets", np.float16).astype(np.float64).reshape(K // G, N)
    W = np.empty((N, K))
    for r in range(K // 8):
        w = qw[r]; g = (8 * r) // G
        for b in range(4):
            W[:, 8 * r + b] = sc[g] * ((w >> (8 * b)) & 0xF) + of[g]
            W[:, 8 * r + 4 + b] = sc[g] * ((w >> (8 * b + 4)) & 0xF) + of[g]
    return W
print([k for k in li if k.startswith("layers.0.")])
def rank(M):
    s = np.linalg.svd(M, compute_uv=False); tol = s[0] * max(M.shape) * np.finfo(np.float64).eps
    return int((s > tol).sum()), float(s[-1] / s[0])
for names in (["layers.0.q"], ["layers.0.o"], ["layers.0.q", "layers.1.q"], ["layers.0.o", "layers.14.o"],
              ["layers.0.down", "layers.1.down"]):
    names = [nm if nm in li else nm + "_proj" for nm in names]
    M = np.vstack([deq(nm) for nm in names])
    r, c = rank(M)
    print(names, M.shape, "rank", r, "of max", min(M.shape), f"s_min/s_max {c:.3e}")
