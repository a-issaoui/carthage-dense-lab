import json, struct, sys, zlib, lzma, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, zstandard
P = sys.argv[1]
f = open(P, 'rb'); assert f.read(8) == b'CBIN0001'
n = struct.unpack('<Q', f.read(8))[0]; H = json.loads(f.read(n)); base = 16 + n
T = H['tensors']; L = H['linears']
mm = np.memmap(P, dtype=np.uint8, mode='r')
def raw(name):
    t = T[name]; o = t['offset']
    # offsets: try relative to data start; verify alignment heuristically below
    return mm[base_off + o: base_off + o + t['nbytes']]
# figure out the data base: offsets start at 0 -> data begins after header (maybe aligned)
first = min(t['offset'] for t in T.values())
end = max(t['offset'] + t['nbytes'] for t in T.values())
size = os.path.getsize(P)
base_off = -(-base // 256) * 256
assert base_off + end <= size
print("hdr", n, "data base", base_off, "file", size, "end", end, file=sys.stderr)
tot = {}
for k, t in T.items():
    s = k.rsplit('.', 1)[-1]; tot[s] = tot.get(s, 0) + t['nbytes']
print("bytes by suffix [calc]:", {k: v for k, v in sorted(tot.items(), key=lambda x: -x[1])})
print("total", sum(tot.values()))

def decode(name, N, K):
    lo = np.asarray(raw(name + '.lo')).reshape(K // 64, N // 32, 16, 16)  # c, nb, g, j
    a = np.empty((K // 64, N // 32, 16, 4, 32), np.uint8)               # c nb g i col
    for i in range(4):
        a[..., i, :16] = (lo >> i) & 1
        a[..., i, 16:] = (lo >> (4 + i)) & 1
    lsb = a.transpose(0, 2, 3, 1, 4).reshape(K, N)                      # k = c*64+g*4+i, n = nb*32+col
    hi = np.asarray(raw(name + '.hi')).view(np.uint32).reshape(K // 32, 3, N)
    top = np.empty((K // 32, 32, N), np.uint8)
    for kk in range(32):
        j, b = kk // 4, kk % 4
        w = hi[:, 0] if j < 4 else hi[:, 1]
        u = (w >> (8 * b + 2 * (j % 4))) & 3
        v = (hi[:, 2] >> (8 * b + j)) & 1
        top[:, kk] = (2 * u + v).astype(np.uint8)
    return lsb, top.reshape(K, N), lo

def Hb(p):
    p = np.clip(p, 1e-12, 1 - 1e-12); return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
def Hcond(ctx, x, nctx):
    c = np.bincount(ctx.ravel().astype(np.int64) * 2 + x.ravel(), minlength=2 * nctx).reshape(nctx, 2).astype(float)
    tot = c.sum(1); m = tot > 0
    return float((tot[m] * Hb(c[m, 1] / tot[m])).sum() / tot.sum()), c

layers = [0, 7, 14, 21, 27]; projs = ['q', 'k', 'v', 'o', 'gate', 'up', 'down']
agg = {}
def acc(key, v, w):
    s = agg.setdefault(key, [0.0, 0]); s[0] += v * w; s[1] += w
topc = np.zeros((8, 2))
for l in layers:
    for p in projs:
        nm = f'layers.{l}.{p}'; meta = L[nm]; N, K, g = meta['n'], meta['k'], meta['group']
        lsb, top, lo = decode(nm, N, K)
        W = lsb.size; p1 = lsb.mean(); h0 = float(Hb(p1))
        # per group of 128 along k (per column)
        pg = lsb.reshape(K // g, g, N).mean(1); hg = float(Hb(pg).mean())
        h_top, c = Hcond(top, lsb, 8); topc += c
        h_k, _ = Hcond(lsb[:-1], lsb[1:], 2)           # previous along input dim k
        h_n, _ = Hcond(lsb[:, :-1], lsb[:, 1:], 2)     # previous along output dim n
        h_tk, _ = Hcond(top[1:] * 2 + lsb[:-1], lsb[1:], 16)
        h_tkn, _ = Hcond((top[1:, 1:] * 2 + lsb[:-1, 1:]) * 2 + lsb[1:, :-1], lsb[1:, 1:], 32)
        rb = lo.tobytes()
        zl = len(zlib.compress(rb, 9)) / len(rb)
        zs = len(zstandard.ZstdCompressor(level=19).compress(rb)) / len(rb)
        sub = rb[:2 << 20]; lz = len(lzma.compress(sub, preset=9)) / len(sub)
        row = dict(p1=p1, h0=h0, hgrp=hg, h_top=h_top, h_k=h_k, h_n=h_n, h_topk=h_tk, h_topkn=h_tkn, zlib=zl, zstd=zs, lzma=lz)
        print(nm, N, K, ' '.join(f'{k}={v:.4f}' for k, v in row.items()), 'pg_std=%.4f pg_min=%.3f pg_max=%.3f' % (pg.std(), pg.min(), pg.max()), flush=True)
        for k, v in row.items(): acc(k, v, W); acc(p + ':' + k, v, W)
        del lsb, top, lo
print("WEIGHTED over sample:", ' '.join(f'{k}={v[0]/v[1]:.4f}' for k, v in agg.items() if ':' not in k))
for p in projs:
    print(p, ' '.join(f'{k.split(":")[1]}={v[0]/v[1]:.4f}' for k, v in agg.items() if k.startswith(p + ':')))
print("P(lsb=1 | top3) [top3: count, p1]:", [(t, int(topc[t].sum()), round(topc[t, 1] / max(topc[t].sum(), 1), 4)) for t in range(8)])
