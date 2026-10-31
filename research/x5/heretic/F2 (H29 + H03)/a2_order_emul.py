"""F2 part (a) step 2: bit-order emulation of the W4A8 fp32 cross-group combination, three orders.

Integer group partials isum[m, g, n] are exact (float64 matmul of int8 activations x 0..15 codes, |isum| < 2^17).
Expressions copied from kernels/carthage_qlinear.cu:
  qgemv2_body (lines ~503-534): per thread ty, groups g = ty, ty+8, ...:
      acc = __fmaf_rn(xsv, __fmaf_rn(sc, (float)isum, __fmul_rn(of, as)), acc)
    then v = 0.f; for t in 0..7: v += red[t]; (bias); y = __float2half(v)
  qgemm2_kernel: per 64-k step kt in order: facc += xsv * (s * fi + off * asv)   (unpinned; fi via magic add)
  proposed class-major qgemm2: for t in 0..7 { cacc = 0; for kt = t, t+8, ...: cacc = pinned nested fma; tot += cacc }
fmaf emulation: exact float64 product, TwoSum error-free sum, correctly rounded to float32 (midpoint fix-up).
The same fma() is used in every order, so the test isolates order. Per-row arithmetic is M-independent in both kernels,
so the M in {1,17,64,512} rows are the first M rows of one 512-token computation (M only changes the sample)."""
import json, struct, sys, numpy as np
from fractions import Fraction

f32, f64 = np.float32, np.float64


def fma(a, b, c):
    a, b, c = np.asarray(a, f32), np.asarray(b, f32), np.asarray(c, f32)
    p = a.astype(f64) * b.astype(f64)                    # exact (24+24 bits)
    c64 = np.broadcast_to(c.astype(f64), p.shape)
    s = p + c64
    bb = s - p
    e = (p - (s - bb)) + (c64 - bb)                      # TwoSum: p + c == s + e exactly
    r = s.astype(f32)
    r64 = r.astype(f64)
    other = np.nextafter(r, np.where(s > r64, f32(np.inf), f32(-np.inf)).astype(f32))
    mid = (r64 + other.astype(f64)) * 0.5
    fix = (s == mid) & (e != 0)
    if fix.any():
        hi, lo = np.maximum(r, other), np.minimum(r, other)
        r = np.where(fix, np.where(e > 0, hi, lo), r)
    return r.astype(f32)


def fmul(a, b):
    return (np.asarray(a, f32).astype(f64) * np.asarray(b, f32).astype(f64)).astype(f32)  # exact product, one rounding


def self_test(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n).astype(f32); b = rng.standard_normal(n).astype(f32)
    c = (rng.standard_normal(n) * 10.0 ** rng.integers(-12, 4, n)).astype(f32)
    # crafted near-midpoint cases: c = -(a*b rounded) plus tiny tails
    c[: n // 4] = (-(a[: n // 4].astype(f64) * b[: n // 4]) + 2.0 ** -40).astype(f32)
    r = fma(a, b, c); bad = 0
    for i in range(0, n, 7):
        x = Fraction(float(a[i])) * Fraction(float(b[i])) + Fraction(float(c[i]))
        # exact correct rounding to f32 via candidates around float(x)
        g = np.float32(float(x)); cands = [np.nextafter(g, f32(-np.inf)), g, np.nextafter(g, f32(np.inf))]
        best = min(cands, key=lambda y: (abs(Fraction(float(y)) - x), int(np.array(y).view(np.uint32)) & 1))
        bad += int(best.view(np.uint32) != r[i].view(np.uint32))
    return bad


cbin = "/home/anarchy/Dev/nvidia/models/cbin/qwen2.5-1.5b-m0.cbin"
fh = open(cbin, "rb"); hd = fh.read(16); nh = struct.unpack("<Q", hd[8:16])[0]; H = json.loads(fh.read(nh))
OFF = 16 + nh; OFF += (256 - OFF % 256) % 256
MM = np.memmap(cbin, dtype=np.uint8, mode="r"); TT, LI = H["tensors"], H["linears"]


def arr(name, dt):
    e = TT[name]; return np.frombuffer(MM[OFF + e["offset"]: OFF + e["offset"] + e["nbytes"]], dtype=dt).reshape(e["shape"])


def codes(name):
    """integer codes [K, N] in 0..15 (layout of plan_evidence/joint_rank.py deq), scales/offsets fp16 -> f32 [G, N]"""
    l = LI[name]; N, K, G = l["n"], l["k"], l["group"]; assert l["bits"] == 4 and G == 64
    qw = arr(name + ".qweight", np.uint32)
    Q = np.empty((K, N), np.int8)
    for b in range(4):
        Q[b::8] = (qw >> (8 * b)) & 0xF
        Q[4 + b::8] = (qw >> (8 * b + 4)) & 0xF
    sc = arr(name + ".scales", np.float16).astype(f32).reshape(K // G, N)
    of = arr(name + ".offsets", np.float16).astype(f32).reshape(K // G, N)
    return Q, sc, of


def hadamard64(x):
    """normalized block-64 Walsh-Hadamard per chunk in fp32 (the quantizer's ROT path; same butterfly sign pattern)"""
    v = x.astype(f32).reshape(x.shape[0], -1, 64).copy(); h = 1
    while h < 64:
        v = v.reshape(v.shape[0], v.shape[1], -1, 2, h)
        a, b = v[..., 0, :].copy(), v[..., 1, :].copy()
        v[..., 0, :] = a + b; v[..., 1, :] = a - b
        h *= 2
    return (v.reshape(x.shape[0], -1, 64) * f32(0.125)).reshape(x.shape)


def quant(x):
    """per row, per 64-chunk int8 at amax/127 (quantize_chunk_warp)"""
    v = x.astype(f32).reshape(x.shape[0], -1, 64)
    amax = np.maximum(f32(1e-8), np.abs(v).max(-1)).astype(f32)
    inv = (f32(127.0) / amax).astype(f32)
    q = np.clip(np.rint(v * inv[..., None]), -127, 127).astype(np.int32)
    xs = (amax / f32(127.0)).astype(f32)
    asum = q.sum(-1).astype(np.int32)
    return q.reshape(x.shape[0], -1), xs, asum


def magic_fi(iacc):
    return ((iacc.astype(np.int32) + np.int32(0x4B400000)).view(f32) - f32(12582912.0)).astype(f32)


def run(x, name, rows):
    Q, sc, of = codes(name)
    q, xs, asum = quant(x[:rows])
    G = sc.shape[0]; N = sc.shape[1]
    Qf = Q.astype(f64)
    isum = np.empty((rows, G, N), np.int32)
    for g in range(G):
        isum[:, g, :] = np.rint(q[:, 64 * g: 64 * g + 64].astype(f64) @ Qf[64 * g: 64 * g + 64]).astype(np.int32)
    asf = asum.astype(f32)
    step_pinned = lambda g, acc, fi: fma(xs[:, g:g + 1], fma(sc[g][None], fi, fmul(of[g][None], asf[:, g:g + 1])), acc)
    # (i) qgemv2: 8 strided partials, pinned nested fma, merged t = 0..7
    v = np.zeros((rows, N), f32)
    for t in range(8):
        acc = np.zeros((rows, N), f32)
        for g in range(t, G, 8):
            acc = step_pinned(g, acc, isum[:, g, :].astype(f32))
        v = (v + acc).astype(f32)
    y1 = v.astype(np.float16)
    # (ii) today's qgemm2, sequential: (a) separate mul + add, (b) full fma contraction
    fa = np.zeros((rows, N), f32); fb = np.zeros((rows, N), f32)
    for kt in range(G):
        fi = magic_fi(isum[:, kt, :]); s = sc[kt][None]; o = of[kt][None]; xv = xs[:, kt:kt + 1]; av = asf[:, kt:kt + 1]
        inner = ((s * fi).astype(f32) + (o * av).astype(f32)).astype(f32)
        fa = (fa + (xv * inner).astype(f32)).astype(f32)
        fb = step_pinned(kt, fb, fi)
    y2a, y2b = fa.astype(np.float16), fb.astype(np.float16)
    # (iii) proposed class-major qgemm2: single class accumulator + running total, kt visited class by class
    tot = np.zeros((rows, N), f32); cacc = np.zeros((rows, N), f32); t, kt = 0, 0
    for _ in range(G):
        cacc = step_pinned(kt, cacc, magic_fi(isum[:, kt, :]))
        kt += 8
        if kt >= G:                      # class boundary: fold the class total, start the next class
            tot = (tot + cacc).astype(f32); cacc = np.zeros((rows, N), f32); t += 1; kt = t
    y3 = tot.astype(np.float16)
    assert t == 8
    u = lambda a: a.view(np.uint16)
    res = {}
    for M in (1, 17, 64, 512):
        if M > rows: continue
        sl = slice(0, M); n = M * N
        res[M] = dict(outputs=n,
                      iii_vs_i=int((u(y3[sl]) != u(y1[sl])).sum()),
                      iia_vs_i=int((u(y2a[sl]) != u(y1[sl])).sum()),
                      iib_vs_i=int((u(y2b[sl]) != u(y1[sl])).sum()),
                      iia_vs_i_fp32=int((fa[sl].view(np.uint32) != v[sl].view(np.uint32)).sum()),
                      iib_vs_i_fp32=int((fb[sl].view(np.uint32) != v[sl].view(np.uint32)).sum()),
                      iii_vs_i_fp32=int((tot[sl].view(np.uint32) != v[sl].view(np.uint32)).sum()))
    return res


if __name__ == "__main__":
    bad = self_test()
    print("fma emulation self-test vs exact Fraction rounding: mismatches", bad, "of", len(range(0, 20000, 7)))
    A = np.load(sys.argv[1])
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    out = {}
    for site, names in (("gate_up_in", ["layers.10.gate", "layers.10.up"]), ("down_in", ["layers.10.down"])):
        x = A[site].astype(np.float16).astype(f32)      # engine activations are fp16
        x = hadamard64(x)
        for nm in names:
            r = run(x, nm, rows); out[nm] = r
            for M, d in r.items():
                print(nm, "M", M, json.dumps(d),
                      "frac(ii-a!=i) %.4f%% frac(ii-b!=i) %.4f%% frac(iii!=i) %.4f%%" % (
                          100 * d["iia_vs_i"] / d["outputs"], 100 * d["iib_vs_i"] / d["outputs"], 100 * d["iii_vs_i"] / d["outputs"]),
                      flush=True)
    json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "a2_result.json", "w"), indent=1)
