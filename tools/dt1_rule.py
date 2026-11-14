#!/usr/bin/env python3
"""N5 G196: the DT1F (FP16 cache) attention schedule from a cost model - the reference for native/dt1_rule.h.

The schedule is today's two-class form: the short class (GB query heads per block, at most PMAX parts, one part per TPP
KV tiles of the row's own position) below SWITCH, the long class (the whole group, P_LONG parts) from it. It is chosen by
minimising, over contexts C on a fixed log grid (128 - 32,768), the model's time summed over the positions up to C
relative to the per-position best of the model; inputs are only the SM count, the DRAM peak, the blocks per SM of each GB
(occupancy API), H and KVH, so the same GPU and model always get the same schedule (numerics depend on P).

Model (time of one launch, us): per tile step a block costs max(its latency floor, n concurrent blocks x 32 KB / the
DRAM rate); a wave adds a start cost; the merge m0 + mp P + m GB P (m1 for GB >= 4, the shared-memory merge, else m2);
a launch constant. Coefficients fitted on research/n5/results/g196_sweep (GTX 1650) by choice regret; another GPU is
re-swept and re-fitted (`fit`), never tuned at run time.

  python3 tools/dt1_rule.py schedule SMS MEM_KHZ BUS_BITS BPS_GB1,...,BPS_GB8 H KVH   the schedule (JSON)
The C++ twin must agree bit for bit (tests/test_dt1_rule.py): same operations in the same order, strict comparisons."""
import json
import math
import sys

# compiled DT1 group sizes (kernels/carthage_decode_tiled.cu); GB values are the divisors of G among them
GBS: tuple[int, ...] = (1, 2, 4, 6, 7, 8)
TILE_BYTES = 64 * 128 * 2 * 2  # one 64-position K + V tile, fp16, head_dim 128
MAX_P = 32  # dt1_parts_long_'s cap (scratch, tickets)
MAX_TPP = 64
# 128 .. 32,768: round(64 x 2^(k / 4)) for k = 4 .. 36, part of the rule's definition (a literal, as in dt1_rule.h)
GRID = (128, 152, 181, 215, 256, 304, 362, 431, 512, 609, 724, 861, 1024, 1218, 1448, 1722, 2048, 2435, 2896, 3444, 4096, 4871, 5793, 6889, 8192, 9742, 11585, 13777, 16384, 19484, 23170, 27554, 32768)
# v1 (2026-11-09): GTX 1650 sweep research/n5/results/g196_sweep, fitted by choice regret (DRAM efficiency vs the
# 192.032 GB/s peak). Units: us, us per tile step, fractions.
COEF = {"a": 0.997572, "b": 0.679322, "s": 9.88144, "eff": 0.847785, "m0": 0.848277, "m1": 0.0718599, "c0": 3.12497,
        "dup": 0.987734, "bb": 0.875235, "m2": 0.182981, "L": 2.06766, "w2": 0.373369, "mp": 1.88578}


def launch_us(sms, peak_bpus, bps, kvh, g, t, gb, p, c=COEF):
    """Modelled time of one DT1 launch: KVH x (G / GB) x P blocks over t positions."""
    w = bps * sms
    nt = (t + 63) // 64
    p = min(p, nt)
    tpp = (nt + p - 1) // p
    left = kvh * (g // gb) * p
    tl = max(c["L"], c["a"] + c["b"] * gb) * (1.0 + c["bb"] * (bps - 1))
    tot = 0.0
    first = True
    while left > 0:
        n = min(left, w)
        left -= n
        if not first:
            tot += c["w2"]
        first = False
        dram = n * TILE_BYTES / (peak_bpus * c["eff"]) * (1.0 if gb == g else c["dup"])
        tot += c["s"] + tpp * max(tl, dram)
    merge = (c["m0"] + c["mp"] * p + (c["m1"] if gb >= 4 else c["m2"]) * p * gb) if p > 1 else 0.0
    return c["c0"] + tot + merge


def short_parts(pmax, tpp, t):
    return min(pmax, max(1, ((t + 63) // 64 + tpp - 1) // tpp))


def schedule(sms, mem_khz, bus_bits, bps_of, h, kvh):
    """bps_of: {GB: blocks per SM}. Returns None when DT1F is not eligible (G < 2 or no compiled G)."""
    if kvh < 1 or h % kvh or sms < 1 or mem_khz < 1 or bus_bits < 8:
        return None
    g = h // kvh
    if g < 2 or g not in GBS or bps_of.get(g, 0) < 1:
        return None
    peak = 2.0 * mem_khz * bus_bits / 8.0 / 1000.0  # bytes per us (DDR: two transfers a clock)
    gbs = [x for x in GBS if x <= g and g % x == 0 and bps_of.get(x, 0) >= 1]
    n = len(GRID)
    wt = [float(GRID[0])] + [float(GRID[i] - GRID[i - 1]) for i in range(1, n)]
    cost = {(gb, p): [launch_us(sms, peak, bps_of[gb], kvh, g, t, gb, p) for t in GRID] for gb in gbs
            for p in range(1, MAX_P + 1)}
    best = []
    for j in range(n):
        m = math.inf
        for gb in gbs:
            for p in range(1, MAX_P + 1):
                m = min(m, cost[(gb, p)][j])
        best.append(m)
    cb, acc = [], 0.0
    for j in range(n):
        acc += wt[j] * best[j]
        cb.append(acc)
    inv_tail = [0.0] * (n + 1)  # sum over j >= i of 1 / cb[j]
    for i in range(n - 1, -1, -1):
        inv_tail[i] = inv_tail[i + 1] + 1.0 / cb[i]
    # the long class: cl[j] = the summed time to grid point j; tail[i] = sum over j >= i of (cl[j] - cl[i - 1]) / cb[j]
    long_tail = []
    for p in range(1, MAX_P + 1):
        cl, acc = [], 0.0
        for j in range(n):
            acc += wt[j] * cost[(g, p)][j]
            cl.append(acc)
        tail = [0.0] * (n + 1)
        for i in range(n):
            base = cl[i - 1] if i > 0 else 0.0
            s = 0.0
            for j in range(i, n):
                s += (cl[j] - base) / cb[j]
            tail[i] = s
        long_tail.append(tail)
    # the short class: head[i] = sum over j < i of ps[j] / cb[j], last[i] = ps[i - 1]
    shorts = []
    for gb in gbs:
        for pmax in range(1, MAX_P + 1):
            for tpp in range(1, MAX_TPP + 1):
                ps, acc = [], 0.0
                for j, t in enumerate(GRID):
                    acc += wt[j] * cost[(gb, short_parts(pmax, tpp, t))][j]
                    ps.append(acc)
                head = [0.0] * (n + 1)
                for i in range(1, n + 1):
                    head[i] = head[i - 1] + ps[i - 1] / cb[i - 1]
                shorts.append(((gb, pmax, tpp), ps, head))
    pick = None
    for i in range(n + 1):  # the switch sits before grid point i (i = n: no long class)
        bs, bsv = None, 0.0
        if i > 0:
            for key, ps, head in shorts:
                v = head[i] + ps[i - 1] * inv_tail[i]
                if bs is None or v < bsv:
                    bs, bsv = key, v
        bl, blv = 1, 0.0
        if i < n:
            for p in range(1, MAX_P + 1):
                v = long_tail[p - 1][i]
                if p == 1 or v < blv:
                    bl, blv = p, v
        tot = (bsv + blv) / n
        if pick is None or tot < pick[0]:
            pick = (tot, bs, bl, i)
    assert pick is not None  # n >= 1: the loop ran
    tot, bs, bl, i = pick
    gb, pmax, tpp = bs if bs else (g, 1, 1)
    return {"gb_short": gb, "parts_short": pmax, "tpp_short": tpp, "switch": GRID[i] if i < n else 0,
            "parts_long": bl, "objective": tot}


def _bps(arg):
    v = [int(x) for x in arg.split(",")]
    return dict(zip(GBS, v, strict=True))


def main(argv):
    if len(argv) == 7 and argv[0] == "schedule":
        r = schedule(int(argv[1]), int(argv[2]), int(argv[3]), _bps(argv[4]), int(argv[5]), int(argv[6]))
        print(json.dumps(r))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
