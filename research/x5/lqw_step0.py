"""X5 L-QW step 0 (CPU, an existing quiet depth-0 nsys export): what fills each bpts.wait_quant range (the host
waiting for a layer's quantized input). Per wait: GPU kernel time inside it by kernel name, D2H / H2D copy time,
GPU idle inside it (no kernel or copy running), and the host gap before it (from the previous bpts.cpu_residual's end
to the wait's start: the host launching the post-residual kernels). All on nsys's one correlated clock.
  python3 research/x5/lqw_step0.py TRACE.sqlite
"""
import sqlite3
import statistics as st
import sys
from collections import defaultdict


def union(iv):
    tot, a0, b0 = 0, None, None
    for a, b in sorted(iv):
        if b0 is None or a > b0:
            if b0 is not None:
                tot += b0 - a0
            a0, b0 = a, b
        else:
            b0 = max(b0, b)
    return tot + (b0 - a0 if b0 is not None else 0)


db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("SELECT id, value FROM StringIds"))
rng = defaultdict(list)
for s, e, t, tid in db.execute("SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL"):
    rng[t if t else names.get(tid)].append((s, e))
waits, resid = sorted(rng["bpts.wait_quant"]), sorted(rng["bpts.cpu_residual"])
passes = sorted(rng["bpts.pass"])
kern = [(s, e, names.get(n, "?")) for s, e, n in db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")]
cp = [(s, e, k) for s, e, k in db.execute("SELECT start, end, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY")]
kern.sort(); cp.sort()
print(f"{len(passes)} passes, {len(waits)} waits ({len(waits) / max(1, len(passes)):.1f} per pass), {len(resid)} residuals")
import bisect
ks = [k[0] for k in kern]; cs = [c[0] for c in cp]
by_name, idle, copy_t, gap, wl = defaultdict(float), [], [], [], []
for a, b in waits:
    wl.append(b - a)
    i = max(0, bisect.bisect_left(ks, a) - 64)
    iv = []
    while i < len(kern) and kern[i][0] < b:
        s, e, n = kern[i]
        if e > a:
            o = min(e, b) - max(s, a); by_name[n] += o; iv.append((max(s, a), min(e, b)))
        i += 1
    j = max(0, bisect.bisect_left(cs, a) - 16); civ = []
    while j < len(cp) and cp[j][0] < b:
        s, e, k = cp[j]
        if e > a:
            civ.append((max(s, a), min(e, b)))
        j += 1
    copy_t.append(union(civ))
    idle.append((b - a) - union(iv + civ))
    r = bisect.bisect_left([x[1] for x in resid], a) - 1
    if r >= 0 and a - resid[r][1] < 5e6:
        gap.append(a - resid[r][1])
n = max(1, len(passes))
print(f"per pass: wait {sum(wl) / n / 1e6:.2f} ms = GPU kernels {sum(by_name.values()) / n / 1e6:.2f} + copies "
      f"{sum(copy_t) / n / 1e6:.2f} + GPU idle {sum(idle) / n / 1e6:.2f} (overlap of kernels and copies counted once)")
print(f"per wait (us): median wait {st.median(wl) / 1e3:.1f}, idle {st.median(idle) / 1e3:.1f}, copies "
      f"{st.median(copy_t) / 1e3:.1f}; host gap residual-end -> wait-start median {st.median(gap) / 1e3:.1f} "
      f"(n {len(gap)}), per pass {sum(gap) / n / 1e6:.2f} ms")
print("kernel time inside waits, per pass (ms):")
for k, v in sorted(by_name.items(), key=lambda x: -x[1])[:12]:
    print(f"  {v / n / 1e6:6.2f}  {k}")

# per stage: the waits of a pass in order are 20 uncached layers x (qkv, o, gate / up, down)
stage = defaultdict(list)
pi = 0
for a, b in waits:
    while pi < len(passes) and passes[pi][1] < a:
        pi += 1
    if pi < len(passes) and passes[pi][0] <= a:
        stage[passes[pi]].append(b - a)
per = defaultdict(list)
for p, ws in stage.items():
    if len(ws) == 80:
        for i, w in enumerate(ws):
            per[("qkv", "o", "gate/up", "down")[i % 4]].append(w)
print("wait by stage (passes with 80 waits):")
for k in ("qkv", "o", "gate/up", "down"):
    v = per[k]
    if v:
        print(f"  {k:8s} median {st.median(v) / 1e3:7.1f} us, mean {sum(v) / len(v) / 1e3:7.1f} us, per pass "
              f"{sum(v) / len(stage) / 1e6:.2f} ms")
# residual time by stage too
rs = defaultdict(list)
pi = 0
for a, b in resid:
    while pi < len(passes) and passes[pi][1] < a:
        pi += 1
    if pi < len(passes) and passes[pi][0] <= a:
        rs[passes[pi]].append(b - a)
rp = defaultdict(list)
for p, ws in rs.items():
    if len(ws) == 80:
        for i, w in enumerate(ws):
            rp[("qkv", "o", "gate/up", "down")[i % 4]].append(w)
print("CPU residual by stage:")
for k in ("qkv", "o", "gate/up", "down"):
    v = rp[k]
    if v:
        print(f"  {k:8s} median {st.median(v) / 1e3:7.1f} us, per pass {sum(v) / len(rs) / 1e6:.2f} ms")
# gemv3 duration by stage: the gemv3 kernels launched right after each wait's quantize, matched by grid order
g3 = [(s, e) for s, e, n in kern if n == "gemv3_kernel"]
print(f"gemv3 kernels: {len(g3)}, {len(g3) / max(1, len(passes)):.1f} per pass, median {st.median([e - s for s, e in g3]) / 1e3:.1f} us")
