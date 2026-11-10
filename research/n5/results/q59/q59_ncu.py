import csv, sys, collections
r = list(csv.reader(open(sys.argv[1])))
h, u, rows = r[0], r[1], r[2:]
ix = {k: h.index(k) for k in h}
N = ix["Kernel Name"]; T = ix["gpu__time_duration.sum"]; BW = ix["dram__bytes.sum.per_second"]
P = ix["gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"]
print("units", u[T], u[BW])
steps = [[]]
for x in rows:
    if x[N].startswith("embed_host_kernel") and steps[-1]: steps.append([])
    steps[-1].append(x)
full = [s for s in steps if s[0][N].startswith("embed_host")]
print("steps", len(steps), "full", len(full), [len(s) for s in steps])
mul = {"byte/second": 1, "Kbyte/second": 1e3, "Mbyte/second": 1e6, "Gbyte/s": 1e9, "Tbyte/second": 1e12}[u[BW]]; tm = {"nsecond": 1e-9, "us": 1e-6, "msecond": 1e-3}[u[T]]
for s in full:
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for x in s:
        k = x[N].split("(")[0].replace("void ", ""); g = agg[k]
        g[0] += 1; g[1] += float(x[T]) * tm; g[2] += float(x[BW]) * mul * float(x[T]) * tm; g[3] += float(x[P]) * float(x[T]) * tm
    tt = sum(g[1] for g in agg.values()); tb = sum(g[2] for g in agg.values())
    print(f"step: {len(s)} kernels, {tt*1e3:.2f} ms (ncu clocks), {tb/1e6:.1f} MB, {tb/tt/1e9:.1f} GB/s")
    for k, g in sorted(agg.items(), key=lambda kv: -kv[1][1])[:8]:
        print(f"  {k:40s} n {g[0]:4d} {g[1]*1e3:7.3f} ms {g[2]/1e6:8.1f} MB {g[2]/g[1]/1e9:6.1f} GB/s  {g[3]/g[1]:5.1f}% of peak")
