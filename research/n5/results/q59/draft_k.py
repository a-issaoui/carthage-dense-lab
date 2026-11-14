import sqlite3, sys, bisect, collections
c = sqlite3.connect(sys.argv[1])
nv = c.execute("select n.start,n.end,coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id "
               "where coalesce(n.text,s.value) in ('bpts.pass','bpts.draft') order by n.start").fetchall()
passes = [r for r in nv if r[2] == 'bpts.pass']
groups = [[passes[0]]]
for p in passes[1:]:
    if p[0] - groups[-1][-1][1] > 2e8: groups.append([p])
    else: groups[-1].append(p)
k3 = [p for g in groups[23:34] for p in g]
lo, hi = k3[0][0], k3[-1][1]
drafts = [r for r in nv if r[2] == 'bpts.draft' and lo <= r[0] <= hi]
ks = c.execute("select k.start,k.end,s.value,k.graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id "
               "where k.start between ? and ? order by k.start", (lo, hi + int(1e9))).fetchall()
st = [k[0] for k in ks]
by = collections.Counter(); cnt = collections.Counter(); wall = busy = 0; ingraph = 0; n = 0
for d in drafts:
    i = bisect.bisect_left(st, d[0]); first = last = None
    while i < len(ks) and ks[i][0] < d[1]:
        k = ks[i]; by[k[2]] += k[1] - k[0]; cnt[k[2]] += 1; busy += k[1] - k[0]; ingraph += k[3] is not None
        first = first or k[0]; last = k[1]; n += 1; i += 1
    if first: wall += last - first
print(f"K3 passes {len(k3)}, draft ranges {len(drafts)}, kernels {n} (in graph {ingraph}); per draft range: "
      f"GPU span {wall/len(drafts)/1e6:.2f} ms, kernel busy {busy/len(drafts)/1e6:.2f} ms, gaps {(wall-busy)/len(drafts)/1e6:.2f} ms, "
      f"NVTX wall {sum(d[1]-d[0] for d in drafts)/len(drafts)/1e6:.2f} ms")
for name, t in by.most_common(14):
    print(f"{t/len(drafts)/1e6:7.3f} ms/range  {cnt[name]/len(drafts):6.1f} launches/range  {t/cnt[name]/1e3:8.1f} us avg  {name}")
