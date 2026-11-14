"""G188: summarize a GEMV per-block timeline CSV (g139_body probe build): per launch the span, the entry skew, the
block durations by phase, the tail after the median exit, and the gap to the next launch (medians over launches)."""
import csv, statistics as st, sys
rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(open(sys.argv[1]))]
grid = rows[0]["grid"]
rows.sort(key=lambda r: r["gt_entry"])
L = [rows[i:i + grid] for i in range(0, len(rows) - grid + 1, grid)]
ns_per_cyc = st.median((r["gt_exit"] - r["gt_entry"]) / max(1, r["c_exit"] - r["c_entry"]) for r in rows)
out = {k: [] for k in ("span", "skew", "block", "loop", "redwait", "tail_after_red", "exit_tail", "gap")}
for i, l in enumerate(L):
    e0 = min(r["gt_entry"] for r in l); e1 = max(r["gt_entry"] for r in l); x1 = max(r["gt_exit"] for r in l)
    out["span"].append(x1 - e0); out["skew"].append(e1 - e0)
    out["exit_tail"].append(x1 - st.median(r["gt_exit"] for r in l))
    for r in l:
        out["block"].append((r["c_exit"] - r["c_entry"]) * ns_per_cyc)
        out["loop"].append((r["c_loop"] - r["c_entry"]) * ns_per_cyc)
        out["redwait"].append((r["c_red"] - r["c_loop"]) * ns_per_cyc)
        out["tail_after_red"].append((r["c_exit"] - r["c_red"]) * ns_per_cyc)
    if i + 1 < len(L): out["gap"].append(min(r["gt_entry"] for r in L[i + 1]) - x1)
per_sm = {}
for r in L[len(L) // 2]: per_sm[r["smid"]] = per_sm.get(r["smid"], 0) + 1
print(f"{sys.argv[1].split('/')[-1]}: {len(L)} launches x {grid} blocks, ns/cycle {ns_per_cyc:.3f}, blocks per SM (one launch) "
      f"{sorted(per_sm.values())}")
for k, v in out.items():
    if v: print(f"  {k:15s} median {st.median(v)/1e3:7.2f} us   p10 {sorted(v)[len(v)//10]/1e3:7.2f}   p90 {sorted(v)[9*len(v)//10]/1e3:7.2f}")
