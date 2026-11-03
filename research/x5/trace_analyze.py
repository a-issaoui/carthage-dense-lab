"""X5 tracer analysis (research/x5/PLAN.md, L-PS2 step 0 (a)): per-pass metrics from an nsys export (NVTX ranges and
CUDA kernels on one correlated clock) joined with the CARTHAGE_TRACE semantic log (passes, drafts, targets).

Per pass (NVTX range bpts.pass): wall time; GPU busy = union of all kernels (every stream) inside the pass; CPU
residual time (bpts.cpu_residual ranges); GPU idle during the CPU residual; dependency waits (bpts.wait_quant,
bpts.chain_finish); overlap efficiency = (T_GPU + T_CPU - T_union) / min(T_GPU, T_CPU) with T_CPU = the CPU residual
and T_union = the union of both, all inside the pass; verified tokens (accepted + 1) per wall second. Contention needs
two runs of the same passes (e.g. CARTHAGE_PIPELINE=0 vs 2): compare the per-range medians of both reports.

  nsys profile -t cuda,nvtx -o OUT ...; nsys export --type sqlite OUT.nsys-rep
  python3 research/x5/trace_analyze.py OUT.sqlite [TRACE.jsonl]
"""
import json
import sqlite3
import statistics as st
import sys


def union(iv):
    """Total length of the union of [a, b) intervals."""
    tot, cur_a, cur_b = 0, None, None
    for a, b in sorted(iv):
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    return tot + (cur_b - cur_a if cur_b is not None else 0)


def clip(iv, a, b):
    return [(max(x, a), min(y, b)) for x, y in iv if y > a and x < b]


def ranges(db):
    q = """select e.start, e.end, coalesce(e.text, s.value) from NVTX_EVENTS e left join StringIds s on s.id = e.textId
           where e.end is not null"""
    out = {}
    for a, b, name in db.execute(q):
        if name and name.startswith("bpts."):
            out.setdefault(name, []).append((a, b))
    return out


def main(sqlite_path, trace_path=None):
    db = sqlite3.connect(sqlite_path)
    kern = [(a, b) for a, b in db.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL")]
    r = ranges(db)
    log = [json.loads(line) for line in open(trace_path)] if trace_path else []
    passes = sorted(r.get("bpts.pass", []))
    rows = []
    for i, (a, b) in enumerate(passes):
        g = clip(kern, a, b)
        c = clip(r.get("bpts.cpu_residual", []), a, b)
        tg, tc = union(g), union(c)
        tu = union(g + c)
        idle_during_cpu = tc - (tg + tc - tu)  # CPU residual time with no kernel running
        waits = {k: union(clip(r.get(k, []), a, b)) for k in ("bpts.wait_quant", "bpts.chain_finish")}
        sem = log[i] if i < len(log) else {}
        rows.append({"wall": b - a, "gpu": tg, "cpu": tc, "idle_gpu_during_cpu": idle_during_cpu,
                     "overlap_eff": (tg + tc - tu) / min(tg, tc) if min(tg, tc) > 0 else 0.0,
                     "wait_quant": waits["bpts.wait_quant"], "chain_finish": waits["bpts.chain_finish"],
                     "tokens": sem.get("accepted", 0) + 1 if sem else None, "k": sem.get("k"),
                     "chain_hit": sem.get("chain_hit")})
    if not rows:
        raise SystemExit("no bpts.pass ranges in the export (was the run traced with -t nvtx?)")
    ms = lambda v: v / 1e6  # noqa: E731 - ns -> ms
    print(f"{len(rows)} passes; semantic log rows {len(log)}")
    for key in ("wall", "gpu", "cpu", "idle_gpu_during_cpu", "wait_quant", "chain_finish"):
        v = sorted(ms(x[key]) for x in rows)
        print(f"{key:20s} median {st.median(v):7.2f} ms  p10 {v[len(v) // 10]:7.2f}  p90 {v[9 * len(v) // 10]:7.2f}")
    print(f"overlap efficiency   median {st.median(x['overlap_eff'] for x in rows):.3f}")
    if log:
        tok = sum(x["tokens"] for x in rows if x["tokens"])
        print(f"verified tokens / wall: {tok / (sum(x['wall'] for x in rows) / 1e9):.2f} tok/s; "
              f"chain hits {sum(1 for x in rows if x['chain_hit'])} / {len(rows)}")
        acc = {}
        for x in log:  # acceptance by draft position
            for p in range(x["k"]):
                acc.setdefault(p, [0, 0])
                acc[p][1] += 1
                acc[p][0] += p < x["accepted"]
        print("acceptance by position:", {p: round(a / n, 3) for p, (a, n) in sorted(acc.items())})


if __name__ == "__main__":
    main(*sys.argv[1:3])
