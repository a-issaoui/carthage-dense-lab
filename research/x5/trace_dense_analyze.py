"""Dense-engine trace analysis (research/x5/PLAN.md tracer): from an nsys export taken with --cuda-graph-trace=node
(kernels inside CUDA graphs are then individual rows; without it a graph is one opaque unit and GPU time is
undercounted). Decode steps are the intervals between consecutive dense.graph_replay range starts after the last
dense.prefill_chunk; per step: wall, GPU busy (union of all kernels), GPU idle, the host-sync wait, and kernel time by
category. Prefill: per chunk wall and GPU busy. All times from the one nsys timeline.
  python3 research/x5/trace_dense_analyze.py OUT.sqlite"""
import re
import sqlite3
import statistics as st
import sys

CATS = [("attention", r"attention|attn|flash|decode_tiled"), ("gemv/gemm", r"qgemv|qgemm|gemv|gemm|qlinear"),
        ("norm", r"norm"), ("rope", r"rope"), ("act", r"silu|swiglu|gelu|mul_quant"), ("quant", r"quant"),
        ("argmax/head", r"argmax|logits"), ("other", r".")]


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


def main(path):
    db = sqlite3.connect(path)
    kern = db.execute("""select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k
                         join StringIds s on s.id = k.shortName order by k.start""").fetchall()
    nv = db.execute("""select e.start, e.end, coalesce(e.text, s.value) from NVTX_EVENTS e
                       left join StringIds s on s.id = e.textId where e.end is not null order by e.start""").fetchall()
    rng = lambda name: [(a, b) for a, b, t in nv if t == name]  # noqa: E731
    chunks, replays, syncs = rng("dense.prefill_chunk"), rng("dense.graph_replay"), rng("dense.host_sync")
    if not chunks or not replays:
        raise SystemExit("no dense.prefill_chunk / dense.graph_replay ranges (traced with -t cuda,nvtx?)")
    starts = [a for a, _ in replays if a > chunks[-1][1]]
    steps = list(zip(starts, starts[1:]))
    rows, cat_tot = [], {c: [] for c, _ in CATS}
    for a, b in steps:
        ks = [(max(x, a), min(y, b), n) for x, y, n in kern if y > a and x < b]
        busy = union([(x, y) for x, y, _ in ks])
        per = {c: 0 for c, _ in CATS}
        for x, y, n in ks:
            per[next(c for c, p in CATS if re.search(p, n, re.I))] += y - x
        for c in per:
            cat_tot[c].append(per[c])
        rows.append((b - a, busy, union([(max(x, a), min(y, b)) for x, y in syncs if y > a and x < b])))
    ms = lambda v: v / 1e6  # noqa: E731
    wall, busy = ms(st.median(r[0] for r in rows)), ms(st.median(r[1] for r in rows))
    idle, sync = ms(st.median(r[0] - r[1] for r in rows)), ms(st.median(r[2] for r in rows))
    print(f"decode steps {len(rows)}: wall median {wall:.3f} ms, GPU busy {busy:.3f}, GPU idle {idle:.3f}, "
          f"host-sync wait {sync:.3f}")
    print("  kernel time per step by category (median ms):",
          {c: round(ms(st.median(v)), 3) for c, v in cat_tot.items() if v and st.median(v) > 0})
    pc = [(b - a, union([(max(x, a), min(y, b)) for x, y, _ in kern if y > a and x < b])) for a, b in chunks]
    print(f"prefill chunks {len(pc)}: wall {[round(ms(w), 2) for w, _ in pc]} ms, "
          f"GPU busy {[round(ms(g), 2) for _, g in pc]}")


if __name__ == "__main__":
    main(sys.argv[1])
