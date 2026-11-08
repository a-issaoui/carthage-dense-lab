#!/usr/bin/env python3
"""N5 G139 (Phase C): queue 49's read-out of build/g139_body.

  python3 tools/g139_summary.py sass TOY ENGINE        rc 1 unless the toy's graph-arm GEMVs (qgemv2_kernel /
                                                             qgemv2_pf_kernel) are SASS-identical to the engine's symbols
  python3 tools/g139_summary.py chain OUT LOG [LOG ...] per model (LOG: g139_body_MODEL_RUN.log), over its runs:
                                                             the graph's ms, each persistent arm's best ms, the gate
For each model the medians over runs of: the graph's ms; per arm (sync / split, register caps), its best ms over the
residencies; the barrier cost of the best arm = (stages - 1) x its measured us per barrier. The gate (FIXES G139,
restated by queue 43): (1) the best persistent arm beats the graph by more than its barrier cost; (2) the split barrier
overlaps: the best split arm is faster than the best sync arm."""
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_gate  # noqa: E402

# the graph arm's kernels: launch_qlinear's M = 1 variants, qgemv2_kernel<4, 1, 1> / <4, 1, 2> and qgemv2_pf_kernel<4, 1>
# (exactly these: a missing or substituted specialization would not measure the engine's selection; Codex G139 r1 #2)
ARGS = "EvPKiPKfS1_PKjPK6__halfS8_S8_PS6_"
GRAPH_KERNELS = (f"_Z13qgemv2_kernelILi4ELi1ELi1ELb0E{ARGS}iiii", f"_Z13qgemv2_kernelILi4ELi1ELi2ELb0E{ARGS}iiii",
                 f"_Z16qgemv2_pf_kernelILi4ELi1E{ARGS}iii")


def sass(toy: str, engine: str) -> list[str]:
    """The graph-arm kernels the toy lacks or whose SASS is not the engine's (empty: the toy runs the engine's code)."""
    t, e = release_gate.sass_hashes(toy), release_gate.sass_hashes(engine)
    bad = []
    for k in GRAPH_KERNELS:
        if k not in t or k not in e:
            bad.append(f"{k}: not in the {'toy' if k not in t else 'engine'}")
        elif t[k] != e[k]:
            bad.append(f"{k}: SASS differs")
    return bad


def record(log: str) -> dict:
    return next(json.loads(s) for s in open(log) if s.startswith('{"mode": "chain"'))


def model(recs: list[dict]) -> dict:
    stages = recs[0]["stages"]
    arms = sorted({p["arm"] for p in recs[0]["persistent"]})
    best = {}
    for a in arms:  # per run the arm's fastest residency, then the median over runs
        per_run = [min((p for p in r["persistent"] if p["arm"] == a), key=lambda p: p["ms"]) for r in recs]
        best[a] = {"ms": st.median(p["ms"] for p in per_run), "blocks_per_sm": per_run[0]["blocks_per_sm"],
                   "us_per_barrier": st.median(p["us_per_barrier"] for p in per_run),
                   "share": st.median(p["share"] for p in per_run)}
    graph = st.median(r["graph"]["ms"] for r in recs)
    top = min(best, key=lambda a: best[a]["ms"])
    barrier_us = (stages - 1) * best[top]["us_per_barrier"]
    saving_us = (graph - best[top]["ms"]) * 1e3
    sync = min(v["ms"] for a, v in best.items() if a.startswith("sync"))
    split = min(v["ms"] for a, v in best.items() if a.startswith("split"))
    return {"runs": len(recs), "stages": stages, "graph_ms": graph, "graph_share": st.median(r["graph"]["share"] for r in recs),
            "arms": best, "best_arm": top, "best_ms": best[top]["ms"], "saving_us": saving_us, "barrier_cost_us": barrier_us,
            "gate_beats_graph_by_more_than_barriers": int(saving_us > barrier_us), "gate_split_overlaps": int(split < sync),
            "split_over_sync": split / sync}


def chain(out: str, logs: list[str]) -> dict:
    by: dict[str, list[dict]] = {}
    for log in logs:
        m = re.match(r"g139_body_(.+)_\d+\.log$", Path(log).name)
        if not m:
            raise SystemExit(f"g139_summary: {log}: not g139_body_MODEL_RUN.log")
        by.setdefault(m.group(1), []).append(record(log))
    rep = {k: model(v) for k, v in sorted(by.items())}
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def main(argv: list[str]) -> int:
    if argv[:1] == ["sass"] and len(argv) == 3:
        bad = sass(argv[1], argv[2])
        print("\n".join(bad) or "g139_summary: the toy's graph-arm GEMVs are SASS-identical to the engine's")
        return 1 if bad else 0
    if argv[:1] == ["chain"] and len(argv) >= 3:
        for k, v in chain(argv[1], argv[2:]).items():
            print(f"{k}: graph {v['graph_ms']:.4f} ms, best {v['best_arm']} {v['best_ms']:.4f} ms, saving "
                  f"{v['saving_us']:.1f} us vs barriers {v['barrier_cost_us']:.1f} us, split / sync {v['split_over_sync']:.4f}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
