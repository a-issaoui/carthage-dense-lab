#!/usr/bin/env python3
"""N5 G139 (Phase C): queue 49's read-out of build/g139_body.

  python3 tools/g139_summary.py sass TOY ENGINE        rc 1 unless the toy's graph-arm GEMVs (qgemv2_kernel /
                                                             qgemv2_pf_kernel) are SASS-identical to the engine's symbols
  python3 tools/g139_summary.py chain OUT LOG [LOG ...] per model (LOG: g139_body_MODEL_RUN.log), over its runs:
                                                             the graph's ms, each persistent arm's best ms, the gate
  python3 tools/g139_summary.py stages OUT CAPDIR LOG ...  N5 G169: the toy's stages (g169_MODEL_RUN.log) against the
                                                             engine's classes in CAPDIR (queue 46's captures)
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

# the graph arm's kernels: launch_qlinear's M = 1 variants, qgemv2_kernel<B, 1, 1> / <B, 1, 2> and qgemv2_pf_kernel<B, 1>
# (exactly these: a missing or substituted specialization would not measure the engine's selection; Codex G139 r1 #2)
ARGS = "EvPKiPKfS1_PKjPK6__halfS8_S8_PS6_"
GRAPH_KERNELS = tuple(k for b in (4, 8) for k in (  # W8: N5 G169's stages mode (V at W8 on the 0.6B / 1.5B / 3B)
    f"_Z13qgemv2_kernelILi{b}ELi1ELi1ELb0E{ARGS}iiii", f"_Z13qgemv2_kernelILi{b}ELi1ELi2ELb0E{ARGS}iiii",
    f"_Z16qgemv2_pf_kernelILi{b}ELi1E{ARGS}iii"))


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


# N5 G169: the toy's stage names (research/n5/gpu_queue50.sh's specs, in this order) and queue 46's capture per model
STAGES = ("q", "k", "v", "o", "gate", "up", "gateup", "down")
CAPTURES = {"m05": "0.5b", "m06": "0.6b", "m15": "1.5b", "m3": "3b"}
# per model: the stage specs in STAGES order (the configs' shapes, the cbin headers' formats: W4 with offsets, V at W8 on
# the 0.6B / 1.5B / 3B, Qwen2.5's q / k / v biases) and the layers. The queue reads them from here (one source), and the
# read-out checks every logged spec against them (Codex G169 r1 #4: a reordered log would mislabel the stages)
SPECS = {"m05": ("896x896:b,128x896:b,128x896:b,896x896,4864x896,4864x896,9728x896,896x4864", 24),
         "m06": ("2048x1024,1024x1024,1024x1024:w8,1024x2048,3072x1024,3072x1024,6144x1024,1024x3072", 28),
         "m15": ("1536x1536:b,256x1536:b,256x1536:w8:b,1536x1536,8960x1536,8960x1536,17920x1536,1536x8960", 28),
         "m3": ("2048x2048:b,256x2048:b,256x2048:w8:b,2048x2048,11008x2048,11008x2048,22016x2048,2048x11008", 36)}


def stages(out: str, capdir: str, logs: list[str]) -> dict:
    """Per model, the median over runs of each stage's us per launch, against the engine's class medians (queue 46,
    context 128): o and down run the engine's own kernels (the calibration: ratio ~1); tri (one launch for q / k / v)
    and pair (one for gate / up) against the toy's separate and concatenated GEMVs."""
    by: dict[str, list[dict]] = {}
    for log in logs:
        m = re.match(r"g169_(.+)_\d+\.log$", Path(log).name)
        if not m or m.group(1) not in CAPTURES:
            raise SystemExit(f"g139_summary: {log}: not g169_MODEL_RUN.log with MODEL in {sorted(CAPTURES)}")
        rec = next(json.loads(s) for s in open(log) if s.startswith('{"mode": "stages"'))
        want = SPECS[m.group(1)][0].split(",")
        if [x.get("spec") for x in rec["stages"]] != want:
            raise SystemExit(f"g139_summary: {log}: stages {[x.get('spec') for x in rec['stages']]}, expected {want}")
        by.setdefault(m.group(1), []).append(rec)
    rep = {}
    for k, recs in sorted(by.items()):
        toy = {n: st.median(r["stages"][i]["us"] for r in recs) for i, n in enumerate(STAGES)}
        cap = json.load(open(Path(capdir) / f"{CAPTURES[k]}_def_128.launches.json"))
        eng = {c["role"]: c["us_median"] for c in cap["classes"] if c["role"] in ("qkv", "o", "gateup", "down")}
        sep_qkv, sep_gu = toy["q"] + toy["k"] + toy["v"], toy["gate"] + toy["up"]
        layers = cap["layers"]
        rep[k] = {"runs": len(recs), "layers": layers, "toy_us": toy, "engine_us": eng,
                  "o_ratio": toy["o"] / eng["o"], "down_ratio": toy["down"] / eng["down"],
                  "tri_over_separate": eng["qkv"] / sep_qkv, "pair_over_separate": eng["gateup"] / sep_gu,
                  "pair_over_concat": eng["gateup"] / toy["gateup"],
                  # normalised by the same-kernel control (N5 E88: a cross-session toy / capture ratio carries common-mode
                  # drift up to ~11%; the control cancels it): tri by o, pair by down
                  "tri_over_separate_norm": eng["qkv"] / sep_qkv * toy["o"] / eng["o"],
                  "pair_over_concat_norm": eng["gateup"] / toy["gateup"] * toy["down"] / eng["down"],
                  # per token, if the faster form replaced the fused class (negative: the fused class is faster)
                  "qkv_saving_us": layers * (eng["qkv"] - sep_qkv),
                  "gateup_saving_us": layers * (eng["gateup"] - min(sep_gu, toy["gateup"]))}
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
    if argv[:1] == ["specs"] and len(argv) == 1:  # the queue's loop: NAME SPECS LAYERS per line
        print("\n".join(f"{k} {v[0]} {v[1]}" for k, v in SPECS.items()))
        return 0
    if argv[:1] == ["stages"] and len(argv) >= 4:
        for k, v in stages(argv[1], argv[2], argv[3:]).items():
            print(f"{k}: o {v['o_ratio']:.3f} down {v['down_ratio']:.3f} (calibration); tri / separate "
                  f"{v['tri_over_separate']:.3f}, pair / separate {v['pair_over_separate']:.3f}, pair / concat "
                  f"{v['pair_over_concat']:.3f}; normalised tri {v['tri_over_separate_norm']:.3f}, pair / concat "
                  f"{v['pair_over_concat_norm']:.3f}; per token qkv {v['qkv_saving_us']:+.1f} us, gate / up "
                  f"{v['gateup_saving_us']:+.1f} us")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
