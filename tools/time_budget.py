#!/usr/bin/env python3
"""S1 time budget (ROADMAP S1, with the V6 launch histogram): decode step time, DRAM % and the time per kernel group at
batch 1 / 4 / 8 / 16 x context 128 / 1K / 4K, production artifact in its recommended configuration.

  python3 tools/measuring_lock.py run -- python3 tools/time_budget.py run DIR     # tools/launch_histogram.py per cell
  python3 tools/time_budget.py report DIR > reports/performance/S1_TIME_BUDGET.md

A cell whose engine cannot be created within the 4 GB card (the KV cache of B x (CTX + 64) positions) is recorded
as infeasible with the engine's message, not dropped.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BATCHES, CTXS = (1, 4, 8, 16), (128, 1024, 4096)
GROUP = {"qgemv2_tri_rope_kernel": "qkv (+rope, KV write)", "qgemv2_pair_silu_quant_kernel": "gate/up (+SiLU)",
         "qgemv2_resnorm_quant_kernel": "o / down (+residual, norm)", "qgemv2_head_argmax_kernel": "LM head (+argmax)"}


def cell(d, b, c):
    return str(Path(d) / f"b{b}_c{c}")


def run(d):
    Path(d).mkdir(parents=True, exist_ok=True)
    for c in CTXS:
        for b in BATCHES:
            out = cell(d, b, c)
            r = subprocess.run([sys.executable, str(ROOT / "tools/launch_histogram.py"), "capture", out, str(b), str(c)],
                               capture_output=True, text=True)
            ok = r.returncode == 0
            print(f"B {b} ctx {c}: {'captured' if ok else 'FAILED: ' + (r.stdout + r.stderr).strip()[-300:]}", flush=True)
            if ok:
                rep = subprocess.run([sys.executable, str(ROOT / "tools/launch_histogram.py"), "report", out],
                                     capture_output=True, text=True)
                if rep.returncode:
                    print(f"  report refused: {(rep.stdout + rep.stderr).strip()[-300:]}", flush=True)


def label(kernel, grid=None, head_grid=None):
    if kernel in GROUP:
        return GROUP[kernel]
    if "attention" in kernel or kernel.startswith("decode_"):
        return "attention"
    if kernel.startswith("qgemv") or kernel.startswith("qgemm"):
        if head_grid is not None and grid == head_grid:
            return GROUP["qgemv2_head_argmax_kernel"]  # B > 1: the head runs unfused, one block per 64 vocab rows
        return f"{kernel} (B > 1, unfused)"
    return "other (norm, rope + KV write, embed, quantise, argmax)"


def report(d):
    rows, infeasible, shares, drams, same = [], [], {}, {}, set()
    heads = {g["grid"] for c in CTXS for b in BATCHES if Path(cell(d, b, c) + ".launches.json").exists()
             for g in json.loads(Path(cell(d, b, c) + ".launches.json").read_text())["groups"]
             if g["kernel"] == "qgemv2_head_argmax_kernel"}
    if len(heads) > 1:
        sys.exit(f"refused: the fused head ran with different grids {sorted(heads)}")
    head_grid = next(iter(heads), None)
    for c in CTXS:
        for b in BATCHES:
            out = cell(d, b, c)
            lj, cj = Path(out + ".launches.json"), Path(out + ".capture.json")
            if lj.exists():
                r = json.loads(lj.read_text())
                cap = r["capture"]
                if (cap["B"], cap["ctx"]) != (b, c):
                    sys.exit(f"{lj}: holds B {cap['B']} ctx {cap['ctx']}, not this cell")
                same.add(json.dumps([cap["binary_sha256"], cap["model_sha256"],
                                     {k: v for k, v in cap["env"].items() if k not in ("CARTHAGE_CTX", "CARTHAGE_MAX_LEN")}],
                                    sort_keys=True))
                kv = "KV8V" if r["capture"]["env"].get("CARTHAGE_KV8V") == "auto" and c + 64 >= 2048 else "FP16"
                busy = r["busy_us"]
                gs, gd = {}, {}
                for g in r["groups"]:
                    k = label(g["kernel"], g.get("grid"), head_grid)
                    gs[k] = gs.get(k, 0.0) + g["us"]
                    gd[k] = gd.get(k, 0.0) + g["us"] * g["dram_pct"]
                shares[(b, c)] = {k: 100 * v / busy for k, v in gs.items()}
                drams[(b, c)] = {k: gd[k] / v for k, v in gs.items() if v > 0}  # time-weighted over the group
                rows.append((b, c, kv, r["wall_us"], busy, b / (r["wall_us"] * 1e-6),
                             100 * r["dram_bytes"] / (busy * 1e-6) / (188.0 * 1e9), len(r["launches"]),
                             r["capture"]["binary_sha256"][:12]))
            elif cj.exists():
                e = json.loads(cj.read_text())
                msg = e.get("error", "capture incomplete").strip().splitlines()
                infeasible.append((b, c, next((l for l in msg if "error" in l.lower() or "out of memory" in l.lower()),
                                              msg[-1] if msg else "")[:160]))
            else:
                infeasible.append((b, c, "not captured"))
    if len(same) > 1:
        sys.exit("refused: the cells were captured with different binaries, models or configurations")
    print("# S1 time budget: decode step, production artifact, recommended configuration\n")
    print("Generated by `python3 tools/time_budget.py report` from `tools/launch_histogram.py` captures (nsys time over 48")
    print("steps, ncu DRAM bytes of the last step; DRAM % against the 188 GB/s measured copy bandwidth). Context = every")
    print("user's prompt length; max_len = context + 64, so KV8V=auto selects the INT8-V cache only at 4K.\n")
    print("| batch | context | KV | step wall us | GPU-busy us | tok/s (all users) | DRAM % of busy | launches | binary |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for b, c, kv, w, busy, tps, dram, n, s in rows:
        print(f"| {b} | {c} | {kv} | {w:.0f} | {busy:.0f} | {tps:.0f} | {dram:.0f} | {n} | `{s}` |")
    if infeasible:
        print("\nNot measured:\n")
        for b, c, m in infeasible:
            print(f"- B {b} x ctx {c}: {m}")
    keys = sorted({k for v in shares.values() for k in v}, key=lambda k: -sum(v.get(k, 0) for v in shares.values()))
    print("\n## Share of GPU-busy time by kernel group (%)\n")
    print("| batch | context | " + " | ".join(keys) + " |")
    print("| --- | --- | " + " | ".join("---" for _ in keys) + " |")
    for (b, c), v in sorted(shares.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"| {b} | {c} | " + " | ".join(f"{v.get(k, 0):.1f}" for k in keys) + " |")
    print("\n## DRAM % of the 188 GB/s by kernel group (time-weighted; - = group absent)\n")
    print("| batch | context | " + " | ".join(keys) + " |")
    print("| --- | --- | " + " | ".join("---" for _ in keys) + " |")
    for (b, c), v in sorted(drams.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"| {b} | {c} | " + " | ".join(f"{v[k]:.0f}" if k in v else "-" for k in keys) + " |")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"] and len(a) == 2:
        run(a[1])
    elif a[:1] == ["report"] and len(a) == 2:
        report(a[1])
    else:
        sys.exit(__doc__)
