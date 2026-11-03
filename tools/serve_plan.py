#!/usr/bin/env python3
"""X5 serve plans: the 7B carthage-server configuration (slots x max_len, LO cache, streamed layers, prefill piece)
chosen from a measured preset or from the memory budget, written as a plan file the server consumes with --plan FILE.

  serve_plan.py --cbin M --preset general -o plan.json            # a measured deployment preset (research/x5/PLAN.md)
  serve_plan.py --cbin M --max-len 1536 [--slots auto|N] [--lo-cache-mb 120] [--stream-layers 0] -o plan.json
  serve_plan.py --list-presets
  [--cap-mib C (default VRAM_KILL_MB, else the smallest cap of this GPU's tools/hardware_profiles, as the server)]
  [--prebuild-graphs (the server then builds every draft graph at load, CARTHAGE_PREBUILD_GRAPHS=1: counted)]
  [--idle-mib I (default: the device memory in use now)] [--margin-mib 8] [--reserve-mib 16]

Rule (tools/vram_model_bpts.py, advisory): predicted process MiB + idle + reserve + margin <= cap; reserve = the
server's runtime reserve, margin = the model's error budget (largest measured miss 6.1 MiB). "auto" picks the largest
fitting slot count; LO cache and streamed layers are never changed to fit (they are the numerics mode). A plan that
does not fit is not written. The server re-checks it (model header, GPU, cap, flags), then against the live device
before load and after load, and refuses on any mismatch (native/server_main.cpp).
With --prebuild-graphs the prediction includes the graphs built at load (vram_model_bpts.prebuilt_graphs x GRAPH_MIB)
and the plan records prebuild_graphs: the server sets CARTHAGE_PREBUILD_GRAPHS from it and refuses a contradicting
value before load (a prebuilt start under a plan without them would only be refused after the load, as stale).
Every preset uses LO 120 and no streamed layers: one numerics mode, so answers do not depend on the preset (measured
on the pinned traces, research/x5/trace_replay.py).
"""
import argparse
import datetime
import glob
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import vram_model_bpts as vm  # noqa: E402

FORMAT = "carthage-serve-plan/1"
# name -> (slots, max_len, LO MB, streamed layers, batch piece, the measured reason; research/x5/PLAN.md presets)
PRESETS = {
    "single": (1, 2048, 120, 0, 0, "one interactive user: lowest per-token latency (gap p99 ~126 ms)"),
    "chat": (5, 512, 120, 0, 0, "short-chat multi-user, TTFT first (TTFT p95 0.66-0.71 s, 33.3 tok/s: = 7 x 512, which "
                                "fits only inside the planning margin; prompts <= ~380 tokens)"),
    "general": (4, 1024, 120, 0, 0, "general multi-user incl. long inputs: throughput and median latency"),
    "long-smooth": (4, 1024, 120, 0, 256, "long inputs with smooth streams (gap p99 0.87 vs 2.6 s, +0.7-0.8 s p50)"),
    "long-median": (2, 1024, 120, 0, 0, "long-input median latency (agent_long latency p50 12.4 vs 13.8 s)"),
}


def header_identity(path: str) -> dict:
    """The model's memory identity: the file size and the FNV-1a 64 of its header (magic + length + JSON) - the VRAM
    model reads nothing else, so an unchanged header means an unchanged prediction."""
    with open(path, "rb") as f:
        head = f.read(16)
        if len(head) != 16 or head[:8] != b"CBIN0001":
            raise SystemExit(f"{path}: not a .cbin")
        head += f.read(int.from_bytes(head[8:], "little"))
    h = 0xCBF29CE484222325
    for b in head:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return {"cbin": str(Path(path).resolve()), "bytes": os.path.getsize(path), "header_fnv1a64": f"{h:016x}"}


def smi(field: str) -> str:
    """GPU field of CUDA device 0 (the server's): CUDA_VISIBLE_DEVICES's first entry when set (an index or a UUID; the
    server still refuses a plan whose UUID is not its device's)."""
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits", "-i", dev],
                         capture_output=True, text=True, check=True).stdout.strip()
    if not out:
        raise SystemExit(f"nvidia-smi: no {field}")
    return out


def resolve_cap(uuid: str, flag: float | None) -> tuple[float, str]:
    """The server's rule: --cap-mib > VRAM_KILL_MB > the smallest cap of the hardware profiles with this GPU's UUID."""
    if flag is not None:
        return flag, "--vram-cap-mib"
    if "VRAM_KILL_MB" in os.environ:  # present = used, as the server: an empty or non-positive value is refused
        try:
            cap = float(os.environ["VRAM_KILL_MB"])
        except ValueError:
            cap = -1.0
        if not (math.isfinite(cap) and cap > 0):
            raise SystemExit("VRAM_KILL_MB must be a positive number of MiB")
        return cap, "VRAM_KILL_MB"
    best: tuple[float, str] | None = None
    for f in sorted(glob.glob(str(ROOT / "tools/hardware_profiles/*.v2.json"))):
        try:
            v = json.loads(Path(f).read_text())
            mine = any(g.get("uuid") == uuid for g in v["fingerprint"]["identity"]["gpus"])
            cap = v["policy"]["vram_cap_bytes"] / 2**20 if mine and "vram_cap_bytes" in v["policy"] else None
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"serve_plan: skipping hardware profile {f}: {e}", file=sys.stderr)
            continue
        if cap is not None and (best is None or cap < best[0]):
            best = (cap, f)
    if best is None:
        raise SystemExit(f"no VRAM cap for GPU {uuid}: pass --cap-mib (no VRAM_KILL_MB, no matching hardware profile)")
    return best


def make_plan(cbin: str, slots: int | str, max_len: int, lo: float, stream: int, piece: int, cap: float,
              cap_src: str, uuid: str, idle: float, margin: float, reserve: float, preset: str | None,
              prebuild: bool = False) -> dict:
    """The plan, or SystemExit when it does not fit the budget under the rule above."""
    if piece and not (piece > 16 and piece <= 4096):
        raise SystemExit("--batch-piece: 0, or 17..4096 rows")
    def graphs(n: int) -> float:
        return vm.prebuilt_graphs(n) * vm.GRAPH_MIB if prebuild else 0.0
    if slots == "auto":
        best = vm.plan(cbin, max_len, cap, idle, reserve + margin, lo, stream)
        n: int = best["slots_max"] if best else 0
        while n and vm.predict(cbin, max_len, n, lo, stream)["process_mib_exact"] + graphs(n) + idle + reserve + \
                margin > cap:  # the graphs grow with the slots
            n -= 1
        slots = n
        if not slots:
            raise SystemExit(f"no slot count fits {max_len} positions at LO {lo:g} / {stream} streamed under {cap:g} MiB")
    assert isinstance(slots, int)
    p = vm.predict(cbin, max_len, slots, lo, stream)
    gm = graphs(slots)
    need = p["process_mib_exact"] + gm + idle + reserve + margin
    if need > cap:
        raise SystemExit(f"{slots} x {max_len} at LO {lo:g} / {stream} streamed needs {need:.1f} MiB "
                         f"(prediction {p['process_mib_exact']:.1f} + prebuilt graphs {gm:g} + idle {idle:g} + reserve "
                         f"{reserve:g} + margin {margin:g}) > the {cap:g} MiB cap")
    return {"format": FORMAT, "preset": preset,
            "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": header_identity(cbin), "gpu_uuid": uuid, "cap_mib": cap, "cap_source": cap_src,
            "config": {"slots": slots, "max_len": max_len, "lo_cache_mb": lo, "stream_layers": stream,
                       "batch_piece": piece, "prebuild_graphs": prebuild},
            "memory": {"pred_process_mib": round(p["process_mib_exact"] + gm, 1), "context_mib": p["context_mib"],
                       "graph_mib": gm, "pred_engine_mib": round(p["process_mib_exact"] + gm - p["context_mib"], 1),
                       "idle_mib": idle,
                       "reserve_mib": reserve, "margin_mib": margin, "pred_need_mib": round(need, 1),
                       "cached_layers": p["cached_layers"]},
            "planner": "tools/vram_model_bpts.py v2"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cbin")
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--list-presets", action="store_true")
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--slots", default="auto")
    ap.add_argument("--lo-cache-mb", type=float, default=120.0)
    ap.add_argument("--stream-layers", type=int, default=0)
    ap.add_argument("--batch-piece", type=int, default=0)
    ap.add_argument("--cap-mib", type=float)
    ap.add_argument("--idle-mib", type=float)
    ap.add_argument("--margin-mib", type=float, default=8.0)
    ap.add_argument("--reserve-mib", type=float, default=16.0)
    ap.add_argument("--prebuild-graphs", action="store_true")
    ap.add_argument("--gpu-uuid", help="default: GPU 0's (nvidia-smi)")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    if a.list_presets:
        for k, v in PRESETS.items():
            print(f"{k:12s} {v[0]} x {v[1]}, LO {v[2]}, {v[3]} streamed, piece {v[4]}: {v[5]}")
        return
    if not a.cbin or not a.out:
        ap.error("--cbin and -o are required")
    if os.path.exists(a.out) and os.path.samefile(a.out, a.cbin):
        ap.error("-o names the model file")
    if a.preset:
        if a.max_len is not None:
            ap.error("--preset fixes --max-len")
        slots, max_len, lo, stream, piece, _ = PRESETS[a.preset]
    else:
        if a.max_len is None:
            ap.error("--preset or --max-len")
        slots = a.slots if a.slots == "auto" else int(a.slots)
        max_len, lo, stream, piece = a.max_len, a.lo_cache_mb, a.stream_layers, a.batch_piece
    uuid = a.gpu_uuid or smi("uuid")
    cap, cap_src = resolve_cap(uuid, a.cap_mib)
    idle = a.idle_mib if a.idle_mib is not None else float(smi("memory.used"))
    plan = make_plan(a.cbin, slots, max_len, lo, stream, piece, cap, cap_src, uuid, idle, a.margin_mib,
                     a.reserve_mib, a.preset, a.prebuild_graphs)
    tmp = Path(f"{a.out}.tmp{os.getpid()}")  # write then rename: an existing -o (even a link to the model) is replaced,
    tmp.write_text(json.dumps(plan, indent=1) + "\n")  # never truncated
    os.replace(tmp, a.out)
    c, m = plan["config"], plan["memory"]
    print(f"{a.out}: {c['slots']} x {c['max_len']}, LO {c['lo_cache_mb']:g}, {c['stream_layers']} streamed, piece "
          f"{c['batch_piece']}{', prebuilt graphs' if c['prebuild_graphs'] else ''}; needs {m['pred_need_mib']} of {cap:g} MiB ({cap_src})")


if __name__ == "__main__":
    main()
