"""A capture's launch plan joined with its measured launches, slot by slot (tools/plan_vs_capture.py's diff first: the
join refuses a capture whose launches are not the plan's)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import plan_vs_capture  # noqa: E402
from cost_model import header  # noqa: E402

CAPTURES = ROOT / "research/n5/cost/captures.json"


def captures(manifest: Path = CAPTURES) -> list[dict]:
    return json.loads(manifest.read_text())["captures"]


def prefix(c: dict) -> Path:
    return ROOT / "profiles" / c["capture"]


def sm_clock(c: dict) -> tuple[float, float] | None:
    """(mean, min) SM clock in MHz over the capture's busy NVML samples (power above a third of the samples' peak:
    tools/profile_decode.py's 20 ms timeline also holds the idle start and end), or None without a timeline (N5 E89:
    the clock moves 1,380-1,785 MHz inside captures; printed beside each error so a clock-driven miss is visible)."""
    meta = Path(f"{prefix(c)}.metadata.json")
    tl = (json.loads(meta.read_text()).get("telemetry_during") or {}).get("timeline") if meta.exists() else None
    if not tl:
        return None
    peak = max(s.get("power_w") or 0 for s in tl)
    busy = [s["clock_sm_mhz"] for s in tl
            if (s.get("power_w") or 0) > peak / 3 and isinstance(s.get("clock_sm_mhz"), (int, float))]  # Codex r1 #3
    return (sum(busy) / len(busy), min(busy)) if busy else None


def algo(base: str) -> str:
    """The cost term a kernel takes (terms.py): one per algorithm."""
    if base.startswith("qgemv2"):
        return "gemv"
    if base.startswith(("decode_attention", "decode_tiled")) or "::decode_tiled" in base:
        return "attention"
    return "small"


def op(tensors: list[str]) -> str:
    """The launch's operation from the tensors it reads: 'q+k', 'gate+up', 'k_cache+v_cache', 'embed' (the head, when
    tied, reads the embedding too: its layer says which)."""
    return "+".join(re.sub(r"^L\d+\.", "", t) for t in tensors)


def positions(c: dict, cap: dict, meta: dict) -> float:
    """The median attended position over the capture's steady tokens: decodeprof advances one position per token and
    the table keeps the tokens after the excluded ones (positions p0 .. p0 + n - 1: median p0 + (n - 1) / 2, Codex cc
    r1 #4); vprof re-runs the same rows at the context."""
    if "decodeprof" in meta["command"]:
        return c["context"] + cap["tokens_excluded"] + (cap["tokens"] - 1) / 2
    return c["context"]


def rows(c: dict) -> dict:
    p = prefix(c)
    plan = json.loads(Path(f"{p}.plan.json").read_text())
    cap = json.loads(Path(f"{p}.launches.json").read_text())
    d = plan_vs_capture.diff(plan, cap)
    if d:
        raise ValueError(f"{c['capture']}: the plan is not the capture's: {d[:3]}")
    meta = json.loads(Path(f"{p}.metadata.json").read_text())
    out = planned(c, plan, positions(c, cap, meta))
    for x, s in zip(out["launches"], cap["slots"], strict=True):
        x |= {"us": s["us"], "spread": s["spread"], "gap": s["gap_us"]}
    return out | {"span": cap["span_us"], "gap": cap["gap_us"]}


def planned(c: dict, plan: dict, pos: float) -> dict:
    """A capture spec's launches from its plan alone (no measured field): what fit.predict needs, so a capture can be
    predicted before it runs (carthage_cost predict)."""
    cfg = header(ROOT / "models/cbin" / f"{c['model']}.cbin")["config"]
    out = []
    for i, x in enumerate(plan["launches"]):
        kernel = plan_vs_capture.instantiation(x["kernel"])
        b = plan_vs_capture.base(x["kernel"])
        out.append({"slot": i, "kernel": kernel, "base": b, "regime": f"{b} {'long' if c['long'] else 'short'}",
                    "algo": algo(b), "op": op(x["tensors"]), "layer": x["layer"],
                    "grid": x["grid"][0] * x["grid"][1] * x["grid"][2], "block": x["block"][0] * x["block"][1] * x["block"][2],
                    "regs": x["regs"], "bps": x["blocks_per_sm"], "smem": x["smem"], "bytes": x["weight_bytes"]})
    return {"capture": c["capture"], "model": c["model"], "family": cfg["model_type"],
            "shape": (cfg["model_type"], cfg["layers"], cfg["hidden"], cfg["intermediate"], cfg["heads"], cfg["kv_heads"],
                      cfg["head_dim"]),
            "config": cfg, "rows_m": c["rows"], "positions": pos, "long": c["long"], "sms": c["gpu"]["sms"],
            "graph": not plan_rows_eager(c), "launches": out}


def plan_rows_eager(c: dict) -> bool:
    """Passes above GRAPH_MAX_ROWS run eager (E76): their gaps are host launch time, not graph replay."""
    return c["rows"] > GRAPH_MAX_ROWS


def _graph_max_rows() -> int:
    m = re.search(r"GRAPH_MAX_ROWS = (\d+);", (ROOT / "native/engine_internal.h").read_text())
    if not m:
        raise RuntimeError("native/engine_internal.h no longer defines GRAPH_MAX_ROWS")
    return int(m.group(1))


GRAPH_MAX_ROWS = _graph_max_rows()  # the engine's own constant, read from its source
