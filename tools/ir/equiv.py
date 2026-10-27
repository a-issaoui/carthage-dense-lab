"""IR-authoritative equivalence (STEP4_PLAN §7 C1): ModelConfig.from_ir(lower(expand(discover(src)))) vs from_dir."""
import dataclasses
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from ir import discover, ir, lower  # noqa: E402
from runtime.engine import ModelConfig  # noqa: E402

RAW_READ = ("rope_scaling", "max_position_embeddings", "original_max_position_embeddings")  # the only cfg.raw keys runtime/ and convert.py read


def via_ir(path):
    core = ir.expand(discover.discover(path))
    ir.validate(core)
    cfg, raw = lower.lower(core)
    return ModelConfig.from_ir(cfg, raw), core


def _eq(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isinf(a) and math.isinf(b))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def diff(path):
    """{field: (legacy, ir)} for every field that differs; {} = equivalent."""
    leg = ModelConfig.from_dir(str(path))
    new, _ = via_ir(path)
    out = {}
    # fields read only inside the MoE-layer branch of the loader (runtime/engine.py: `if cfg.num_experts and
    # cfg.moe_layers[i]`): dead when the model has no routed experts
    moe_only = {"shared_expert", "norm_topk_prob", "routed_scale", "experts_per_tok"} if not leg.num_experts else set()
    for f in dataclasses.fields(ModelConfig):
        if f.name == "raw" or f.name in moe_only:
            continue
        a, b = getattr(leg, f.name), getattr(new, f.name)
        if not _eq(a, b):
            out[f.name] = (a, b)
    uses_rope = not leg.no_rope and not (leg.mamba_layers and all(leg.mamba_layers))
    for k in RAW_READ if uses_rope else ():  # the raw keys are read only by the RoPE table code
        if not _eq(leg.raw.get(k), new.raw.get(k)):
            out[f"raw.{k}"] = (leg.raw.get(k), new.raw.get(k))
    return out


if __name__ == "__main__":
    bad = 0
    for p in sys.argv[1:]:
        try:
            d = diff(p)
        except Exception as e:  # noqa: BLE001 - report per source
            print(f"ERROR {p}: {type(e).__name__}: {e}")
            bad += 1
            continue
        print(("OK   " if not d else "DIFF ") + p + ("" if not d else " " + json.dumps(d, default=str)[:600]))
        bad += bool(d)
    sys.exit(1 if bad else 0)
