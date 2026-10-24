"""Schema-only IR fixtures (DESIGN.md R3 / S9). They must validate and round-trip; none is executed in Phase 4."""
import copy

from . import ir

DIMS = {"hidden": 64, "heads": 4, "kv_heads": 2, "head_dim": 16, "intermediate": 128, "layers": 2, "vocab": 100}
NORM = {"kind": "rms", "plus_one": False, "eps": 1e-6}
ATTN = {"kind": "attention", "variant": "gqa", "qkv_bias": False, "o_bias": False, "qk_norm": "none",
        "position": {"kind": "rope", "layout": "half", "theta": 10000.0, "scaling": None}, "window": 0, "softcap": 0.0,
        "scale": None}
DENSE = {"kind": "dense", "act": "silu", "gated": True, "bias": False, "fused": False}


def _lf(layers, tied, name):
    return {"name": name, "dims": dict(DIMS, layers=len(layers)), "embed": {"scale": 1.0},
            "layers": layers, "final_norm": NORM, "head": {"tied": tied, "softcap": 0.0, "divisor": 1.0},
            "tokens": {"bos": 1, "eos": [2]}, "support": {"executed": False, "fixture": name}}


def tied():
    layer = {"norm": NORM, "layout": "pre", "mixer": ATTN, "ffn": DENSE, "residual_scale": 1.0}
    return ir.expand(_lf([layer, layer], True, "fixture.tied_head"))


def recurrent():
    ssm = {"kind": "ssm", "inner": 128, "state": 16, "conv": 4, "dt_rank": 4}
    layers = [{"norm": NORM, "layout": "pre", "mixer": ssm, "ffn": {"kind": "none"}, "residual_scale": 1.0},
              {"norm": NORM, "layout": "pre", "mixer": ATTN, "ffn": DENSE, "residual_scale": 1.0}]
    return ir.expand(_lf(layers, False, "fixture.recurrent_state"))


def training():
    """A training-mode graph: dropout + loss + gradient / optimizer_state roles, mode-sensitive ops, rng input."""
    core = tied()
    core["support"] = {"executed": False, "fixture": "fixture.training"}
    v, n = core["values"], core["nodes"]
    v["rng"] = {"shape": [2], "dtype": "i64", "role": "input"}
    v["labels"] = {"shape": ["S"], "dtype": "i32", "role": "input"}
    v["logits.drop"] = {"shape": ["S", DIMS["vocab"]], "dtype": "f32", "role": "activation"}
    v["loss"] = {"shape": [], "dtype": "f32", "role": "output", "accumulate_dtype": "f32"}
    v["embed.w.grad"] = {"shape": [DIMS["vocab"], DIMS["hidden"]], "dtype": "f32", "role": "gradient",
                         "alias_of": "embed.w"}
    v["embed.w.m"] = {"shape": [DIMS["vocab"], DIMS["hidden"]], "dtype": "f32", "role": "optimizer_state",
                      "mutability": "updated_in_place"}
    v["embed.w.v"] = copy.deepcopy(v["embed.w.m"])
    v["embed.w.new"] = {"shape": [DIMS["vocab"], DIMS["hidden"]], "dtype": "f32", "role": "parameter",
                        "alias_of": "embed.w", "mutability": "updated_in_place"}
    n.append({"op": ir.op("dropout"), "inputs": ["logits", "rng"], "outputs": ["logits.drop"],
              "attrs": {"p": 0.1, "mode": "train"}, "effects": [], "derivative": None, "saves_for_backward": ["rng"]})
    n.append({"op": ir.op("loss.xent"), "inputs": ["logits.drop", "labels"], "outputs": ["loss"], "attrs": {},
              "effects": [], "derivative": None})
    n.append({"op": ir.op("grad"), "inputs": ["loss", "embed.w"], "outputs": ["embed.w.grad"], "attrs": {},
              "effects": [], "derivative": None})
    n.append({"op": ir.op("optim.adamw"), "inputs": ["embed.w", "embed.w.grad", "embed.w.m", "embed.w.v"],
              "outputs": ["embed.w.new"], "attrs": {"lr": 1e-4},
              "effects": ["writes:embed.w.m", "writes:embed.w.v"], "derivative": None})
    core["entry_points"]["train_step"] = {"inputs": ["tokens", "pos", "labels", "rng"], "outputs": ["loss"],
                                          "body": core["entry_points"]["decode_step"]["body"] +
                                          ["dropout", "loss.xent", "grad", "optim.adamw"]}
    return core


ALL = {"tied": tied, "recurrent": recurrent, "training": training}
