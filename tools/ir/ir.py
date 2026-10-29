"""Carthage model IR, version 1 (docs/phase4/STEP4_PLAN.md 4a; DESIGN.md §3, R2, R3, S9).

Two forms:
  layer form  - what discovery writes and humans read: dims, embed, per-layer {norm, mixer, ffn}, head, tokens.
  core        - a typed SSA graph: values (shape with symbolic dims, dtype, role, alias_of, mutability), nodes
                (op@version, inputs, outputs, attrs, effects), subgraphs (+ repeat ranges), entry points.
expand(layer_form) -> core is deterministic. mechanisms(core) is DERIVED from the graph, never authored.
validate(core) checks SSA, def-before-use, known ops and symbolic-dim agreement.
"""
import copy
import json

IR_VERSION = 1
ROLES = {"parameter", "activation", "state", "gradient", "optimizer_state", "input", "output"}
DTYPES = {"f32", "f16", "bf16", "i32", "i64", "u8", "q", "any"}
# op id -> version; attrs that name a mechanism variant (used by mechanisms())
OPS = {
    "embed": 1, "linear": 1, "norm.rms": 1, "norm.layer": 1, "rope": 1, "attention": 1, "mla.attention": 1, "act": 1,
    "mul": 1, "add": 1, "scale": 1, "softcap": 1, "moe.route": 1, "moe.experts": 1, "moe.shared": 1, "ssm.update": 1,
    "logits": 1, "dropout": 1, "loss.xent": 1, "grad": 1, "optim.adamw": 1,
}


# per-op schema: (min inputs, max inputs, outputs); effects must name state the node reads (C10)
ARITY = {"embed": (2, 2, 1), "linear": (2, 3, 1), "norm.rms": (2, 2, 1), "norm.layer": (2, 3, 1), "rope": (3, 3, 2),
         "attention": (5, 5, 1), "mla.attention": (3, 3, 1), "act": (1, 1, 1), "mul": (2, 2, 1), "add": (2, 2, 1),
         "scale": (1, 1, 1), "softcap": (1, 1, 1), "moe.route": (2, 2, 2), "moe.experts": (4, 4, 1),
         "moe.shared": (2, 2, 1), "ssm.update": (2, 2, 1), "logits": (2, 2, 1), "dropout": (2, 2, 1),
         "loss.xent": (2, 2, 1), "grad": (2, 2, 1), "optim.adamw": (4, 4, 1)}


# operand dtypes per op (index -> allowed): token ids are integers, weights of quantized linears are "q"
DTYPE_IN = {"embed": {0: {"i32"}, 1: {"q"}}, "linear": {0: {"f16", "f32"}, 1: {"q"}}, "logits": {1: {"q"}},
            "rope": {2: {"i32"}}, "mla.attention": {2: {"i32"}}, "moe.experts": {1: {"i32"}, 3: {"q"}},
            "loss.xent": {1: {"i32"}}}


def op(name):
    return f"{name}@{OPS[name]}"


# ---------------------------------------------------------------- expansion (layer form -> core)

class _G:
    """Graph builder: SSA values + ordered nodes."""

    def __init__(self):
        self.values, self.nodes = {}, []

    def val(self, name, shape, dtype="f16", role="activation", **kw):
        if name in self.values:
            raise ValueError(f"value {name} defined twice")
        self.values[name] = {"shape": list(shape), "dtype": dtype, "role": role, **kw}
        return name

    def node(self, name, ins, outs, effects=(), **attrs):
        self.nodes.append({"op": op(name), "inputs": list(ins), "outputs": list(outs), "attrs": attrs,
                           "effects": list(effects), "derivative": None})


def _layer_sig(layer):
    return json.dumps(layer, sort_keys=True)


def _block(g, p, layer, d, x):
    """One decoder layer as nodes. p = per-layer parameter prefix; x = residual stream in. Returns the stream out."""
    H, NH, KVH, D = d["hidden"], d["heads"], d["kv_heads"], d["head_dim"]
    norm = layer["norm"]
    nop = "norm.layer" if norm["kind"] == "layer" else "norm.rms"

    def nrm(tag, src, width, extra=None):
        w = g.val(f"{p}.{tag}.w", [width], "f16", "parameter")
        ins = [src, w]
        if norm.get("bias"):  # LayerNorm's shift (GPT-NeoX)
            ins.append(g.val(f"{p}.{tag}.b", [width], "f16", "parameter"))
        out = g.val(f"{p}.{tag}.y", ["S", width])
        g.node(nop, ins, [out], eps=norm["eps"], plus_one=norm["plus_one"], **(extra or {}))
        return out

    def lin(tag, src, n, k, bias=False):
        w = g.val(f"{p}.{tag}.w", [n, k], "q", "parameter")
        ins = [src, w]
        if bias:
            ins.append(g.val(f"{p}.{tag}.b", [n], "f16", "parameter"))
        out = g.val(f"{p}.{tag}.y", ["S", n])
        g.node("linear", ins, [out], bias=bias)
        return out

    layout, rs = layer["layout"], layer.get("residual_scale", 1.0)
    m = layer["mixer"]
    h = x if layout == "post" else nrm("in_norm", x, H)
    if m["kind"] == "attention" and m["variant"] != "mla":
        q = lin("q", h, NH * D, H, m["qkv_bias"])
        k = lin("k", h, KVH * D, H, m["qkv_bias"])
        v = lin("v", h, KVH * D, H, m["qkv_bias"])
        if m["qk_norm"] != "none":
            per = m["qk_norm"] == "per_head"
            q = nrm("q_norm", q, D if per else NH * D, {"per_head": per})
            k = nrm("k_norm", k, D if per else KVH * D, {"per_head": per})
        pos = m["position"]
        if pos["kind"] == "rope":
            q2, k2 = g.val(f"{p}.q_rot", ["S", NH * D]), g.val(f"{p}.k_rot", ["S", KVH * D])
            g.node("rope", [q, k, "pos"], [q2, k2], layout=pos["layout"], theta=pos["theta"],
                   scaling=pos.get("scaling"), rotary_dim=pos.get("rotary_dim", D), head_dim=D,
                   max_position=pos.get("max_position"), local=pos.get("local", False),
                   original_max_position=pos.get("original_max_position"))
            q, k = q2, k2
        kc = g.val(f"{p}.k_cache", ["B", "T", KVH * D], "f16", "state", mutability="updated_in_place")
        vc = g.val(f"{p}.v_cache", ["B", "T", KVH * D], "f16", "state", mutability="updated_in_place")
        a = g.val(f"{p}.attn", ["S", NH * D])
        g.node("attention", [q, k, v, kc, vc], [a], effects=[f"writes:{kc}", f"writes:{vc}"], variant=m["variant"],
               heads=NH, kv_heads=KVH, head_dim=D, window=m.get("window", 0), softcap=m.get("softcap", 0.0),
               scale=m.get("scale"), fused_qkv=m.get("fused_qkv", False))
        y = lin("o", a, H, NH * D, m["o_bias"])
    elif m["kind"] == "attention":  # MLA
        lat = m["latent"]
        c = g.val(f"{p}.kv_latent", ["B", "T", lat["kv_rank"] + lat["rope"]], "f16", "state",
                  mutability="updated_in_place")
        a = g.val(f"{p}.attn", ["S", NH * lat["v_dim"]])
        g.node("mla.attention", [h, c, "pos"], [a], effects=[f"writes:{c}"], heads=NH, q_rank=lat["q_rank"],
               kv_rank=lat["kv_rank"], nope=lat["nope"], rope=lat["rope"], v_dim=lat["v_dim"], scale=m.get("scale"),
               rope_layout=m["position"]["layout"], theta=m["position"]["theta"], scaling=m["position"].get("scaling"),
               max_position=m["position"].get("max_position"), kv_heads=KVH,
               original_max_position=m["position"].get("original_max_position"))
        y = lin("o", a, H, NH * lat["v_dim"], m["o_bias"])
    elif m["kind"] == "ssm":
        s = g.val(f"{p}.ssm_state", ["B", m["inner"], m["state"]], "f32", "state", mutability="updated_in_place")
        y = g.val(f"{p}.ssm.y", ["S", H])
        g.node("ssm.update", [h, s], [y], effects=[f"writes:{s}"], **{k: v for k, v in m.items() if k != "kind"})
    else:
        raise ValueError(f"unknown mixer {m['kind']}")
    if layout in ("sandwich", "post"):
        y = nrm("attn_out_norm", y, H)
    if rs != 1.0:
        y2 = g.val(f"{p}.attn_scaled", ["S", H])
        g.node("scale", [y], [y2], factor=rs)
        y = y2
    f = layer["ffn"]
    if layout == "parallel":  # x + attn(ln1(x)) + mlp(ln2(x)): the FFN reads the layer input, not x + attn
        y_attn, x1 = y, x
        h2 = nrm("ffn_norm", x, H, {"parallel": True})
    else:
        x1 = g.val(f"{p}.x1", ["S", H])
        g.node("add", [x, y], [x1])
        if f["kind"] == "none":
            return x1
        h2 = x1 if layout == "post" else nrm("ffn_norm", x1, H)
    if f["kind"] == "dense":
        I = d["intermediate"]
        up = lin("up", h2, I, H, f["bias"])
        if f["gated"]:
            gt = lin("gate", h2, I, H, f["bias"])
            ga = g.val(f"{p}.gate_act", ["S", I])
            g.node("act", [gt], [ga], fn=f["act"], fused_gate_up=f.get("fused", False))
            up2 = g.val(f"{p}.gated", ["S", I])
            g.node("mul", [ga, up], [up2])
            up = up2
        else:  # plain MLP: up -> activation -> down (GPT-NeoX)
            ua = g.val(f"{p}.up_act", ["S", I])
            g.node("act", [up], [ua], fn=f["act"], fused_gate_up=False)
            up = ua
        y = lin("down", up, H, I, f["bias"])
    elif f["kind"] == "moe":
        r, e = f["router"], f["experts"]
        rw = g.val(f"{p}.router.w", [e["n"], H], "f16", "parameter")
        sel = g.val(f"{p}.route", ["S", r["topk"]], "i32")
        wts = g.val(f"{p}.route_w", ["S", r["topk"]], "f32")
        g.node("moe.route", [h2, rw], [sel, wts], topk=r["topk"], norm_topk=r["norm_topk"], scale=r["scale"],
               scoring=r.get("scoring", "softmax"))
        ew = g.val(f"{p}.experts.w", [e["n"], "expert_bytes"], "q", "parameter")
        y = g.val(f"{p}.moe.y", ["S", H])
        g.node("moe.experts", [h2, sel, wts, ew], [y], n=e["n"], inter=e["inter"], act=f.get("act", "silu"))
        if f["shared"]["present"]:
            sw = g.val(f"{p}.shared.w", ["shared_bytes"], "q", "parameter")
            ys = g.val(f"{p}.shared.y", ["S", H])
            g.node("moe.shared", [h2, sw], [ys], gated=f["shared"]["gated"], inter=f["shared"].get("inter"))
            y2 = g.val(f"{p}.moe.sum", ["S", H])
            g.node("add", [y, ys], [y2])
            y = y2
    else:
        raise ValueError(f"unknown ffn {f['kind']}")
    if layout in ("sandwich", "post"):
        y = nrm("ffn_out_norm", y, H)
    if rs != 1.0:
        y2 = g.val(f"{p}.ffn_scaled", ["S", H])
        g.node("scale", [y], [y2], factor=rs)
        y = y2
    if layout == "parallel":  # transformers' order: mlp_output + attn_output + hidden_states
        ya = g.val(f"{p}.branches", ["S", H])
        g.node("add", [y, y_attn], [ya])
        x2 = g.val(f"{p}.x2", ["S", H])
        g.node("add", [ya, x], [x2])
        return x2
    x2 = g.val(f"{p}.x2", ["S", H])
    g.node("add", [x1, y], [x2])
    return x2


def expand(lf):
    """Layer form -> core. Distinct layer signatures become subgraphs; consecutive equal layers become repeat ranges."""
    d = lf["dims"]
    subgraphs, kinds, repeats = {}, {}, []
    for i, layer in enumerate(lf["layers"]):
        sig = _layer_sig(layer)
        if sig not in kinds:
            name = f"layer_kind_{len(kinds)}"
            kinds[sig] = name
            g = _G()
            g.val("x", ["S", d["hidden"]], role="input")
            g.val("pos", ["S"], "i32", "input")
            out = _block(g, "L", layer, d, "x")
            subgraphs[name] = {"inputs": ["x", "pos"], "outputs": [out], "values": g.values, "nodes": g.nodes,
                               "per_layer_params": sorted(k for k, v in g.values.items() if v["role"] == "parameter"),
                               "layer": copy.deepcopy(layer)}
        name = kinds[sig]
        if repeats and repeats[-1]["subgraph"] == name and repeats[-1]["end"] == i:
            repeats[-1]["end"] = i + 1
        else:
            repeats.append({"subgraph": name, "start": i, "end": i + 1, "bind": "layers.{i}.*"})
    g = _G()
    g.val("tokens", ["S"], "i32", "input")
    g.val("pos", ["S"], "i32", "input")
    emb = g.val("embed.w", [d["vocab"], d["hidden"]], "q", "parameter")
    x = g.val("x0", ["S", d["hidden"]])
    g.node("embed", ["tokens", emb], [x], scale=lf["embed"]["scale"])
    g.val("layers.out", ["S", d["hidden"]])
    xf = g.val("final_norm.y", ["S", d["hidden"]])
    fn = g.val("final_norm.w", [d["hidden"]], "f16", "parameter")
    fins = ["layers.out", fn]
    if lf["final_norm"].get("bias"):
        fins.append(g.val("final_norm.b", [d["hidden"]], "f16", "parameter"))
    g.node("norm.rms" if lf["final_norm"]["kind"] == "rms" else "norm.layer", fins, [xf],
           eps=lf["final_norm"]["eps"], plus_one=lf["final_norm"]["plus_one"])
    head = lf["head"]
    hw = g.val("head.w", [d["vocab"], d["hidden"]], "q", "parameter", **({"alias_of": "embed.w"} if head["tied"] else {}))
    lg = g.val("logits", ["S", d["vocab"]], "f32", "output")
    g.node("logits", [xf, hw], [lg], softcap=head.get("softcap", 0.0), divisor=head.get("divisor", 1.0))
    entry = {"decode_step": {"inputs": ["tokens", "pos"], "outputs": ["logits"],
                             "body": ["embed", {"repeat": repeats, "in": "x0", "out": "layers.out"}, "final_norm",
                                      "logits"]}}
    entry["prefill"] = copy.deepcopy(entry["decode_step"])
    return {"ir_version": IR_VERSION, "name": lf.get("name"), "source": lf.get("source", {}),
            "dims": dict(lf["dims"]), "values": g.values, "nodes": g.nodes,
            "subgraphs": subgraphs, "entry_points": entry, "tokens": lf.get("tokens", {}),
            "partition_axes": {"heads": "attention heads", "experts": "moe experts", "layers": "pipeline"},
            "support": lf.get("support", {"executed": True})}


# ---------------------------------------------------------------- derived mechanisms

def mechanisms(core):
    out = set()

    def visit(nodes):
        for n in nodes:
            name, a = n["op"].split("@")[0], n["attrs"]
            if name == "attention":
                out.add(f"attention.{a['variant']}@1")
                if a.get("window"):
                    out.add("attention.sliding_window@1")
                if a.get("softcap"):
                    out.add("attention.softcap@1")
            elif name == "mla.attention":
                out.add("attention.mla@1")
                out.add(f"rope.{a['rope_layout']}@1")
            elif name == "rope":
                out.add(f"rope.{a['layout']}@1")
                if a.get("scaling"):
                    out.add(f"rope.scaling.{a['scaling'].get('rope_type') or a['scaling'].get('type')}@1")
                if a.get("rotary_dim") and a["rotary_dim"] != a.get("head_dim", a["rotary_dim"]):
                    out.add("rope.partial@1")
            elif name in ("norm.rms", "norm.layer"):
                out.add(f"{name}{'.plus_one' if a.get('plus_one') else ''}@1")
                if a.get("per_head"):
                    out.add("qk_norm.per_head@1")
            elif name == "act":
                out.add(f"act.{a['fn']}@1")
            elif name == "moe.route":
                out.add(f"moe.topk{'.renorm' if a['norm_topk'] else ''}@1")
            elif name == "moe.shared":
                out.add(f"moe.shared{'.gated' if a['gated'] else ''}@1")
            elif name == "linear" and a.get("bias"):
                out.add("linear.bias@1")
            elif name == "ssm.update":
                out.add("ssm@1")
            elif name in ("scale", "softcap", "dropout", "loss.xent", "optim.adamw"):
                out.add(f"{name}@1")
            elif name == "logits" and (a.get("softcap") or a.get("divisor", 1.0) != 1.0):
                out.add("logits.scaled@1")
            elif name == "embed" and a.get("scale", 1.0) != 1.0:
                out.add("embed.scaled@1")
    visit(core["nodes"])
    for sg in core["subgraphs"].values():
        visit(sg["nodes"])
    if any(v.get("alias_of") for v in core["values"].values()):
        out.add("head.tied@1")
    return sorted(out)


# ---------------------------------------------------------------- validation and round trip

def _check_graph(where, values, nodes, inputs, free=()):
    defined = set(inputs) | set(free) | {k for k, v in values.items() if v["role"] in ("parameter", "state", "optimizer_state", "input")}
    produced = set()
    writers = {}
    for n in nodes:
        name, ver = n["op"].split("@")
        if OPS.get(name) != int(ver):
            raise ValueError(f"{where}: unknown op {n['op']}")
        lo, hi, no = ARITY[name]
        if not lo <= len(n["inputs"]) <= hi or len(n["outputs"]) != no:
            raise ValueError(f"{where}: {n['op']} has {len(n['inputs'])} inputs / {len(n['outputs'])} outputs, "
                             f"schema {lo}-{hi} / {no}")
        for i, want in DTYPE_IN.get(name, {}).items():  # per-op operand dtypes (Codex 27 #5)
            if i < len(n["inputs"]) and n["inputs"][i] in values and values[n["inputs"][i]]["dtype"] not in want:
                raise ValueError(f"{where}: {n['op']} operand {i} ({n['inputs'][i]}) dtype "
                                 f"{values[n['inputs'][i]]['dtype']} not in {sorted(want)}")
        if name == "linear":  # shape equations: y[.., n] = x[.., k] W[n, k]^T
            x, w, y = (values.get(v) for v in (n["inputs"][0], n["inputs"][1], n["outputs"][0]))
            if x and w and y and (len(w["shape"]) != 2 or x["shape"][-1] != w["shape"][1] or
                                  y["shape"][-1] != w["shape"][0]):
                raise ValueError(f"{where}: linear {n['outputs'][0]} shapes x{x['shape']} W{w['shape']} y{y['shape']}")
            if len(n["inputs"]) == 3 and values.get(n["inputs"][2], {}).get("shape") != [w["shape"][0]]:
                raise ValueError(f"{where}: linear {n['outputs'][0]} bias shape")
        if name == "attention":
            a = n["attrs"]
            q, k = values.get(n["inputs"][0]), values.get(n["inputs"][1])
            if q and k and (q["shape"][-1] != a["heads"] * a["head_dim"] or k["shape"][-1] != a["kv_heads"] * a["head_dim"]):
                raise ValueError(f"{where}: attention q/k widths disagree with heads x head_dim")
        for e in n.get("effects", []):
            kind, _, tgt = e.partition(":")
            if kind != "writes" or tgt not in n["inputs"]:
                raise ValueError(f"{where}: {n['op']} effect {e!r} must write one of its own inputs")
            if values.get(tgt, {}).get("role") not in ("state", "optimizer_state"):
                raise ValueError(f"{where}: {n['op']} writes {tgt}, which is not state")
            if tgt in writers:
                raise ValueError(f"{where}: {tgt} written by two nodes ({writers[tgt]}, {n['op']})")
            writers[tgt] = n["op"]
        for i in n["inputs"]:
            if i not in defined:
                raise ValueError(f"{where}: {n['op']} reads {i} before it is defined")
        for o in n["outputs"]:
            persistent_update = o in values and values[o].get("mutability") == "updated_in_place"
            if o in produced or (o in values and values[o]["role"] in ("parameter", "input") and not persistent_update):
                raise ValueError(f"{where}: {o} defined twice (SSA)")
            if o not in values:
                raise ValueError(f"{where}: output {o} has no value declaration")
            produced.add(o)
            defined.add(o)
    for k, v in values.items():
        if v["role"] not in ROLES or v["dtype"] not in DTYPES:
            raise ValueError(f"{where}: value {k} has role {v['role']} / dtype {v['dtype']}")
        for dim in v["shape"]:
            if not (isinstance(dim, int) and dim >= 0 or isinstance(dim, str) and dim):
                raise ValueError(f"{where}: value {k} has a bad dim {dim!r}")
        if v.get("alias_of") and v["alias_of"] not in values:
            raise ValueError(f"{where}: {k} aliases unknown {v['alias_of']}")


def validate(core):
    if core.get("ir_version") != IR_VERSION:
        raise ValueError(f"ir_version {core.get('ir_version')} != {IR_VERSION}")
    for name, sg in core["subgraphs"].items():
        _check_graph(name, sg["values"], sg["nodes"], sg["inputs"])
        for o in sg["outputs"]:
            if o not in sg["values"]:
                raise ValueError(f"{name}: output {o} undefined")
    _check_graph("main", core["values"], core["nodes"], ["tokens", "pos"], free=["layers.out"])
    for ep, e in core["entry_points"].items():
        for r in e["body"]:
            if isinstance(r, dict):
                ranges = sorted((x["start"], x["end"]) for x in r["repeat"])
                if ranges and (ranges[0][0] != 0 or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:], strict=False))):
                    raise ValueError(f"{ep}: repeat ranges do not tile the layers")
                if "dims" in core and ranges and ranges[-1][1] != core["dims"]["layers"]:
                    raise ValueError(f"{ep}: repeat ranges cover {ranges[-1][1]} layers, dims say {core['dims']['layers']}")
                for x in r["repeat"]:
                    if x["subgraph"] not in core["subgraphs"]:
                        raise ValueError(f"{ep}: unknown subgraph {x['subgraph']}")
    return True


def dumps(core):
    return json.dumps(core, sort_keys=True, separators=(",", ":"))


def loads(s):
    core = json.loads(s)
    validate(core)
    return core
