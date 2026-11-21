#!/usr/bin/env python3
"""Write a qwen3_5_moe .cbin straight from the checkpoint, one tensor at a time (N35 stage 2,
research/n5/plans/2026-11-17_kat_stage2_format_converter.md).

tools/convert.py takes its weights from a loaded engine; this family has no engine yet and its checkpoint is larger
than the host's RAM, so the file is planned from the configuration (every offset and the header's length are known
before a weight is read), then filled tensor by tensor with plain reads, hashing as it writes. The header is rewritten
in place at the same length with the digests.

Stored: lm_head / embed and every projection quantised by runtime.qlinear.quantize_weight (in chunks of rows, the
same bytes); q_proj split per head into `q` and `q_gate`; norm gains as 1 + w, the router, the DeltaNet scalars and
conv, the shared-expert gate and the RoPE tables in fp32; each layer's experts as [E, slot] in the CPU kernel layout
(tools/carthage_cost/moe.py expert_cpu_offs). A reader that does not know the header's `requires` entries refuses the
file by name.

    python3 tools/convert_q35.py CHECKPOINT_DIR OUT.cbin [--layers N] [--widths JSON] [--threads T] [--max-len L]
                                 [--importance MOMENTS.pt] [--quant-plan ROWS.json ROW] [--gram DIR]

A class's width may carry "search": true (W4 only): each group's scale and offset minimise the importance-weighted
rounding error (runtime.qlinear.quantize_weight(search=True)) instead of spanning the group's min and max; the format
and the kernels are unchanged. --importance names the input second moments that weight it (IMPORTANCE_FORMAT,
measured on general text, never on evaluation tasks); without it the search weighs every input alike.

A dense class of a layer (GPTQ_CLASSES) may carry "gptq": METHOD instead (N5 G742): its codes are GPTQ's, from
kat_gptq.gptq_codes (the function evalfit.py scores, on the whole source matrix: q_proj before its split) with the
Grams of calib.py --gram in --gram DIR; METHOD is kat_gptq's ("g", "gm", "gam", "gam:0.1"). The stored format is
unchanged. --quant-plan ROWS.json ROW takes the widths from one row of an evalfit rows file ({class: [bits, group,
method]}, plan_widths). The header's quant.classes state each class's method and quant.gram the Gram files' digests.
Convert with the thread count the row was scored with: GPTQ's sums are not promised equal across thread counts.

--layers N writes the first N layers only, as a file marked partial (the first-layer check). OUT.cbin.convert.json
records the peak RSS after each stage and the seconds per stage.
"""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import resource
import sys
import time
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cbin_checksum  # noqa: E402
import cbin_header  # noqa: E402
from carthage_cost.moe import expert_cpu_offs, expert_raw_bytes  # noqa: E402
from runtime.engine import _ST_FLOAT, UNREAD_OK, FloatCheckpoint, ModelConfig, rope_tables  # noqa: E402
from runtime.qlinear import pack_w4, pack_w8, quantize_weight  # noqa: E402

DTYPES = {torch.int32: "i32", torch.float16: "f16", torch.float32: "f32", torch.uint8: "u8", torch.int8: "i8"}
ITEMSIZE = {"i32": 4, "f16": 2, "f32": 4, "u8": 1, "i8": 1}
ROWS = 4096  # output rows quantised at a time: a bound on working memory, not a numerics choice (the bytes are equal)
PARTS = ("gate", "up", "down")
# the measured default set (S3 on held-out tasks, FIXES G516): W4 group 128 with offsets everywhere, the embedding
# and attention v W8 (symmetric)
DEFAULT_WIDTHS = {c: {"bits": 8 if c in ("embed", "v") else 4, "group": 128} for c in (
    "head", "embed", "experts", "shared", "q", "q_gate", "k", "v", "o", "dn_qkv", "dn_z", "dn_out")}
IMPORTANCE_FORMAT = "carthage-input-moments/1"
# the classes GPTQ may quantise: a layer's dense linears, the ones evalfit.py scores with it (never the experts' slots,
# the head or the embedding)
GPTQ_CLASSES = ("shared", "q", "q_gate", "k", "v", "o", "dn_qkv", "dn_z", "dn_out")
KAT_GPTQ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "research/n5/results/n37/format/tools/kat_gptq.py")
SOURCE_FILES = ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
ZERO_SHA = "0" * 64

Chunks = Iterable[bytes]


class Entry(NamedTuple):
    """One stored tensor of the plan."""
    name: str
    dtype: str
    shape: Tuple[int, ...]


def kat_gptq():  # noqa: ANN201
    """The experiment's GPTQ module (one implementation: the converter stores what evalfit.py scored), loaded on use."""
    if "kat_gptq" not in sys.modules:
        spec = importlib.util.spec_from_file_location("kat_gptq", KAT_GPTQ)
        assert spec and spec.loader
        sys.modules["kat_gptq"] = mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules["kat_gptq"]
            raise
    return sys.modules["kat_gptq"]


def plan_widths(row: dict) -> Dict[str, dict]:
    """One row of an evalfit rows file, {class: [bits, group] or [bits, group, method]}, as a width spec: method "s"
    is the search, "g..." GPTQ (kat_gptq's method names)."""
    out: Dict[str, dict] = {}
    for cls, sp in row.items():
        if not isinstance(sp, (list, tuple)) or len(sp) not in (2, 3) or not isinstance(
                sp[-1], str if len(sp) == 3 else int):
            raise ValueError(f"plan: {cls}: {sp!r} is not [bits, group] or [bits, group, method]")
        out[cls] = {"bits": sp[0], "group": sp[1]}
        if len(sp) == 3 and sp[2] == "s":
            out[cls]["search"] = True
        elif len(sp) == 3 and sp[2].startswith("g"):
            out[cls]["gptq"] = sp[2]
        elif len(sp) == 3:
            raise ValueError(f"plan: {cls}: unknown method {sp[2]!r}")
    return out


def resolve_widths(spec: Optional[dict]) -> Dict[str, dict]:
    """{class: {bits, group, symmetric}}: the defaults with `spec` ({class: {bits / group / symmetric}}) over them."""
    out = {}
    keys = {"bits", "group", "symmetric", "search", "gptq"}
    for cls, d in DEFAULT_WIDTHS.items():
        w = dict(d)
        over = (spec or {}).get(cls, {})
        if set(over) - keys:
            raise ValueError(f"widths: {cls}: unknown keys {sorted(set(over) - keys)}")
        w.update(over)
        if "search" in w:  # written only when on, so a file without it has the header it always had
            if not isinstance(w["search"], bool):
                raise ValueError(f"widths: {cls}: search must be true or false")
            if w["search"] and w["bits"] != 4:
                raise ValueError(f"widths: {cls}: the error-minimising search is a W4 option")
            if not w["search"]:
                del w["search"]
        if w["bits"] not in (4, 8):
            raise ValueError(f"widths: {cls}: bits must be 4 or 8, got {w['bits']}")
        if w["group"] <= 0 or w["group"] % 64:
            raise ValueError(f"widths: {cls}: group {w['group']} is not a multiple of 64")
        # quantize_weight has one form per width: W4 with offsets, W8 symmetric
        if w.setdefault("symmetric", w["bits"] == 8) != (w["bits"] == 8):
            raise ValueError(f"widths: {cls}: the shared quantiser has no "
                             f"{'symmetric W4' if w['bits'] == 4 else 'W8 with offsets'} form")
        if "gptq" in w:  # written only when set, as the search
            if cls not in GPTQ_CLASSES or w.get("search") or not isinstance(w["gptq"], str):
                raise ValueError(f"widths: {cls}: GPTQ is one method name, on one of {sorted(GPTQ_CLASSES)}, "
                                 "without the search")
            kat_gptq().parse_method(w["gptq"], w["bits"])  # refuses an unknown method by the experiment's own rule
        if cls == "experts" and w["bits"] != 4:
            raise ValueError("widths: experts: the CPU slot layout holds W4 only")
        out[cls] = w
    unknown = sorted(set(spec or {}) - set(out))
    if unknown:
        raise ValueError(f"widths: unknown classes {unknown}; known: {sorted(out)}")
    return out


def quantize_rows(W: torch.Tensor, bits: int, group: int, rows: int = ROWS, imp: Optional[torch.Tensor] = None,
                  search: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """quantize_weight(W, bits, group, imp, search), `rows` output rows at a time: a group lies along one row, so the
    chunks are independent and the result is the same bytes."""
    n = W.shape[0]
    if n <= rows:
        return quantize_weight(W, bits, group, imp=imp, search=search)
    out: List[Optional[torch.Tensor]] = []
    for n0 in range(0, n, rows):
        part = quantize_weight(W[n0:n0 + rows], bits, group, imp=imp, search=search)
        if not out:
            out = [None if t is None else torch.empty(t.shape[0], n, dtype=t.dtype) for t in part]
        for dst, t in zip(out, part, strict=True):
            if dst is not None and t is not None:
                dst[:, n0:n0 + t.shape[1]] = t
    qw, sc, off = out
    assert qw is not None and sc is not None
    return qw, sc, off


class Importance:
    """An input-moment file (IMPORTANCE_FORMAT): {"sum": {source weight name: float64 [K] sum of x_k^2 over the rows
    that reached that linear}, "n": {name: rows}, "meta": {...}}. The gate and up projections share one input, stored
    under gate_proj's name. A dense linear's importance is its mean square; a routed expert's is pooled with its
    layer's (empirical Bayes, the prior weighted as the layer's mean row count per expert), so an expert the text
    rarely reached takes mostly the layer's moments and one it never reached exactly them."""

    def __init__(self, path: str):
        import io
        with open(path, "rb") as f:
            data = f.read()  # one read: the bytes hashed are the bytes loaded
        blob = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if not isinstance(blob, dict) or blob.get("format") != IMPORTANCE_FORMAT:
            raise ValueError(f"{path}: not an importance file of format {IMPORTANCE_FORMAT}")
        self.sum: Dict[str, torch.Tensor] = blob["sum"]
        if any(isinstance(v, bool) or not isinstance(v, int) for v in blob["n"].values()):
            raise ValueError(f"{path}: a row count that is not an integer")
        self.n: Dict[str, int] = dict(blob["n"])
        if set(self.sum) != set(self.n) or any(v < 0 for v in self.n.values()) or any(
                t.dim() != 1 or not bool(torch.isfinite(t).all()) or bool((t < 0).any()) for t in self.sum.values()):
            raise ValueError(f"{path}: the sums and the row counts do not form an importance file")
        if any(self.n[k] == 0 and bool((t != 0).any()) for k, t in self.sum.items()):
            raise ValueError(f"{path}: a non-zero sum over zero rows")
        meta = blob.get("meta", {})
        self.record = {"sha256": hashlib.sha256(data).hexdigest(), "meta": {k: meta[k] for k in ("texts", "tokens") if k in meta}}
        self._pooled: Dict[Tuple[int, str], Tuple[torch.Tensor, float]] = {}

    @staticmethod
    def _key(name: str) -> str:
        return name.replace("up_proj.weight", "gate_proj.weight")

    def dense(self, name: str, k: int) -> torch.Tensor:
        key = self._key(name)
        if key not in self.sum or self.n[key] == 0:
            raise ValueError(f"importance: no rows for {name}")
        if self.sum[key].shape != (k,):
            raise ValueError(f"importance: {name}: {tuple(self.sum[key].shape)} for {k} inputs")
        return self.sum[key] / self.n[key]  # float64: quantize_weight normalises before narrowing

    def expert(self, li: int, e: int, part: str, k: int, n_experts: int) -> torch.Tensor:
        key = self._key(f"model.layers.{li}.mlp.experts.{e}.{part}_proj.weight")
        pk = (li, "down" if part == "down" else "gate")
        if pk not in self._pooled:
            own = [k_ for k_ in (f"model.layers.{li}.mlp.experts.{j}.{pk[1]}_proj.weight" for j in range(n_experts))
                   if k_ in self.sum]  # exactly the model's experts: a stray entry is never pooled
            rows = sum(self.n[k_] for k_ in own)
            if not rows:
                raise ValueError(f"importance: no expert rows in layer {li} ({pk[1]})")
            self._pooled[pk] = (torch.stack([self.sum[k_] for k_ in own]).sum(0) / rows, rows / n_experts)
        mu, n0 = self._pooled[pk]
        s, n = self.sum.get(key), self.n.get(key, 0)
        v = mu if s is None or n == 0 else (s + n0 * mu) / (n + n0)
        if v.shape != (k,):
            raise ValueError(f"importance: layer {li} expert {e} {part}: {tuple(v.shape)} for {k} inputs")
        return v


def split_q(qp: torch.Tensor, heads: int, head_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """q_proj [heads * 2 D, K] -> (query [heads * D, K], gate [heads * D, K]): head h owns 2 D consecutive rows,
    its query first, then its gate (runtime/engine.py FloatOracle.layer views the output [n, heads, 2 D])."""
    v = qp.view(heads, 2, head_dim, qp.shape[1])
    return v[:, 0].reshape(heads * head_dim, -1), v[:, 1].reshape(heads * head_dim, -1)


class Model:
    """What the plan and the writer share: the configuration, the widths and the tensors to store, in file order."""

    def __init__(self, path: str, widths: Optional[dict], max_len: int, n_layers: Optional[int],
                 importance: Optional[Importance] = None, gram: Optional[str] = None):
        self.path, self.max_len, self.importance = path, max_len, importance
        self.cfg = cfg = ModelConfig.from_dir(path)
        refused = [name for name, on in (
            (f"model_type {cfg.model_type!r}", cfg.model_type != "qwen3_5_moe"), ("tied embeddings", cfg.tie_embeddings),
            ("dense MLP layers", not (cfg.num_experts and all(cfg.moe_layers))),
            ("no gated shared expert", not cfg.shared_expert), ("biases", cfg.qkv_bias or cfg.o_bias or cfg.mlp_bias),
            ("attention without q / k head norms", not cfg.qk_head_norm), ("no output gate", not cfg.attn_gate),
            ("norms stored as the gain", not cfg.norm_offset), ("a weight transform", cfg.qk_permute)) if on]
        if refused:
            raise ValueError(f"{path}: convert_q35 does not handle: {', '.join(refused)}")
        self.n_layers = cfg.layers if n_layers is None else n_layers
        if not 1 <= self.n_layers <= cfg.layers:
            raise ValueError(f"--layers {n_layers} is outside 1 .. {cfg.layers}")
        if max_len < 1:
            raise ValueError(f"--max-len {max_len} is below 1")
        self.widths = resolve_widths(widths)
        self.sh_inter = int(cfg.raw.get("shared_expert_intermediate_size", cfg.intermediate))
        self.dn = cfg.deltanet_layers or (False,) * cfg.layers
        self.dn_qkv = 2 * cfg.dn_key_heads * cfg.dn_key_dim + cfg.dn_value_heads * cfg.dn_value_dim
        self.dn_v = cfg.dn_value_heads * cfg.dn_value_dim
        eg = self.widths["experts"]["group"]
        self.slot_bytes = expert_raw_bytes(cfg.hidden, cfg.intermediate, eg, symmetric=False)
        self.slot_offs = expert_cpu_offs(cfg.hidden, cfg.intermediate, eg, symmetric=False)
        self.linears: Dict[str, dict] = {}
        self.entries: List[Entry] = []
        self.planned: set = {"experts"}  # the classes of the planned tensors (every layer has its experts' slots)
        self._plan()
        if importance is not None and not any(self.widths[c].get("search") for c in self.planned):
            raise ValueError("an importance file is given, but no planned tensor has the search on: nothing would read it")
        self.grams, self.gram_record = None, None
        if (gram is not None) != any("gptq" in self.widths[c] for c in self.planned):
            raise ValueError("--gram and a planned class with a GPTQ method come together: one without the other")
        if gram is not None:  # every layer has a planned GPTQ class or none (`shared`, or a mixer of each kind)
            names = [f"layer_{li}.pt" for li in range(self.n_layers)
                     if any("gptq" in self.widths[c] for _, c, _, _, _ in self.layer_linears(li))]
            missing = [f for f in names if not os.path.isfile(os.path.join(gram, f))]
            if missing:
                raise ValueError(f"{gram}: no Gram file for {missing[:8]}")
            files = {f: file_sha256(os.path.join(gram, f)) for f in names}
            self.gram_record = {"sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                                "files": files}
            self.grams = kat_gptq().Grams(gram)

    # ---- the source: every checkpoint tensor and its shape, from the configuration --------------------------------
    def layer_linears(self, li: int) -> List[Tuple[str, str, str, int, int]]:
        """(stored name, class, source name, n, k) of layer li's quantised matrices outside the experts' slots."""
        cfg, H = self.cfg, self.cfg.hidden
        qd, kvd = cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim
        if self.dn[li]:
            mix = [("dn_qkv", "dn_qkv", "linear_attn.in_proj_qkv.weight", self.dn_qkv, H),
                   ("dn_z", "dn_z", "linear_attn.in_proj_z.weight", self.dn_v, H),
                   ("dn_out", "dn_out", "linear_attn.out_proj.weight", H, self.dn_v)]
        else:
            mix = [("q", "q", "self_attn.q_proj.weight", qd, H), ("q_gate", "q_gate", "self_attn.q_proj.weight", qd, H),
                   ("k", "k", "self_attn.k_proj.weight", kvd, H), ("v", "v", "self_attn.v_proj.weight", kvd, H),
                   ("o", "o", "self_attn.o_proj.weight", H, qd)]
        return mix + [(f"sh_{m}", "shared", f"mlp.shared_expert.{m}_proj.weight",
                       H if m == "down" else self.sh_inter, self.sh_inter if m == "down" else H) for m in PARTS]

    def layer_fixed(self, li: int) -> List[Tuple[str, str, Tuple[int, ...], bool]]:
        """(stored name, source name, source shape, is a 1 + w gain) of layer li's fp32 tensors before the router."""
        cfg, H = self.cfg, self.cfg.hidden
        out: List[Tuple[str, str, Tuple[int, ...], bool]] = [
            ("in_norm", "input_layernorm.weight", (H,), True), ("post_norm", "post_attention_layernorm.weight", (H,), True)]
        if not self.dn[li]:
            return out + [("q_norm", "self_attn.q_norm.weight", (cfg.head_dim,), True),
                          ("k_norm", "self_attn.k_norm.weight", (cfg.head_dim,), True)]
        vh = cfg.dn_value_heads
        return out + [("dn_a", "linear_attn.in_proj_a.weight", (vh, H), False),
                      ("dn_b", "linear_attn.in_proj_b.weight", (vh, H), False),
                      ("dn_conv", "linear_attn.conv1d.weight", (self.dn_qkv, 1, cfg.dn_conv), False),
                      ("dn_A_log", "linear_attn.A_log", (vh,), False), ("dn_dt_bias", "linear_attn.dt_bias", (vh,), False),
                      ("dn_norm", "linear_attn.norm.weight", (cfg.dn_value_dim,), False)]  # dn_norm: a plain gain

    def source_shapes(self) -> Dict[str, Tuple[int, ...]]:
        """Every tensor the checkpoint must hold (canonical names), with its shape."""
        cfg, H, I = self.cfg, self.cfg.hidden, self.cfg.intermediate
        s: Dict[str, Tuple[int, ...]] = {"lm_head.weight": (cfg.vocab, H), "model.embed_tokens.weight": (cfg.vocab, H),
                                         "model.norm.weight": (H,)}
        for li in range(cfg.layers):
            p = f"model.layers.{li}."
            for _, src, shape, _ in self.layer_fixed(li):
                s[p + src] = shape
            for stored, _, src, n, k in self.layer_linears(li):
                s[p + src] = (2 * n, k) if stored in ("q", "q_gate") else (n, k)
            s[p + "mlp.gate.weight"] = (cfg.num_experts, H)
            s[p + "mlp.shared_expert_gate.weight"] = (1, H)
            for e in range(cfg.num_experts):
                for m in PARTS:
                    s[f"{p}mlp.experts.{e}.{m}_proj.weight"] = (H, I) if m == "down" else (I, H)
        return s

    def check_source(self, ckpt: FloatCheckpoint) -> None:
        """Refuses a checkpoint with a tensor the file would drop, without one it needs, or with another shape."""
        want = self.source_shapes()
        for k, (full, off, dt, shape) in ckpt.where.items():  # a truncated shard fails here, not at its last tensor
            if off + math.prod(shape) * _ST_FLOAT[dt].itemsize > os.path.getsize(full):
                raise ValueError(f"{full}: {k}: data beyond the file (a truncated shard)")
            if k in want and _ST_FLOAT[dt].itemsize > 4:
                raise ValueError(f"{full}: {k}: {dt} would be rounded to fp32")
        unknown = sorted(k for k in set(ckpt.where) - set(want) if not any(p.fullmatch(k) for p, _ in UNREAD_OK))
        missing = sorted(set(want) - set(ckpt.where))
        shapes = sorted(k for k in set(want) & set(ckpt.where) if tuple(ckpt.where[k][3]) != want[k])
        if unknown or missing or shapes:
            raise ValueError(f"{self.path}: {len(unknown)} tensor(s) the converter does not store {unknown[:8]}, "
                             f"{len(missing)} it needs and the checkpoint lacks {missing[:8]}, "
                             f"{len(shapes)} of another shape than the configuration gives {shapes[:8]}")

    # ---- the plan ---------------------------------------------------------------------------------------------------
    def _linear(self, name: str, cls: str, n: int, k: int) -> None:
        w = self.widths[cls]
        self.planned.add(cls)
        if k % w["group"]:
            raise ValueError(f"widths: {cls}: group {w['group']} does not divide {name}'s {k} inputs")
        self.linears[name] = {"bits": w["bits"], "group": w["group"], "n": n, "k": k, "has_offsets": w["bits"] == 4,
                              "has_bias": False}
        self.entries.append(Entry(f"{name}.qweight", "i32", (k // 8 if w["bits"] == 4 else k // 4, n)))
        self.entries.append(Entry(f"{name}.scales", "f16", (k // w["group"], n)))
        if w["bits"] == 4:
            self.entries.append(Entry(f"{name}.offsets", "f16", (k // w["group"], n)))

    def _plan(self) -> None:
        cfg, H = self.cfg, self.cfg.hidden
        if H % self.widths["experts"]["group"] or cfg.intermediate % self.widths["experts"]["group"]:
            raise ValueError(f"widths: experts: group {self.widths['experts']['group']} does not divide the experts")
        self._linear("lm_head", "head", cfg.vocab, H)
        self._linear("embed", "embed", cfg.vocab, H)
        rot = cfg.rotary_dim or cfg.head_dim
        self.entries += [Entry("final_norm", "f32", (H,)), Entry("rope_cos", "f32", (self.max_len, rot)),
                         Entry("rope_sin", "f32", (self.max_len, rot))]
        for li in range(self.n_layers):
            p = f"layers.{li}."
            for stored, _, shape, _ in self.layer_fixed(li):
                # the depthwise conv [channels, 1, kernel] is stored [channels, kernel]
                self.entries.append(Entry(p + stored, "f32", (shape[0], shape[2]) if stored == "dn_conv" else shape))
            lin = self.layer_linears(li)
            for stored, cls, _, n, k in lin[:-3]:
                self._linear(p + stored, cls, n, k)
            self.entries.append(Entry(p + "router", "f32", (cfg.num_experts, H)))
            self.entries.append(Entry(p + "experts", "u8", (cfg.num_experts, self.slot_bytes)))
            for stored, cls, _, n, k in lin[-3:]:
                self._linear(p + stored, cls, n, k)
            self.entries.append(Entry(p + "sh_router", "f32", (H,)))

    def table(self) -> Tuple[Dict[str, dict], int]:
        """(the header's tensor table with placeholder digests, the blob region's size)."""
        table, off = {}, 0
        for e in self.entries:
            nbytes = ITEMSIZE[e.dtype] * int(torch.tensor(e.shape).prod())
            table[e.name] = {"offset": off, "nbytes": nbytes, "dtype": e.dtype, "shape": list(e.shape), "sha256": ZERO_SHA}
            off += cbin_header.align(nbytes)
        return table, off

    def header(self, source: dict) -> dict:
        cfg, w = self.cfg, self.widths
        config = dataclasses.asdict(cfg)
        config.pop("raw")
        # as tools/convert.py: options at their defaults are not written
        for k, default in (("norm_kind", "rms"), ("rotary_dim", 0), ("mlp_gated", True)):
            if config.get(k) == default:
                config.pop(k)
        config.pop("deltanet_layers")
        config["layer_types"] = ["deltanet" if d else "attention" for d in self.dn]
        config["eos_token_ids"] = list(cfg.eos_token_ids)
        config["tied_embeddings"] = False
        config["hadamard"] = False
        config["moe"] = {"slot_bytes": self.slot_bytes, "offs": self.slot_offs, "inter": cfg.intermediate,
                         "group": w["experts"]["group"], "bits": [4, 4, 4], "layers": [bool(m) for m in cfg.moe_layers],
                         "layout": "cpu", "symmetric": False}
        requires = ["layer_types", "attn_gate"] + ["partial_rotary"] * bool(cfg.rotary_dim) + ["moe_cpu_slots", "f32_norms"]
        head: dict = {"format": 1, "requires": requires}
        if self.n_layers != cfg.layers:  # not the model: no reader may load it as one
            head["requires"] = requires + ["partial_layers"]
            head["partial_layers"] = self.n_layers
        quant: dict = {"table_sha256": None, "classes": {c: dict(w[c]) for c in sorted(w)}}
        if self.importance is not None:
            quant["importance"] = self.importance.record
        if self.gram_record is not None:
            quant["gram"] = self.gram_record
        head.update({"source": source, "config": config, "quant": quant,
                     "linears": self.linears, "tensors": self.table()[0], "blob_sha256": ZERO_SHA})
        return head

    # ---- the tensors, in the plan's order -----------------------------------------------------------------------------
    def _imp(self, cls: str, source: str, k: int) -> Optional[torch.Tensor]:
        """The importance a class's search weighs `source` (a checkpoint name) by; None: no search, or unweighted."""
        if not self.widths[cls].get("search") or self.importance is None:
            return None
        return self.importance.dense(source, k)

    def _quantised(self, name: str, cls: str, W: torch.Tensor, source: str, half: Optional[bool] = None
                   ) -> Iterator[Tuple[str, torch.Tensor]]:
        """half: W is q_proj and the stored matrix its query (False) or gate (True) rows."""
        w, cfg = self.widths[cls], self.cfg
        if "gptq" in w:  # on the whole source matrix, as evalfit.py scores it; the rows are taken from the codes
            assert self.grams is not None
            q, sc, off = kat_gptq().gptq_codes(W, self.grams.get(source, W.shape[1]), w["bits"], w["group"], w["gptq"],
                                               name=source)
            if half is not None:
                def rows(t: torch.Tensor) -> torch.Tensor:
                    return split_q(t, cfg.heads, cfg.head_dim)[half]
                q, sc = rows(q), rows(sc.t().contiguous()).t()
                off = None if off is None else rows(off.t().contiguous()).t()
            qw = (pack_w4 if w["bits"] == 4 else pack_w8)(q.t().contiguous())
        else:
            if half is not None:
                W = split_q(W, cfg.heads, cfg.head_dim)[half]
            qw, sc, off = quantize_rows(W, w["bits"], w["group"], imp=self._imp(cls, source, W.shape[1]),
                                        search=bool(w.get("search")))
        yield f"{name}.qweight", qw
        yield f"{name}.scales", sc
        if off is not None:
            yield f"{name}.offsets", off

    def _slots(self, ckpt: FloatCheckpoint, li: int) -> Iterator[bytes]:
        """Layer li's experts, one CPU-layout slot at a time (native/engine_load.cu's order: the three weight blocks,
        then scales and offsets per part)."""
        import carthage_cpu  # the engines' own repacking (kernels/cpu_moe.cpp cm_to_cpu_layout)
        g, search = self.widths["experts"]["group"], bool(self.widths["experts"].get("search"))
        cfg = self.cfg

        def imp(e: int, m: str) -> Optional[torch.Tensor]:
            if not search or self.importance is None:
                return None
            return self.importance.expert(li, e, m, cfg.intermediate if m == "down" else cfg.hidden, cfg.num_experts)
        for e in range(cfg.num_experts):
            cpu = [carthage_cpu.to_cpu_layout(
                *quantize_weight(ckpt.get(f"model.layers.{li}.mlp.experts.{e}.{m}_proj.weight"), 4, g,
                                 imp=imp(e, m), search=search), g, False)
                for m in PARTS]
            raw = b"".join(c[0].numpy().tobytes() for c in cpu)
            raw += b"".join(c[1].numpy().tobytes() + c[2].numpy().tobytes() for c in cpu)
            if cbin_header.align(len(raw)) != self.slot_bytes:
                raise RuntimeError(f"layer {li} expert {e}: slot of {len(raw)} bytes, the plan has {self.slot_bytes}")
            yield raw + b"\0" * (self.slot_bytes - len(raw))

    def head_tensors(self, ckpt: FloatCheckpoint, what: str) -> Iterator[Tuple[str, torch.Tensor]]:
        """what: lm_head | embed (with the final norm and the RoPE tables after it)."""
        cfg = self.cfg
        if what == "lm_head":
            yield from self._quantised("lm_head", "head", ckpt.get("lm_head.weight"), "lm_head.weight")
            return
        yield from self._quantised("embed", "embed", ckpt.get("model.embed_tokens.weight"), "model.embed_tokens.weight")
        yield "final_norm", 1.0 + ckpt.get("model.norm.weight").float()
        cos, sin = rope_tables(cfg, cfg.rope_theta, cfg.raw.get("rope_scaling"), self.max_len, "cpu", torch.float32)
        yield "rope_cos", cos
        yield "rope_sin", sin

    def layer_tensors(self, ckpt: FloatCheckpoint, li: int) -> Iterator[Tuple[str, "torch.Tensor | Chunks"]]:
        p, src = f"layers.{li}.", f"model.layers.{li}."
        for stored, name, _, gain in self.layer_fixed(li):
            t = ckpt.get(src + name).float()  # bf16 -> fp32 is exact; 1 + w is the fp32 sum
            yield p + stored, (1.0 + t if gain else t[:, 0, :] if stored == "dn_conv" else t)
        lin = self.layer_linears(li)
        for stored, cls, name, _, _ in lin[:-3]:
            yield from self._quantised(p + stored, cls, ckpt.get(src + name), src + name,
                                       stored == "q_gate" if stored in ("q", "q_gate") else None)
        yield p + "router", ckpt.get(src + "mlp.gate.weight").float()
        yield p + "experts", self._slots(ckpt, li)
        for stored, cls, name, _, _ in lin[-3:]:
            yield from self._quantised(p + stored, cls, ckpt.get(src + name), src + name)
        yield p + "sh_router", ckpt.get(src + "mlp.shared_expert_gate.weight").float().reshape(-1)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def source_record(path: str) -> dict:
    """What the file was made from, as digests (never a path): the shards, config.json and the tokenizer files."""
    names = sorted(os.listdir(path))
    rec: dict = {"shards": {f: file_sha256(os.path.join(path, f)) for f in names if f.endswith(".safetensors")},
                 "config_sha256": file_sha256(os.path.join(path, "config.json")), "revision": None,
                 "files": {f: file_sha256(os.path.join(path, f)) for f in SOURCE_FILES if f in names}}
    return rec


def convert(src: str, out: str, max_len: int = 32768, threads: int = 8, n_layers: Optional[int] = None,
            widths: Optional[dict] = None, importance: Optional[str] = None, gram: Optional[str] = None) -> dict:
    """Writes `out` (through out + ".tmp", renamed when complete and verified); returns the run's statistics."""
    import carthage_cpu
    if not 1 <= threads <= (os.cpu_count() or 1):
        raise ValueError(f"--threads {threads} is outside 1 .. {os.cpu_count()}")
    model = Model(src, widths, max_len, n_layers, Importance(importance) if importance else None, gram)
    ckpt = FloatCheckpoint(src)
    model.check_source(ckpt)
    torch.set_num_threads(threads)
    carthage_cpu.set_threads(threads)
    seconds: dict = {"layers": []}
    rss: List[dict] = []
    t0 = time.perf_counter()

    def lap() -> float:
        nonlocal t0
        t1 = time.perf_counter()
        dt, t0 = t1 - t0, t1
        return round(dt, 3)

    def mark(after: str) -> None:
        rss.append({"after": after, "ru_maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})

    header = model.header(source_record(src))
    seconds["hash_source"] = lap()
    table, blob_bytes = header["tensors"], model.table()[1]
    first = cbin_header.encode_header(header)
    blob = hashlib.sha256()
    todo = iter(model.entries)
    tmp = f"{out}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as f, torch.no_grad():
            f.write(first)

            def put(name: str, t: "torch.Tensor | Chunks") -> None:
                e, row = next(todo), table[name]
                if e.name != name or f.tell() != len(first) + row["offset"]:
                    raise RuntimeError(f"{name}: written out of the planned order (expected {e.name})")
                if isinstance(t, torch.Tensor):
                    if DTYPES.get(t.dtype) != e.dtype or tuple(t.shape) != e.shape:
                        raise RuntimeError(f"{name}: {t.dtype} {tuple(t.shape)}, the plan has {e.dtype} {e.shape}")
                    t = [t.contiguous().view(-1).view(torch.uint8).numpy().tobytes()]
                own, n = hashlib.sha256(), 0
                for raw in t:
                    f.write(raw)
                    own.update(raw)
                    blob.update(raw)
                    n += len(raw)
                if n != row["nbytes"]:
                    raise RuntimeError(f"{name}: {n} bytes written, the plan has {row['nbytes']}")
                pad = b"\0" * (-n % cbin_header.ALIGN)
                f.write(pad)
                blob.update(pad)
                row["sha256"] = own.hexdigest()

            for what in ("lm_head", "embed"):
                for name, t in model.head_tensors(ckpt, what):
                    put(name, t)
                seconds[what] = lap()
                mark(what)
            for li in range(model.n_layers):
                for name, t in model.layer_tensors(ckpt, li):
                    put(name, t)
                seconds["layers"].append(lap())
                mark(f"layer {li}")
            if next(todo, None) is not None or f.tell() != len(first) + blob_bytes:
                raise RuntimeError("the file does not end where the plan does")
            header["blob_sha256"] = blob.hexdigest()
            cbin_header.rewrite_header_in_place(f, header, len(first))
            f.flush()
            os.fsync(f.fileno())
        seconds["finish"] = lap()
        if cbin_checksum.verify(tmp) is not True:  # the bytes on disk, re-read
            raise RuntimeError(f"{tmp}: the written blob does not hash to the header's blob_sha256")
        seconds["verify"] = lap()
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return {"file_bytes": len(first) + blob_bytes, "header_bytes": len(first), "tensors": len(table),
            "layers_written": model.n_layers, "layers": model.cfg.layers, "threads": threads, "max_len": max_len,
            "blob_sha256": header["blob_sha256"], "seconds": seconds, "rss_kb": rss}


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("checkpoint", help="the checkpoint directory (safetensors shards, config.json)")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=None, help="write the first N layers only (a partial file)")
    ap.add_argument("--widths", default=None, help='JSON over the defaults, e.g. {"head": {"bits": 8}}')
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--max-len", type=int, default=32768, help="positions covered by the stored RoPE tables")
    ap.add_argument("--importance", default=None, help=f"input second moments ({IMPORTANCE_FORMAT}) for the search")
    ap.add_argument("--quant-plan", nargs=2, metavar=("ROWS.json", "ROW"), default=None,
                    help="the widths from one row of an evalfit rows file ({class: [bits, group, method]})")
    ap.add_argument("--gram", default=None, help="calib.py --gram's directory, for the classes with a GPTQ method")
    a = ap.parse_args()
    widths = json.loads(a.widths) if a.widths else None
    if a.quant_plan:
        with open(a.quant_plan[0]) as f:
            rows = json.load(f)
        if a.widths or a.quant_plan[1] not in rows:
            ap.error(f"--quant-plan: no --widths with it, and ROW is one of {sorted(rows)}")
        widths = plan_widths(rows[a.quant_plan[1]])
    stats = convert(a.checkpoint, a.out, max_len=a.max_len, threads=a.threads, n_layers=a.layers,
                    widths=widths, importance=a.importance, gram=a.gram)
    with open(a.out + ".convert.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(f"wrote {a.out}: {stats['tensors']} tensors, {stats['file_bytes'] / 2**20:.1f} MB, "
          f"peak RSS {max(r['ru_maxrss_kb'] for r in stats['rss_kb']) / 2**20:.2f} GiB")


if __name__ == "__main__":
    main()
