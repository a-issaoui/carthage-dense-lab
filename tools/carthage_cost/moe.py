"""N5 G354: the MoE section of the cost / VRAM model. It mirrors native/engine_moe.cu, kernels/cpu_moe.cpp and the MoE
allocations of native/engine_load.cu path by path, from the .cbin header alone (the dense per-launch model cannot: MoE
has no launch plan, engine_forward.cu launch_plan refuses it).

  python3 -m tools.carthage_cost.moe MODEL.cbin [--max-len N] [--cap-mib M] [--hit H]

Inputs: the header's config (hidden, moe.inter, moe.group, moe.slot_bytes, num_experts, experts_per_tok) and tensor
table; a routing summary (hit = share of routed experts resident in VRAM, touched = experts a prefill pass routes to per
layer); RATES. Outputs are bytes by medium, launches and syncs [calc]; times are bytes / rate + counts x cost, and
every rate says whether it is measured or an estimate awaiting the calibration run.

The engine's constants are read from its source, so a changed constant changes the model or fails the import."""
import argparse
import json
import re
import struct
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from cost_model import header  # noqa: E402
from vram_model_bpts import CHUNK, MIB, context, cost  # noqa: E402


def _const(path: str, pattern: str) -> int:
    m = re.search(pattern, (ROOT / path).read_text())
    if not m:
        raise RuntimeError(f"{path} no longer matches {pattern!r}")
    return int(m.group(1))


MOE_ROWS = _const("native/engine_internal.h", r"MOE_ROWS = (\d+);")
GRAPH_MAX_ROWS = _const("native/engine_internal.h", r"GRAPH_MAX_ROWS = (\d+);")
ARGMAX_P = _const("native/ops.cu", r"#define ARGMAX_P (\d+)")
ATT_WARPS = _const("kernels/carthage_attention.cu", r"#define ATT_WARPS (\d+)")
BATCH_MIN = _const("native/engine.h", r"moe_batch_min_ = (\d+);")
SHARE = _const("native/engine.h", r"share_ = (\d+);")  # prefill pieces per expert stream (G366 d)
RING_N = _const("native/engine.h", r"ring_n_ = (\d+);")
KV8_GROUP = _const("kernels/carthage_kv8.cuh", r"KV8_GROUP = (\d+);")
DT1R_MAX_ROWS = _const("kernels/carthage_kv8.cuh", r"DT1R_MAX_ROWS = (\d+);")
GEMV_MAXM = _const("kernels/carthage_qlinear.cu", r"#define GEMV_MAXM (\d+)")  # rows launch_qlinear_pair takes
STAGE_SLOTS = 2  # engine_load.cu: for (int i = 0; i < 2; ++i) al(&stage_slot_[i], slot_bytes)
MAX_ROWS = 512  # capi_dense.cpp's default prefill chunk (CARTHAGE_DENSE_PREFILL_CHUNK)
# one-row launches of a mixer, between its layer's input norm and its residual add [counted in the engine's code; the
# whole token traced with nsys on the tiny model: research/n5/results/n35/p11/README.md]
# attention (Engine::gated_attention): quantise, q | k | v, head norms + rotary + K / V write, the gate's projection,
# attention, gate, quantise, o; deltanet (Engine::dn_mixer): quantise, the qkv / z pair, gates, conv, step, gated norm,
# quantise, out (a pass of more rows: attention_launches, deltanet_launches)
MIXER_LAUNCHES = {"attention": 8, "deltanet": 8}

# (value, label). dram / pcie / launch / sync / fixed are replaced by the calibration run's values (G354).
RATES = {
    # 962.6 MB of routed experts in 55.4 ms per token (results/n32/qa, CARTHAGE_MOE_PROF); DeepSeek-V2-Lite's cpuexp
    # gave 14.09 (docs/ROADMAP.md): the rate depends on the expert's shape, one figure per model until it is modelled
    "dram_gbs": (17.37, "measured: CPU expert bytes per second, Qwen3-Coder-30B decode (results/n32/qa)"),
    "vram_gbs": (188.1 * 0.85, "calc: 85% of the measured 188.1 GB/s read ceiling (the decode floor, FIXES D12)"),
    # multiply-accumulates per second of a batched pass (projections, experts, router, attention): the slope of the
    # 30B's 4,096-token prefill between passes of 2,048 and 4,096 rows, where the GPU's work exceeds the expert stream
    "gpu_macs": (1.75e12, "measured: fit to the 30B's work-bound prefill passes (results/n32/qd), one model"),
    "pcie_gbs": (6.32, "measured: the expert stream of a 512-row pass, 15.4 GB over 2,436 ms (results/n32/qa)"),
    "launch_us": (6.0, "estimate: one eager host launch"),
    "sync_us": (20.0, "estimate: one blocking event / stream sync"),
    # the measured 6.4 ms of a decoded token outside its CPU experts, less this model's own launches and syncs there
    # (288 x 6 us + 56 x 20 us = 2.8 ms, both estimates)
    # (it holds that model's resident reads too: a record with its own `resident` bytes is timed without it)
    "fixed_ms": (3.6, "calc: the measured 6.4 ms outside the CPU experts (results/n32/qa) less the launch and sync terms"),
    # the layer-typed family (qwen3_5_moe, KAT) [measured, research/n5/results/n35/drill/results/q35_drill.json, FIXES
    # G604, G605]: the decode attention's K / V read (a decode record's `kv` bytes), and a typed pass's attention
    # scores and values (attn_macs), serial DeltaNet step (dn_rows) and exposed launches (a batched pass); [calc,
    # fitted] the rest of a batched pass's MACs (projections, experts, router, the expert conversion)
    "attn_decode_gbs": (42.32, "measured: K / V bytes per position over decode_attention_kv1_kernel<8, 2>'s added time "
                               "from context 4,051 to 24,467 (research/n5/results/n35/drill/results/q35_drill.json)"),
    "attn_prefill_macs": (2.377e11, "measured: attention scores and values per second of the attention kernels at "
                                    "4,031 rows (research/n5/results/n35/drill/results/q35_drill.json)"),
    "dn_step_us": (35.82, "measured: dn_step_kernel per row and DeltaNet layer at 4,031 rows, a serial walk "
                          "(research/n5/results/n35/drill/results/q35_drill.json)"),
    "q35_launch_us": (1.375, "measured: the GPU's idle time per launch of the 4,031-row prompt pass, kernel-bound "
                             "(research/n5/results/n35/drill/results/q35_drill.json)"),
    "q35_macs": (1.048e12, "calc: fitted to the 4,031-row TTFT (P12's 21.28 s) with every other term at its rate; "
                           "batched passes only (research/n5/results/n35/prefill_model/q35_prefill_prediction_p1.json "
                           "calibration)"),
}


def rate(name: str) -> float:
    return RATES[name][0]


def expert_raw_bytes(hidden: int, inter: int, group: int, symmetric: bool = True) -> int:
    """engine_load.cu's CPU layout of one expert: three W4 matrices, fp16 scales, offsets only when not symmetric."""
    wb = inter * hidden // 2
    s_gu, s_d = inter * (hidden // group) * 2, hidden * (inter // group) * 2
    o = 0 if symmetric else 2 * s_gu + s_d
    return -(-(3 * wb + 2 * s_gu + s_d + o) // 256) * 256


def expert_cpu_offs(hidden: int, inter: int, group: int, symmetric: bool = True) -> list[int]:
    """Byte offsets inside that slot in the header's order, offs[3 * part + field] (part: gate, up, down; field:
    weights, scales, offsets). The slot is [gate w | up w | down w | gate s | gate o | up s | up o | down s | down o];
    a symmetric slot has no offsets (-1)."""
    wb = inter * hidden // 2
    s_gu, s_d = inter * (hidden // group) * 2, hidden * (inter // group) * 2
    offs, at = [], 3 * wb
    for part, s in enumerate((s_gu, s_gu, s_d)):
        offs += [part * wb, at, -1 if symmetric else at + s]
        at += s if symmetric else 2 * s
    return offs


def symmetric_experts(path: str, h: dict) -> bool:
    """engine_load.cu's rule (cm_offsets_symmetric): the CPU layout drops the offsets only when every routed expert's
    offsets are exactly -8 * scale; read from the file as the loader does (stops at the first expert that is not)."""
    c, mo = h["config"], h["config"]["moe"]
    if mo.get("layout") == "cpu":  # tools/convert_q35.py stores the CPU layout itself and states its symmetry
        return bool(mo["symmetric"])
    with open(path, "rb") as f:
        f.seek(8)
        base = 16 + struct.unpack("<Q", f.read(8))[0]
    base += -base % 256
    g, hid, inter = mo["group"], c["hidden"], mo["inter"]
    for li, is_moe in enumerate(mo["layers"]):
        if not is_moe:
            continue
        t = h["tensors"][f"layers.{li}.experts"]
        ex = np.memmap(path, dtype=np.uint8, mode="r", offset=base + t["offset"], shape=tuple(t["shape"]))
        for p3 in range(3):
            n = (hid // g if p3 < 2 else inter // g) * (inter if p3 < 2 else hid)
            sc = ex[:, mo["offs"][3 * p3 + 1]:][:, :2 * n].copy().view(np.float16).astype(np.float32)
            of = ex[:, mo["offs"][3 * p3 + 2]:][:, :2 * n].copy().view(np.float16).astype(np.float32)
            if not np.array_equal(of, -8.0 * sc):
                return False
    return True


def usable_vram_mib() -> float:
    """The device's usable memory (build/cudaprops' vram_bytes: what CUDA reports, below the card's nominal size)."""
    r = subprocess.run([str(ROOT / "build" / "cudaprops")], capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise SystemExit(f"build/cudaprops: rc {r.returncode}: {r.stderr[-300:]} (or pass --cap-mib)")
    return json.loads(r.stdout)["devices"][0]["vram_bytes"] / MIB


def shape(h: dict, symmetric: bool = True) -> dict:
    """The numbers every function below needs, from a .cbin header (refuses a model without experts). A header that
    stores the CPU layout states its own symmetry (tools/convert_q35.py). layer_types (qwen3_5_moe): the mixer of each
    layer, attention or Gated DeltaNet; without it every layer is attention."""
    c = h["config"]
    if "moe" not in c:
        raise SystemExit("not a MoE .cbin (no config.moe)")
    mo = c["moe"]
    if mo.get("layout") == "cpu":
        symmetric = bool(mo["symmetric"])
    types = list(c.get("layer_types") or ["attention"] * len(mo["layers"]))
    if len(types) != len(mo["layers"]) or set(types) - set(MIXER_LAUNCHES):
        raise SystemExit(f"layer type: one of {sorted(MIXER_LAUNCHES)} per layer, got {sorted(set(types))} x {len(types)}")
    E, H, T = c["num_experts"], c["hidden"], h.get("tensors", {})
    dn = types.count("deltanet")
    # DeltaNet widths (the q, k, v projection and the z / output width), then one slot's state per layer in fp32:
    # S [value heads, key dim, value dim] and the conv's window of the last dn_conv - 1 projections
    qkv = 2 * c["dn_key_heads"] * c["dn_key_dim"] + c["dn_value_heads"] * c["dn_value_dim"] if dn else 0
    z = c["dn_value_heads"] * c["dn_value_dim"] if dn else 0
    state = [c["dn_value_heads"] * c["dn_key_dim"] * c["dn_value_dim"] * 4, qkv * (c["dn_conv"] - 1) * 4] if dn else []
    routers = [t["nbytes"] for n, t in T.items() if n.endswith(".router")]
    out = {
        "layers": sum(bool(x) for x in mo["layers"]), "all_layers": len(mo["layers"]), "E": E,
        "k": c["experts_per_tok"], "H": H, "I": mo["inter"], "group": mo["group"],
        "slot_bytes": mo["slot_bytes"], "raw": expert_raw_bytes(H, mo["inter"], mo["group"], symmetric),
        "heads": c["heads"], "kv_heads": c["kv_heads"], "head_dim": c["head_dim"],
        "attn_layers": types.count("attention"), "dn_layers": dn, "dn_qkv": qkv, "dn_z": z, "dn_state": state,
        "dn_value_heads": c["dn_value_heads"] if dn else 0,
        "router": max(routers) if routers else E * H * 2,  # one layer's router as stored (fp16; f32 in this family)
        # layers with a shared expert, and those whose shared expert is gated (sigmoid of its own router row)
        "shared": len({n.split(".sh_down.")[0] for n in T if ".sh_down." in n}),
        "shared_gated": sum(n.endswith(".sh_router") for n in T),
    }
    if "layer_types" in c:
        # bytes of weights a decoded token reads: every device tensor but the experts and the routers (their own
        # terms), the embedding and the RoPE tables (one row of each)
        out["weights"] = sum(t["nbytes"] for n, t in T.items() if not n.endswith((".experts", ".router"))
                             and not n.startswith(("embed.", "rope_")))

        def kind(name: str) -> str:  # whose a tensor or a linear is: its layer's mixer, the shared expert, the tail
            p = name.split(".")
            return "tail" if p[0] != "layers" else "shared" if p[2].startswith("sh_") else types[int(p[1])]
        kinds = ("attention", "deltanet", "shared", "tail")
        # the same bytes by owner, and one row's multiply-accumulates through each owner's projections (n x k each)
        out["type_weights"] = {g: sum(t["nbytes"] for n, t in T.items() if not n.endswith((".experts", ".router"))
                                      and not n.startswith(("embed.", "rope_")) and kind(n) == g) for g in kinds}
        # (the tail's: the head's, run on the last row only; the embedding is a gather)
        out["lin_macs"] = {g: sum(v["n"] * v["k"] for n, v in h.get("linears", {}).items()
                                  if n != "embed" and kind(n) == g) for g in kinds}
        if "shared" in out["lin_macs"]:  # the gate's dot product, an f32 H-vector outside the linears (Codex s5p1 r4 #3)
            out["lin_macs"]["shared"] += out["shared_gated"] * H
    return out


def mixers(s: dict, rows: int = 1, pos: int = 0, head: bool = True) -> dict:
    """A pass of `rows` rows at `pos` cached positions through the mixers of a header with layer types, by layer
    type: launches (the mixer's, its layer's two norms and its residual add; `tail`: the embedding, then the final
    norm, the head's quantiser and GEMV when the pass makes logits: engine_forward.cu PH1 skips them on a prefill
    group that is not the last), the device bytes read and written (the weights once, K and V of every position the
    rows attend to; each DeltaNet layer's state and conv window once: dn_step holds a slot's state on chip across
    the pass's rows, kernels/carthage_deltanet.cu) and the multiply-accumulates (each projection per row, the head
    on the last row; the attention's scores and values over the rows before each row, a mean of pos + (rows + 1) / 2,
    on the attention layers only; the DeltaNet step's two passes over its state per row). One row is decode_token's
    mixer part. The work is counted, not its shape: dn_step walks the rows in order on VH x tiles blocks."""
    if rows < 1 or pos < 0:
        raise ValueError("rows >= 1 and pos >= 0")
    na, nd, w, lm = s["attn_layers"], s["dn_layers"], s["type_weights"], s["lin_macs"]
    qo, kv_pos = s["heads"] * s["head_dim"], 2 * s["kv_heads"] * s["head_dim"] * 2  # fp16 K and V of one position
    step = 2 * s["dn_state"][0] // 4 if nd else 0  # dn_step per row: S^T k, then S^T q, over VH x DK x DV
    kv = na * kv_pos * (pos + rows - 1)
    attn = na * 2 * qo * (rows * pos + rows * (rows + 1) // 2)
    return {
        # kv, attn_macs, dn_step_macs: the parts of resident and macs timed at their own rates; dn_rows: the step's
        # serial walk, rows x DeltaNet layers; kernel_bytes: the resident bytes inside the attention's and the step's
        # measured times (K / V; the recurrent state, dn_step_kernel's), which a pass does not charge again at vram_gbs
        # (seconds()); the conv window is dn_conv's and stays in the resident term (Codex r2 #2)
        "attention": {"launches": na * (attention_launches(rows) + 3), "syncs": 0,
                      "resident": w["attention"] + kv, "kv": kv, "kernel_bytes": kv,
                      "macs": rows * lm["attention"] + attn, "attn_macs": attn},
        "deltanet": {"launches": nd * (deltanet_launches(rows) + 3), "syncs": 0,
                     "resident": w["deltanet"] + 2 * nd * sum(s["dn_state"]),
                     "kernel_bytes": 2 * nd * s["dn_state"][0] if nd else 0,
                     "macs": rows * (lm["deltanet"] + nd * step), "dn_step_macs": rows * nd * step, "dn_rows": rows * nd},
        "tail": {"launches": 4 if head else 1, "syncs": 0, "resident": w["tail"] if head else 0,
                 "macs": lm["tail"] if head else 0},
    }


def _work(mix: dict) -> dict:
    """The parts of a typed pass's MACs that seconds() times at their own measured rates, summed over its mixers."""
    return {key: sum(v.get(key, 0) for v in mix.values())
            for key in ("attn_macs", "dn_step_macs", "dn_rows", "kernel_bytes")}


def _typed(rec: dict, mix: dict) -> dict:
    """rec with its `types`: the mixers' parts and, under `moe`, everything else of the record (the MoE block with
    its shared expert). Every count and byte of the record is the sum of its types'."""
    keys = [key for key, v in rec.items() if not isinstance(v, (str, dict))]
    block = {key: rec[key] - sum(m.get(key, 0) for m in mix.values()) for key in keys if key != "mixer_launches"}
    return dict(rec, types={**mix, "moe": block})


def decode_token(s: dict, hit: float = 0.0, ne1_layers: int | None = None, pos: int = 0) -> dict:
    """One decoded token on the default path (HG1, CF1; engine_moe.cu moe_block), all layers. hit = share of the
    routed experts resident in the NE1 cache; ne1_layers = layers holding at least one resident block (all when hit).
    A layer without a resident block has no hit, so hit <= ne1_layers / layers. A header with layer types
    (qwen3_5_moe) also gets what its mixers read and launch, at `pos` cached positions; a model without them has
    those inside RATES' fixed_ms and its record is unchanged."""
    L, k, H, E = s["layers"], s["k"], s["H"], s["E"]
    n1 = (L if hit > 0 else 0) if ne1_layers is None else ne1_layers
    if not 0 <= n1 <= L or not 0.0 <= hit <= n1 / L + 1e-12 or pos < 0:
        raise ValueError(f"hit {hit}, ne1_layers {n1}: 0 <= ne1_layers <= {L} and 0 <= hit <= ne1_layers / layers; pos >= 0")
    routed = L * k * s["raw"]
    mix = {}
    if "weights" in s:
        m = mixers(s, 1, pos)
        mix = {
            # the weights (the shared experts' with them), the DeltaNet state read and written, the KV cache read
            "resident": sum(v["resident"] for v in m.values()) + s["type_weights"]["shared"],
            # of which the K / V the decode attention reads, at its measured rate (seconds(), G604)
            "kv": m["attention"]["kv"],
            # per mixer; a layer's two norms (unfused for f32 gains) and its mixer's residual add; embedding, final norm,
            # the head's quantiser and GEMV, argmax (its parts, then the final reduction: two launches
            # [measured, research/n5/results/n35/p11/q35_token_nsys_counts.json])
            "mixer_launches": sum(v["launches"] for v in m.values()) + 2,
        }
    return {
        **mix,
        "dram": round((1 - hit) * routed),  # routed experts read whole from host memory (cm_experts_accumulate_row_y)
        "vram": round(hit * routed) + L * s.get("router", E * H * 2),  # resident experts + the router's weights
        # the resident experts' reads are queued before the CPU experts start and joined at ne1_ev_: concurrent
        "overlap": round(hit * routed),
        "d2h": L * (2 * k * 4 + H * 2) + n1 * k * H * 4,  # ridx, rw, h (+ NE1's k outputs)
        "h2d": L * H * 4,  # the CPU result
        # logits, route, wait_flag, f32_to_f16, add (+ NE1's six; + the shared expert's)
        "launches": L * 5 + n1 * 6 + shared_launches(s) + mix.get("mixer_launches", 0),
        "syncs": L + n1,  # hg1 event (+ NE1's event before the combine)
    }


def shared_launches(s: dict, rows: int = 1) -> int:
    """The shared expert's launches of a pass of up to MOE_ROWS rows, all layers (engine_moe.cu shared_expert_compute
    and shared_expert_add): the quantiser, gate, up, SiLU * up, the quantiser and down, its add; a gated one also the
    gate's sigmoid. 8 per gated layer [measured, nsys on the tiny qwen3_5_moe:
    research/n5/results/n35/p9/moeblock_nsys_counts.json]; the ungated 7 is [calc]. A batched pass (`rows`, engine_moe.cu
    shared_expert): gate, up and down are launch_qlinear's own count each [calc]."""
    return (7 + 3 * (qlinear_launches(rows) - 1)) * s.get("shared", 0) + s.get("shared_gated", 0)


def host_expert_bytes(s: dict, gpu_layers: int = 0) -> int:
    """Pinned host memory of the CPU experts (engine_load.cu expert_block): one block per layer that keeps its
    experts on the host, E experts in the CPU layout, rounded up to the 2 MiB huge page."""
    return (s["layers"] - gpu_layers) * -(-s["E"] * s["raw"] // (2 << 20)) * (2 << 20)


def qlinear_launches(n: float) -> int:
    """launch_qlinear's launches for n rows: PF-T64 runs the whole 128-row tiles, then a last <= 64 rows on their own."""
    return 2 if n > 128 and 0 < n % 128 <= 64 else 1


def attention_launches(rows: int = 1, qk_alike: bool = True, v_joins: bool = True) -> int:
    """Engine::gated_attention's launches for a pass of `rows` rows, its input norm and residual add apart: two
    quantisers, the norm / rotary / K / V writer, attention and the gate, then the five projections (q_gate and o:
    launch_qlinear's own count each). q, k and v are Engine::qkv's:
      one launch    launch_qlinear_tri: one row, q and k alike and 4-bit, v 4- or 8-bit with their K and group
                    (`qk_alike` and `v_joins`)
      two           launch_qlinear_pair for q | k, then v: up to GEMV_MAXM rows, q and k alike (`qk_alike`: the same
                    bits, 4 or 8, the same K and group)
      three         up to GEMV_MAXM rows with q and k of different bits or groups; above it, launch_qlinear's own
                    count each
    (with the default 4-part GEMV and CARTHAGE_GEMV_PAIR on, as shipped; kernels/carthage_qlinear.cu). KAT's q, k and
    v are alike and 4-bit: the defaults. The attention itself is one launch at every context: the two-pass decode
    paths (attn.fp16.o19, dt1, dt1r in research/n5/dispatch.json) are in the dense branch, each behind
    !cfg_.attn_gate, and gated_attention calls PA1, AS1 from long_min_pos (G613: one launch, its last block per head
    merges) or the single decode launcher (tests/test_carthage_cost_moe.py holds that against the table)."""
    if rows < 1:
        raise ValueError("rows >= 1")
    one = qlinear_launches(rows)
    if rows > GEMV_MAXM:
        qkv = 3 * one
    elif not qk_alike:
        qkv = 3
    else:
        qkv = 1 if rows == 1 and v_joins else 2
    return 5 + 2 * one + qkv


def deltanet_launches(rows: int = 1) -> int:
    """Engine::dn_mixer's launches for a pass of `rows` rows: two quantisers, gates, conv, step and gated norm, then
    the three projections. Up to GEMV_MAXM rows qkv and z share one launch (launch_qlinear_pair) and out is one;
    above, each of the three is launch_qlinear's own count."""
    if rows < 1:
        raise ValueError("rows >= 1")
    return 6 + (2 if rows <= GEMV_MAXM else 3 * qlinear_launches(rows))


def prefill_pass(s: dict, rows: int, touched: float | Callable[[int], float] | None = None, counts: list[int] | None = None,
                 pos: int = 0, resident: int = 0, head: bool = True) -> dict:
    """One prefill pass of `rows` rows over all layers. At or above BATCH_MIN: moe_block_batch, whose ring copies
    every expert of every layer over PCIe whatever the routing (FIXES G356 a), but the `resident` blocks of the NE1
    cache, read there (G359). Below: MOE_ROWS sub-chunks on the CPU
    (G356 c). touched = experts a layer's pass routes to (default: the bound min(E, rows * k)); the rows are taken as
    spread evenly over them (rows x k / touched each) unless counts gives a layer's rows per touched expert (a routing
    trace's histogram, batched path). pos = rows already in the context (the attention's work grows with it).
    A header with layer types (qwen3_5_moe) also gets its mixers' launches, bytes and work (mixers(), `head`: the pass
    makes logits) and its shared expert's, with a `types` breakdown that sums to the record; a model without them
    keeps its record."""
    L, k, H, E, raw = s["layers"], s["k"], s["H"], s["E"], s["raw"]
    rt = s.get("router", E * H * 2)
    if pos < 0 or not 0 <= resident <= L * E:
        raise ValueError("pos >= 0 and 0 <= resident <= layers x experts")
    if callable(touched) and rows >= BATCH_MIN:  # one pass, one count; sub-chunks only below BATCH_MIN
        touched = touched(rows)
    if rows < 1 or (touched is not None and not callable(touched) and not 0 <= touched <= min(E, min(rows, MOE_ROWS if rows < BATCH_MIN else rows) * k)):
        raise ValueError("rows >= 1 and 0 <= touched <= min(experts, rows x k) (per sub-chunk below BATCH_MIN)")
    if rows == 1:  # the one-row pass is the decode path (HG1: wait_flag, an event instead of the stream sync)
        return dict(decode_token(s, pos=pos), path="decode", pcie=0)  # at its position (Codex s5p1 r4 #1)
    if rows >= BATCH_MIN:
        if counts is not None:
            if touched is not None or sum(counts) != rows * k or len(counts) > E or not all(0 < n <= rows for n in counts):
                raise ValueError("counts: the rows of each touched expert, summing to rows x k (and no touched with it)")
            touched = len(counts)
        assert not callable(touched)  # resolved above for a batched pass
        t = min(E, rows * k) if touched is None else touched
        qo, ko = s["heads"] * s["head_dim"], s["kv_heads"] * s["head_dim"]
        ql = sum(qlinear_launches(n) for n in counts) if counts is not None else qlinear_launches(-(-rows * k // t) if t else 0) * t
        rec = {
            "path": "batch", "pcie": (L * E - resident) * raw + L * 2 * rows * k * 4, "dram": 0,
            "stream": (L * E - resident) * raw,  # the ring's copies run on their own stream while the experts compute
            # the router's weights per row; per touched expert the ring read, the stage slot written then read
            "vram": L * rows * rt + round(L * t * (raw + 2 * s["slot_bytes"])),
            "d2h": L * 2 * rows * k * 4, "syncs": L,
            # 2 route, f32_to_f16, add; per expert 3 conversions, gather, 2 quantise (2 each), silu, scatter and 3 qlinear
            "launches": round(L * (4 + 11 * t + 3 * ql)),
            # per row: q and o, k and v, its k experts' three matrices, the router; the attention's scores and values
            # over the rows before it (a mean of pos + (rows + 1) / 2)
            "macs": L * rows * (2 * H * qo + 2 * H * ko + k * 3 * s["I"] * H + E * H)
                    + L * 2 * qo * (rows * pos + rows * (rows + 1) // 2),
        }
        if "weights" not in s:
            return rec
        # layer types: the mixers from mixers() instead of every layer's attention; the shared expert per row
        m = mixers(s, rows, pos, head)
        ml = sum(v["launches"] for v in m.values())
        rec.update(mixer_launches=ml, launches=rec["launches"] + shared_launches(s, rows) + ml,
                   resident=sum(v["resident"] for v in m.values()) + s["type_weights"]["shared"],
                   macs=L * rows * (k * 3 * s["I"] * H + E * H) + rows * s["lin_macs"]["shared"]
                   + sum(v["macs"] for v in m.values()), **_work(m))
        return _typed(rec, m)
    # 2..MOE_ROWS rows: one sub-chunk on moe.rows_hg1 (engine_moe.cu: hg1 && S <= hg1_rows && !on_gpu; every layer's
    # experts on the host here): a wait_flag launch and one HG1 event wait per layer in place of the stream sync
    # [measured on the tiny model: tests/test_q35_prefill.py T5, FIXES G608 b]. Its resident blocks (NE1) are not
    # modelled on this path (G599 b).
    hg1 = rows <= MOE_ROWS
    chunks = [min(MOE_ROWS, rows - r) for r in range(0, rows, MOE_ROWS)]
    # touched: per sub-chunk, a number or touched(sub-chunk rows) (Codex s5p1 r2 #3: a tail's 2-row sub-chunk is not
    # charged a 16-row count)
    per = [min(E, m * k) if touched is None else touched(m) if callable(touched) else touched for m in chunks]
    # a function's values are bounded per sub-chunk (Codex s5p1 r3 #4); a number is the pass's, clamped per sub-chunk
    if callable(touched) and any(not 0 <= v <= min(E, m * k) for v, m in zip(per, chunks, strict=True)):
        raise ValueError("touched(sub-chunk rows): 0 <= touched <= min(experts, rows x k)")
    t = sum(min(v, m * k) for v, m in zip(per, chunks, strict=True))
    mix, m = {}, {}
    if "weights" in s:  # as decode_token's, at this pass's rows; a greedy caller's argmax is its own launch
        m = mixers(s, rows, pos, head)
        mix = {"mixer_launches": sum(v["launches"] for v in m.values()),
               # the shared expert runs once per sub-chunk (Codex s5p1 r2 #2)
               "resident": sum(v["resident"] for v in m.values()) + len(chunks) * s["type_weights"]["shared"],
               # the router runs on the device on this path too (Codex s5p1 #1)
               "macs": L * rows * E * H + rows * s["lin_macs"]["shared"] + sum(v["macs"] for v in m.values()),
               **_work(m)}
    rec = {
        **mix,
        "path": "rows_hg1" if hg1 else "cpu", "pcie": 0, "dram": round(L * t * raw), "vram": L * rows * rt,
        "d2h": L * rows * (2 * k * 4 + H * 2), "h2d": L * rows * H * 4,
        # 2 route + f32_to_f16 (+ the shared expert's) per sub-chunk, one add (+ rows_hg1's wait_flag)
        "launches": len(chunks) * (L * 3 + shared_launches(s)) + L + (L if hg1 else 0) + mix.get("mixer_launches", 0),
        "syncs": L * len(chunks),  # stream syncs per sub-chunk; rows_hg1: one event wait per layer
    }
    return _typed(rec, m) if m else rec


def touched_rows(s: dict, table: dict[int, float] | None = None) -> Callable[[int], float]:
    """Experts a layer's pass of `rows` rows routes to, as a function of rows: the bound min(E, rows x k) without a
    table; with one ({rows: mean distinct experts}, a routing record's), linear in log rows between its points from
    (1, k), its last value past its last point, never above the bound."""
    E, k = s["E"], s["k"]
    pts = sorted({1: float(k), **(table or {})}.items())

    def at(rows: int) -> float:
        if table is None or rows <= 1:
            return float(min(E, rows * k))
        j = next((i for i, (r, _) in enumerate(pts) if r >= rows), None)
        if j is None:
            v = pts[-1][1]
        else:
            (r0, v0), (r1, v1) = pts[j - 1], pts[j]
            v = v1 if r1 == rows else v0 + (v1 - v0) * (np.log(rows) - np.log(r0)) / (np.log(r1) - np.log(r0))
        return float(min(E, rows * k, v))
    return at


def prefill_group(s: dict, pieces: list[tuple[int, int]], resident: int = 0,
                  touched: Callable[[int], float] | None = None, head: bool = True) -> dict:
    """Batched passes sharing one expert stream (G366 d, Engine::forward on a group of pieces): `pieces` = (rows, pos) of each pass,
    all at or above BATCH_MIN. The layers run piece after piece; each layer's streamed experts are copied and
    converted once and run for every piece. The record is the passes' sum, with one stream and, per layer, one
    conversion (the ring read, the stage slot written: 3 launches) per expert of the pieces' union instead of one per
    piece touching it. touched: touched_rows' function (default: the bound); the union is its value at the group's
    rows. head: the group makes logits (its last piece only)."""
    if not pieces or any(rows < BATCH_MIN for rows, _ in pieces):
        raise ValueError(f"a group is one or more passes of at least {BATCH_MIN} rows")
    t_of = touched or touched_rows(s)
    recs = [prefill_pass(s, rows, touched=None if touched is None else t_of(rows), pos=pos, resident=resident,
                         head=head and j == len(pieces) - 1) for j, (rows, pos) in enumerate(pieces)]
    out: dict = {key: sum(r[key] for r in recs) for key in recs[0] if key not in ("path", "types")}
    each = [t_of(rows) for rows, _ in pieces]
    again = sum(each) - max(max(each), min(sum(each), t_of(sum(r for r, _ in pieces))))  # not converted again
    out.update(path="group", stream=recs[0]["stream"], pcie=out["pcie"] - out["stream"] + recs[0]["stream"],
               vram=out["vram"] - round(s["layers"] * again * (s["raw"] + s["slot_bytes"])),
               launches=out["launches"] - round(s["layers"] * 3 * again))
    if "types" not in recs[0]:
        return out
    mix = {g: {key: sum(r["types"][g][key] for r in recs) for key in recs[0]["types"][g]} for g in recs[0]["types"]
           if g != "moe"}
    return _typed(out, mix)


def pieces(n: int, R: int, start: int = 0) -> list[tuple[int, int]]:
    """The canonical cut of a prompt of n rows (stage 5, review round 1 rule 1): passes of R rows from row 0, then
    one tail of n mod R, as (rows, pos), whatever requests the rows arrived in (Engine::prefill_rows with `align`).
    start: the first row to run, a multiple of R (a restored prefix's end; 0: the whole prompt)."""
    if n < 1:
        raise ValueError(f"prompt_rows: at least 1, got {n}")
    if R < 1:
        raise ValueError(f"piece_rows: at least 1, got {R}")
    if start < 0 or start % R or start >= n:
        raise ValueError(f"start: a multiple of piece_rows {R} below prompt_rows {n}, got {start}")
    return [(min(R, n - p), p) for p in range(start, n, R)]


def groups(cut: list[tuple[int, int]], share: int = SHARE) -> list[list[tuple[int, int]]]:
    """Engine::prefill_rows' groups: consecutive batched pieces (>= BATCH_MIN rows) share one stream, up to `share`
    at a time; a run one longer than a group splits evenly (share - 1, not share + 1 alone); any other piece runs
    alone."""
    if share < 1:
        raise ValueError(f"share: at least 1, got {share}")
    out, i = [], 0
    while i < len(cut):
        g = 1
        if share > 1 and cut[i][0] >= BATCH_MIN:
            run = 1
            while i + run < len(cut) and cut[i + run][0] >= BATCH_MIN:
                run += 1
            g = run if run <= share else share - 1 if share >= 3 and run - share == 1 else share
        out.append(cut[i:i + g])
        i += g
    return out


def prefill(s: dict, n: int, R: int, share: int = SHARE, resident: int = 0,
            touched: Callable[[int], float] | None = None, committed: int = 0, restore: bool = False) -> dict:
    """A prompt of n rows in its canonical cut (pieces), run in Engine::prefill_rows' groups (groups): each group's
    record (prefill_group, or prefill_pass for a piece alone), its seconds, and the sums. committed: rows already in
    the context from an earlier request with the same prefix; restore: the last multiple of R of them is restored
    and the rest replayed with the new rows (stage 6), else the prompt is prefilled from row 0 (until stage 6 P1).
    The value depends on the prompt's rows alone (and on committed when restoring), never on how it was split."""
    if not 0 <= committed <= n:
        raise ValueError(f"committed: 0 <= committed <= prompt_rows {n}, got {committed}")
    if R < 1:  # before the restore's division (Codex s5p1 #3); pieces() refuses it the same way
        raise ValueError(f"piece_rows: at least 1, got {R}")
    if touched is not None and not callable(touched):  # Codex s5p1 r3 #2
        raise ValueError("touched: touched_rows' function of a pass's rows, not a number")
    start = min(committed, n - 1) // R * R if restore else 0  # a repeated prompt replays its last piece for its logits
    gs = groups(pieces(n, R, start), share)
    out = []
    for j, g in enumerate(gs):
        last = j == len(gs) - 1
        if len(g) > 1 or g[0][0] >= BATCH_MIN:
            rec = prefill_group(s, g, resident, touched, head=last)
        else:
            rows, pos = g[0]
            rec = prefill_pass(s, rows, touched=touched, pos=pos, resident=resident, head=last)
        out.append(dict(rec, pieces=g, seconds=seconds(rec)))
    keys = {key for r in out for key, v in r.items() if isinstance(v, (int, float))}
    return {"groups": out, "start": start, **{key: sum(r.get(key, 0) for r in out) for key in sorted(keys)}}


def ttft(s: dict, n: int, R: int, **kw) -> float:
    """Seconds from a prompt of n rows to its first token: prefill's, then the greedy argmax (its parts and the
    final reduction: 2 launches) and the token's read-back (one stream sync)."""
    p = prefill(s, n, R, **kw)
    if p["groups"][-1].get("path") == "decode":  # the decode token's record holds its argmax (Codex s5p1 r3 #5)
        return p["seconds"]
    return p["seconds"] + 2 * rate("launch_us") * 1e-6 + rate("sync_us") * 1e-6


def group_size(s: dict, R: int, resident: int = 0, touched: Callable[[int], float] | None = None) -> int:
    """The pieces per stream that hide the stream behind the work (plan D3): ceil(stream / work) of one R-row piece
    at row 0, at least 1. The work is the pass's seconds without its stream."""
    # no head: a group's earlier pieces make no logits (Codex s5p1 r4 #2)
    p = prefill_pass(s, R, touched=None if touched is None else touched(R), resident=resident, head=False)
    if p["path"] != "batch":
        return 1
    work = seconds(dict(p, stream=0, pcie=p["pcie"] - p["stream"]))
    return max(1, int(np.ceil(p["stream"] / (rate("pcie_gbs") * 1e9) / work)))


def seconds(b: dict, fixed: bool = False) -> float:
    """Time of a byte / count record under RATES (the CPU and the GPU parts are serial on these paths). A layer-typed
    record (qwen3_5_moe) is timed at its family's measured rates: a decode token's K / V (kv) at the decode
    attention's read rate; a pass's attention scores and values (attn_macs) and DeltaNet step (dn_rows, its MACs
    dn_step_macs and its K / V and state bytes, kernel_bytes, inside those kernels' times) at theirs; a batched pass's
    other MACs at the fitted q35_macs and its launches at the exposed q35_launch_us (they overlap the kernels), a row
    pass's (GEMVs) at gpu_macs and launch_us. Any other record keeps gpu_macs and launch_us."""
    ov = b.get("overlap", 0)  # VRAM bytes read while the CPU reads its DRAM bytes: the longer of the two counts
    t = max(b.get("dram", 0) / (rate("dram_gbs") * 1e9), ov / (rate("vram_gbs") * 1e9))
    st = b.get("stream", 0)  # PCIe bytes copied while the host launches and the GPU computes: the longer of the two
    kv, own = b.get("kv", 0), b.get("kernel_bytes", 0)
    typed, batched = "attn_macs" in b, b.get("path") in ("batch", "group")
    launch = rate("q35_launch_us") if typed and batched else rate("launch_us")
    work = (b.get("vram", 0) - ov + b.get("resident", 0) - kv - own) / (rate("vram_gbs") * 1e9) + b["launches"] * launch * 1e-6
    work += kv / (rate("attn_decode_gbs") * 1e9)
    if typed:
        lin = b.get("macs", 0) - b["attn_macs"] - b["dn_step_macs"]
        work += lin / rate("q35_macs" if batched else "gpu_macs")
        work += b["attn_macs"] / rate("attn_prefill_macs") + b["dn_rows"] * rate("dn_step_us") * 1e-6
    else:
        work += b.get("macs", 0) / rate("gpu_macs")
    t += max(work, st / (rate("pcie_gbs") * 1e9)) if st else work  # (the 30B: its stream up to 512 rows, its work from 1,024)
    t += (b.get("pcie", 0) - st + b.get("d2h", 0) + b.get("h2d", 0)) / (rate("pcie_gbs") * 1e9)
    t += b["syncs"] * rate("sync_us") * 1e-6
    return t + (rate("fixed_ms") * 1e-3 if fixed else 0.0)


def allocations(h: dict, max_len: int, slots: int = 1, kv: str = "fp16", ne1_blocks: int = 0, gpu_layers: int = 0,
                rows: int = MAX_ROWS, embed_host: bool = True, argmax_parts: int = ARGMAX_P, dt1_parts: int = 8,
                symmetric: bool = True, share: int = SHARE, rope_whole: bool = False, ne1: bool = False) -> dict:
    """Engine::load's device allocations in its order, by group (engine_load.cu; the NE1 cache: engine_moe.cu
    ne1_setup, called before the KV cache). kv: fp16 | kv8v. gpu_layers: whole layers in expert_buf_
    (CARTHAGE_EXPERT_GPU_MB without NE1; exclusive with ne1_blocks, as in the loader). ne1: NE1's buffers with an
    empty cache when ne1_blocks is 0 (the auto budget before Engine::expert_fit: ne1_setup has run, the cache is 256 B). dt1_parts (an upper bound by default; the load log's "parts" give this GPU's): the largest DT1 part
    count hwtune resolves (its scratch; the other per-kernel tickets are a few KB and share one chunk). Dense-attention
    MoE models only (no MLA). share (CARTHAGE_MOE_SHARE): each piece of a prefill group past the first has its own
    hidden state, branch, routing buckets, row metadata and embedding columns (engine.h Piece).
    A header with layer types (qwen3_5_moe, stage 4): K and V on the attention layers only, a `state` group (each
    DeltaNet layer's S and conv window per slot) after them, the DeltaNet's row scratch after the common one, and f32
    RoPE tables cut to max_len rows before the upload, as the loader does (engine_load.cu dev_bytes; rope_whole: the
    file's whole table, what the cut saves)."""
    c, s = h["config"], shape(h, symmetric)
    if c.get("kv_lora_rank", 0) > 0:
        raise SystemExit("MLA models are not modelled")
    if ne1_blocks and gpu_layers:
        raise ValueError("NE1 keeps every layer's experts on the host: no whole GPU layers with it")
    if kv not in ("fp16", "kv8v") or min(slots, rows, argmax_parts, dt1_parts) < 1 or not 1 <= share <= 64:
        raise ValueError("kv: fp16 | kv8v; slots, rows, argmax_parts and dt1_parts >= 1; share in 1..64 (the loader's)")
    if c.get("model_type") in ("gpt_neox", "stablelm"):
        share = 1  # the loader's rule: a NeoX layer has its own path
    if kv == "kv8v" and c["head_dim"] not in (64, 128):
        raise ValueError("kv8v: the loader refuses the INT8 cache outside head_dim 64 / 128")
    if max_len < 1 or not 0 <= gpu_layers <= s["layers"] or not 0 <= ne1_blocks <= s["layers"] * s["E"]:
        raise ValueError("max_len >= 1, 0 <= gpu_layers <= MoE layers, 0 <= ne1_blocks <= layers x experts")
    H, E, k, I, R = s["H"], s["E"], s["k"], s["I"], rows
    host = {"embed.qweight", "embed.scales"} if embed_host and not c.get("tied_embeddings", False) else set()
    arena = sum(-(-t["nbytes"] // 256) * 256 for n, t in h["tensors"].items()
                if not n.endswith(".experts") and n not in host)
    for n in ("rope_cos", "rope_sin"):
        t = h["tensors"].get(n)
        if t is None or t.get("dtype") != "f32":
            continue  # the fp16 tables of the shipped families: uploaded whole, longer contexts by the sidecar
        if max_len > t["shape"][0]:
            raise ValueError(f"max_len {max_len}: the file's RoPE table has {t['shape'][0]} rows")
        if not rope_whole:
            arena -= -(-t["nbytes"] // 256) * 256 - -(-max_len * (t["nbytes"] // t["shape"][0]) // 256) * 256
    experts = [gpu_layers * E * s["slot_bytes"]] if gpu_layers else []
    if ne1_blocks or ne1:
        sl = MOE_ROWS * k  # the slots of one <= MOE_ROWS-row pass (N5 G356 c)
        km = sl * max(H, I)
        experts = [max(b, 256) for b in (ne1_blocks * s["raw"], s["all_layers"] * E * 4, km, km // 64 * 4, km // 64 * 4,
                                         sl * I * 4, sl * I * 4, sl * H * 4)]  # ne1_setup's al: at least 256 bytes each
    heads, kvh, hd = c["heads"], c["kv_heads"], c["head_dim"]
    kvn = slots * max_len * kvh * hd
    # KV8V: fp16 K, int8 V + one fp16 scale per KV8_GROUP values
    per_layer = [kvn * 2, kvn * 2] if kv == "fp16" else [kvn * 2, kvn, kvn // KV8_GROUP * 2]
    shared = [v["n"] for n, v in h.get("linears", {}).items() if n.endswith(".sh_gate")]
    iw, qo, ko = max([c.get("intermediate", 0), I] + shared), heads * max(hd, c.get("v_head_dim", 0)), kvh * hd
    # the widest quantised input: the DeltaNet output projection reads the gated norm's output (value heads x value dim)
    dz = s["dn_z"] if s["dn_layers"] else 0
    qn = max(R * max(H, iw, qo, dz), MOE_ROWS * k * I)
    logits = GRAPH_MAX_ROWS * 2 * c["vocab"]
    scratch = [R * H * 2] * 3 + [R * qo * 2, R * ko * 2, R * ko * 2, R * qo * 2, R * qo * 2] + [R * iw * 2] * 3
    scratch += [logits * 2] + ([logits * 4] if c.get("logits_div", 1.0) != 1.0 or c.get("final_softcap", 0.0) > 0 else [])
    scratch += [qn, qn // 64 * 4, qn // 64 * 4, 3 * R * 8, 64 * 4] + [64 * argmax_parts * 4] * 2
    if host:
        e = h["linears"]["embed"]
        scratch += [R * (e["k"] // 4) * 4, R * (e["k"] // e["group"]) * 2, R * 4]
    pm = MOE_ROWS * k
    ring = [RING_N * s["raw"]] if gpu_layers < s["layers"] else []  # no ring when every MoE layer is in VRAM
    moe = [(3 * E + 2 * pm) * 4, pm * I * 2, pm * H * 4, MOE_ROWS * H * 2, R * 4, R * E * 4, R * k * 4, R * k * 4,
           R * H * 4, R * k * 4, R * k * 4, R * H * 2, R * H * 2]
    piece = [R * H * 2] * 3 + [R * H * 4, R * k * 4, R * k * 4, 3 * R * 8]  # x, h, y, the expert sum, buckets, rows
    if host:
        piece += [R * (e["k"] // 4) * 4, R * (e["k"] // e["group"]) * 2]
    moe += piece * (share - 1) + ring + [s["slot_bytes"]] * STAGE_SLOTS
    # AS1's per-warp states and tickets (CARTHAGE_AS1, on by default; rows of max(head_dim, 128): G613), then DT1's
    tail = [heads * ATT_WARPS * (2 + max(hd, 128)) * 4, heads * 4, DT1R_MAX_ROWS * heads * dt1_parts * (2 + hd) * 4, max(DT1R_MAX_ROWS * kvh, heads) * 4]
    out = {"arena": [max(arena, 256)], "experts": experts, "kv": per_layer * s["attn_layers"], "scratch": scratch,
           "moe": moe, "tail": tail}
    if "layer_types" not in c:
        return out
    if kv == "fp16" and hd != 128:
        out["tail"] = tail[:2]  # the loader's DT1 scratch needs the INT8 cache or the FP16 class, which is head_dim 128
    qkv, z, vh = s["dn_qkv"], s["dn_z"], s["dn_value_heads"]
    # the mixer's buffers (native/engine_forward.cu dn_scratch_bytes): both projections fp16, the conv's output, the two gates
    # and the step's output fp32, the gated norm's output fp16
    dn = [R * qkv * 2, R * qkv * 4, R * z * 2, R * vh * 4, R * vh * 4, R * z * 4, R * z * 2] if s["dn_layers"] else []
    order = {"arena": 0, "experts": 1, "kv": 2, "state": 3, "scratch": 4, "dn_scratch": 5, "moe": 6, "tail": 7}
    out.update(state=[slots * b for b in s["dn_state"]] * s["dn_layers"], dn_scratch=dn)
    return dict(sorted(out.items(), key=lambda g: order[g[0]]))


def vram_mib(groups: dict) -> dict:
    """MiB by group under the driver's chunk rule (vram_model_bpts.cost), one allocation sequence: a group's figure is
    what the sequence grows by while it allocates. Plus the CUDA context."""
    out, seq, prev = {}, [], 0
    for name, sizes in groups.items():
        seq += sizes
        now = cost(seq)
        out[name], prev = (now - prev) / MIB, now
    out["context"] = context()[0]
    out["total"] = sum(out.values())
    return out


def device_cost(s: int, gran: int = CHUNK) -> int:
    """native/expert_fit.h device_cost: the device bytes one new cudaMalloc of s bytes may take, in whole granules
    (one at least: a sub-granule allocation may need a fresh chunk); 0 for nothing."""
    return -(-s // gran) * gran if s > 0 else 0


def kv_freed_granules(bufs: list[int], gran: int = CHUNK) -> int:
    """native/expert_fit.h kv_freed_granules: what freeing the KV buffers gives back for certain (the regions of those
    of at least one granule, whole; a sub-granule buffer nothing)."""
    return sum(device_cost(b, gran) for b in bufs if b >= gran)


def fit_blocks(target: int, used: int, free: int, block: int, gran: int, every: int, kept: int, freed: int) -> int:
    """native/expert_fit.h expert_fit_blocks, line for line: the most blocks n in [0, every] with used - freed +
    device_cost(kept + n x block) <= target, within what is free."""
    if block <= 0 or gran <= 0 or every <= 0:
        return 0
    room = min(target - used, free) + freed
    if room < 0:
        return 0
    whole = room // gran * gran
    return min((whole - kept) // block, every) if whole > kept else 0


class FitRefused(ValueError):
    """native/expert_fit.h ExpertFitRefused: the device is above its target before the fit, even after what the fit
    can free; over: the bytes above the target."""

    def __init__(self, what: str, over: int) -> None:
        super().__init__(what)
        self.over = over


def fit_plan(target: int, used: int, free: int, block: int, gran: int, every: int, bufs: list[int], kept: int,
             scope: bool) -> tuple[int, bool]:
    """native/expert_fit.h expert_fit_plan (tests/test_expert_fit.py holds the two equal): (blocks, slab). Of the slab
    (in its scope, at most every - 1 blocks) and the cache alone, the one with more blocks, the slab on a tie."""
    if block <= 0 or gran <= 0 or every <= 0:
        return 0, False
    freeable = max(0, kv_freed_granules(bufs, gran) - device_cost(kept, gran)) if scope else 0
    if used - freeable > target:
        over = used - freeable - target
        raise FitRefused(f"expert fit: the device holds {used / MIB:.1f} MiB before the expert cache, {over / MIB:.1f} MiB "
                         f"over the target of {target / MIB:.1f} MiB after what the fit can free ({freeable / MIB:.1f} "
                         "MiB): the load must stop (lower --max-len or raise the cap)", over)
    alone = fit_blocks(target, used, free, block, gran, every, 0, 0)
    if scope:
        n = min(fit_blocks(target, used, free, block, gran, every, kept, kv_freed_granules(bufs, gran)), every - 1)
        if n >= 1 and n >= alone:
            return n, True
    return alone, False


def fit_state(h: dict, max_len: int, gran: int = CHUNK, step: int = 1024, elastic: bool = True, adapt: bool = True,
              placement: bool = False, o19: bool = False, o20: bool = False, **kw) -> dict:
    """What Engine::expert_fit reads before it places the cache: the device in use (allocations() with NE1's buffers
    and an empty cache, under the chunk rule, + the context), the fixed KV buffers, the slab's KV, one block, every
    expert, and the slab's scope as Engine::kv_slab_scope decides it: CARTHAGE_KV_ELASTIC (elastic) and
    CARTHAGE_NE1_ADAPT (adapt) on, no CARTHAGE_NE1_PLACEMENT, one slot, the fp16 KV, no MLA, no sliding window, neither
    O19 nor O20, a step (CARTHAGE_KV_STEP) in [1, max_len). gran: cudaMalloc's granularity (the engine measures it)."""
    c = h["config"]
    a = allocations(h, max_len, ne1=True, **kw)
    s = shape(h, kw.get("symmetric", True))
    bufs = a["kv"]
    scope = (elastic and adapt and not placement and kw.get("slots", 1) == 1 and kw.get("kv", "fp16") == "fp16"
             and not c.get("kv_lora_rank", 0) and not any(w > 0 for w in c.get("windows", [])) and not o19 and not o20
             and 1 <= step < max_len)
    return {"used": round(vram_mib(a)["total"] * MIB), "bufs": bufs, "kept": sum(bufs), "block": s["raw"],
            "all": s["layers"] * s["E"], "scope": scope}


def ne1_fit(h: dict, max_len: int, cap_mib: float, margin_mib: float = 64.0, gran: int = CHUNK, **kw) -> int:
    """The most expert blocks the NE1 cache can hold under cap_mib with margin_mib left free (FitRefused if the engine
    itself does not fit, as the engine refuses): Engine::expert_fit's plan (fit_plan, native/expert_fit.h) on fit_state's figures, the cap being the
    server's less its reserve (N5 G621 b). kw: allocations()' and fit_state's scope arguments."""
    st = fit_state(h, max_len, gran=gran, **kw)
    target = int((cap_mib - margin_mib) * MIB)
    return fit_plan(target, st["used"], 1 << 62, st["block"], gran, st["all"], st["bufs"], st["kept"], st["scope"])[0]


def elastic_blocks(h: dict, max_len: int, fitted: int, cap: int, step: int = 1024, symmetric: bool = True) -> int:
    """The expert blocks the cache can use while the elastic KV's stride is cap positions (N5 G380 b,
    Engine::kv_slab_fit / ne1_floor_for): one slab of the fixed layout's bytes (the fp16 KV at max_len + the fitted
    blocks), the KV at its bottom, the blocks counted from its top. step: CARTHAGE_KV_STEP. The slab replaces the
    per-cache KV allocations and the cache's own; its total is theirs, so allocations() keeps the VRAM figure."""
    s, c = shape(h, symmetric), h["config"]
    if not 0 < step < max_len or cap % step and cap != max_len or not step <= cap <= max_len:
        raise ValueError("0 < step < max_len; cap: a multiple of step, or max_len")
    every = s["layers"] * s["E"]
    if not 0 < fitted < every:
        return fitted  # the engine keeps the fixed layout
    pos = s["attn_layers"] * 2 * c["kv_heads"] * c["head_dim"] * 2  # one position in every K and V buffer
    total = pos * max_len + fitted * s["raw"]
    blocks = min(every, (total - pos * step) // s["raw"])
    off0 = (total - blocks * s["raw"]) // 256 * 256
    floor = 0 if pos * cap <= off0 else -(-(pos * cap - off0) // s["raw"])
    return blocks - min(blocks, floor)


def main() -> None:
    ap = argparse.ArgumentParser(description="the MoE cost / VRAM model of a .cbin (N5 G354)")
    ap.add_argument("cbin")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--cap-mib", type=float, help="usable VRAM (default: build/cudaprops' vram_bytes)")
    ap.add_argument("--kv", default="fp16", choices=["fp16", "kv8v"])
    ap.add_argument("--hit", type=float, default=0.0)
    ap.add_argument("--rows", type=int, default=MAX_ROWS, help="the prefill chunk the scratch is sized for")
    ap.add_argument("--pos", type=int, default=0, help="cached positions a decoded token attends to (layer-typed models)")
    ap.add_argument("--ne1", action="store_true", help="CARTHAGE_NE1=1 with a cache no decode pick hits yet (--hit 0): "
                    "a batched pass still skips its blocks (--hit > 0 implies it)")
    ap.add_argument("--placement-layers", type=int,
                    help="layers holding a resident block under a CARTHAGE_NE1_PLACEMENT file (default: the engine's "
                         "own placement, whole layers from the last one down)")
    ap.add_argument("--dt1-parts", type=int, default=8, help="the load log's largest DT1 part count (default: a bound)")
    ap.add_argument("--store-offsets", action="store_true",
                    help="CARTHAGE_MOE_STORE_OFFSETS: the offsets are kept even when the experts are symmetric")
    a = ap.parse_args()
    h = header(a.cbin)
    sym = not a.store_offsets and symmetric_experts(a.cbin, h)
    cap = usable_vram_mib() if a.cap_mib is None else a.cap_mib
    s = shape(h, sym)
    blocks = ne1_fit(h, a.max_len, cap, kv=a.kv, dt1_parts=a.dt1_parts, symmetric=sym, rows=a.rows)
    n1 = min(s["layers"], -(-blocks // s["E"])) if a.placement_layers is None else a.placement_layers
    if n1 > min(s["layers"], blocks):
        raise ValueError("--placement-layers: at most one layer per fitted block")
    d = decode_token(s, a.hit, n1, pos=a.pos)
    p = prefill_pass(s, MAX_ROWS, resident=blocks if a.ne1 or a.hit > 0 else 0)  # NE1 mode: its cache is not streamed
    out = {
        "labels": {"shape": "measured (the header)", "rates": "each with its own label",
                   "vram_mib": "calc (the loader's allocations, 2 MiB chunks)", "ne1_blocks_fit": "calc",
                   "cap_mib": "measured (build/cudaprops) unless --cap-mib",
                   "ne1_share_of_experts": "calc", "decode": "calc (bytes, launches, syncs); tok_s: estimate (rates)",
                   "prefill_512": "calc (bytes, launches, syncs); seconds, rows_s: estimate (rates)"},
        "shape": dict(s, symmetric=sym), "cap_mib": cap, "rates": {k: list(v) for k, v in RATES.items()},
        "vram_mib": vram_mib(allocations(h, a.max_len, kv=a.kv, ne1_blocks=blocks, dt1_parts=a.dt1_parts, symmetric=sym,
                                          rows=a.rows)), "ne1_blocks_fit": blocks,
        "ne1_share_of_experts": blocks / (s["layers"] * s["E"]),
        "decode": dict(d, tok_s=1 / seconds(d, fixed="resident" not in d)),
        "prefill_512": dict(p, seconds=seconds(p), rows_s=MAX_ROWS / seconds(p)),
    }
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
