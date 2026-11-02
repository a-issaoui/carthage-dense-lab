#!/usr/bin/env python3
"""BPTS VRAM model v1 (HWT2b-LO, docs/HWTUNE.md): allocation-by-allocation mirror of native/engine_bpts.cu
BptsEngine::init, predicting the PROCESS'S OWN device memory (= measured peak - idle baseline). ADVISORY ONLY: it states
how many low-plane layers fit under a cap; nothing reads it to choose CARTHAGE_LO_CACHE_MB (the certified 240 stays -
the cached-layer count changes the numerical path).

Per allocation (each dmalloc is one cudaMalloc), rounded where it happens, by the rule fixed from the probe's measured
rows before any prediction (results/serving/cuda_ctx_probe.txt): < 1 MiB -> the small pool (pool total rounded up to
2 MiB chunks); exactly 1 MiB -> 1 MiB; > 1 MiB -> up to a 2 MiB multiple. + the CUDA context (53.9 MiB, same probe).
Groups: fixed (arena, verify / draft / batch workspaces, stages), context-dependent (KV, draft split scratch),
slot-dependent (KV, draft KV rings, per-slot draft state), lo cache (whole layers from layer 0, the engine's own nominal
budget loop). K changes nothing (verify buffers are MAXR = 16 rows).
NOT modelled (no correction constant - a miss beyond the tolerance is reported, never absorbed): CUDA graphs instantiated
lazily on the first passes (draft graph, batched graphs per M), kernel module code, allocator fragmentation, streams /
events. Constants mirrored from the source: MAXR 16, PREF 256, CHAIN 32, RING 64, split chunk 256; V1 and the GQA draft
attention on (defaults); PCIe-streamed layers (X5): the 2-slot ring (cudaMalloc of the largest layer's LUT low planes,
each) + GER's 3 output buffers (MAXR x intermediate fp32) when stream_layers > 0.

  vram_model_bpts.py MODEL.cbin MAX_LEN [SLOTS=1] [LO_CACHE_MB=240]   -> json: prediction, groups, cached layers
  vram_model_bpts.py MODEL.cbin MAX_LEN SLOTS --bound CAP_MIB IDLE_MIB MARGIN_MIB   -> the max cached-layer count
  vram_model_bpts.py MODEL.cbin MAX_LEN --plan CAP_MIB IDLE_MIB MARGIN_MIB [LO_MB [STREAM]]   -> the max slot count
    (X5: the largest slots with prediction + idle + margin <= cap; the server's admission check stays the guarantee)
"""
import json
import struct
import sys

MIB = 2**20
CONTEXT_MIB = 53.9
MAXR, PREF, CHAIN, RING, SPLIT = 16, 256, 32, 64, 256


def context():
    """(MiB, source): this machine's measured CUDA context (tools/hwprofile/facts.py), else the probe's 53.9."""
    try:
        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
        from hwprofile import facts
        return facts.context_mib()
    except Exception:  # noqa: BLE001 - a prediction never fails for a missing fact
        return CONTEXT_MIB, "fallback-constant"


def header(path):
    with open(path, "rb") as f:
        if f.read(8) != b"CBIN0001":
            raise SystemExit(f"{path}: not a .cbin")
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
    if "bpts" not in h:
        raise SystemExit(f"{path}: not a BPTS .cbin")
    return h


def cost(sizes):
    """Device bytes of these cudaMallocs (rule fixed from the probe, see the docstring)."""
    big = sum(s if s == MIB else -(-s // (2 * MIB)) * 2 * MIB for s in sizes if s >= MIB)
    small = sum(s for s in sizes if s < MIB)
    return big + (-(-small // (2 * MIB)) * 2 * MIB if small else 0)


def layer_lo(h, i):
    """One layer's cached low planes: 7 allocations of (k / 32) * n * 4 B (engine_bpts.cu cache loop)."""
    lin = h["linears"]
    return [(lin[f"layers.{i}.{n}"]["k"] // 32) * lin[f"layers.{i}.{n}"]["n"] * 4
            for n in ("q", "k", "v", "o", "gate", "up", "down")]


def allocations(h, max_len, slots, lo_cache_mb, stream_layers=0):
    c = h["config"]
    H, NH, KVH, D, I, L, V = (c[k] for k in ("hidden", "heads", "kv_heads", "head_dim", "intermediate", "layers", "vocab"))
    QO, KO, KM = NH * D, KVH * D, max(I, H)
    ends = lambda n, s: n.endswith(s) and len(n) > len(s)  # noqa: E731
    arena = sum((t["nbytes"] + 255) // 256 * 256 for n, t in h["tensors"].items()
                if not ends(n, ".cs") and not (n == "embed" or ends(n, ".lo")))
    lo, budget, cached = [], lo_cache_mb * MIB, 0
    for i in range(L):  # whole layers from layer 0 while the NOMINAL budget allows (as the engine)
        need = layer_lo(h, i)
        if sum(need) > budget:
            break
        lo += need
        budget -= sum(need)
        cached += 1
    kvn = KVH * max_len * D
    act = [PREF * H * 2] * 3 + [PREF * QO * 2] + [PREF * KO * 2] * 2 + [PREF * QO * 2] * 2 + [PREF * I * 2] * 3
    act += [MAXR * V * 2] + [MAXR * KM * 4] * 6 + [PREF * KM, PREF * (KM // 64) * 4, PREF * (KM // 64) * 4, MAXR * 4, 64]
    draft = [H * 2] * 3 + [QO * 2] + [KO * 2] * 2 + [QO * 2] * 2 + [I * 2] * 3 + [V * 2, KM, (KM // 64) * 4, (KM // 64) * 4]
    batch = [MAXR * H * 2] * 3 + [MAXR * QO * 2] + [MAXR * KO * 2] * 2 + [MAXR * QO * 2] * 2 + [MAXR * I * 2] * 3
    batch += [MAXR * V * 2, MAXR * KM, MAXR * (KM // 64) * 4, MAXR * (KM // 64) * 4, MAXR * 4, 4, MAXR * 4, MAXR * 4]
    batch += [MAXR * 8] * 3 + [MAXR * CHAIN * 4] * 2
    misc = [NH * (-(-max_len // SPLIT)) * (D + 2) * 4, PREF * 8, PREF * 8, I * H // 2, I * H // 8]
    misc += [MAXR * 4, MAXR * 64 * 4, MAXR * 64 * 4]  # V1 (default on)
    stream = []
    if stream_layers > 0:  # X5: the PCIe ring (2 slots of the largest layer's LUT low planes) + GER's outputs
        lin = h["linears"]
        ring = max(sum(lin[f"layers.{i}.{n}"]["n"] * lin[f"layers.{i}.{n}"]["k"] // 8
                       for n in ("q", "k", "v", "o", "gate", "up", "down")) for i in range(L))
        stream = [ring, ring] + [MAXR * I * 4] * 3
    return {"stream": stream, "arena": [arena], "lo_cache": lo, "kv": [kvn * slots * 2] * (2 * L),
            "draft_ring": [KVH * RING * D * slots * 2] * (2 * L), "draft_slot": [4, 4, 8, 8, CHAIN * 4, CHAIN * 4] * slots,
            "activations": act, "draft": draft, "batch": batch, "misc": misc}, cached


def predict(path, max_len, slots=1, lo_cache_mb=240.0, stream_layers=0):
    h = header(path)
    groups, cached = allocations(h, max_len, slots, lo_cache_mb, stream_layers)
    # one pool for every small allocation, as the allocator does - not one per group
    big = {g: cost([s for s in v if s >= MIB]) / MIB for g, v in groups.items()}
    small = cost([s for v in groups.values() for s in v if s < MIB]) / MIB
    ctx, src = context()
    total = ctx + sum(big.values()) + small
    return {"process_mib_pred": round(total, 1), "process_mib_exact": total, "cached_layers": cached, "context_mib": ctx,
            "context_source": src,
            "small_pool_mib": small, "groups_mib": {g: round(v, 1) for g, v in big.items()},
            "lo_layer_mib": round(cost(layer_lo(h, 0)) / MIB, 2), "lo_layer_nominal_mib": round(sum(layer_lo(h, 0)) / MIB, 2)}


def bound(path, max_len, slots, cap_mib, idle_mib, margin_mib):
    """Max cached layers n with prediction(n) + idle + margin <= cap (layer by layer, so rounding is per allocation)."""
    h = header(path)
    L = h["config"]["layers"]
    best = None
    for n in range(L + 1):
        mb = sum(sum(layer_lo(h, i)) for i in range(n)) / MIB + 1e-6  # the nominal budget that caches exactly n layers
        p = predict(path, max_len, slots, mb if n else 0.0)
        if p["cached_layers"] != n:
            raise SystemExit(f"budget {mb} cached {p['cached_layers']} layers, wanted {n}")
        if p["process_mib_exact"] + idle_mib + margin_mib <= cap_mib:  # Codex r1 #5: unrounded
            best = {"n_max": n, "lo_cache_mb_nominal": -(-round(mb * 1e6) // 100000) / 10,  # r1 #6: rounded UP to 0.1
                    "pred_total_mib": round(p["process_mib_exact"] + idle_mib, 1)}
    return best


def plan(path, max_len, cap_mib, idle_mib, margin_mib, lo_cache_mb=240.0, stream_layers=0):
    """X5: the largest slot count (1..16) whose prediction + idle + margin fits the cap, with that prediction."""
    best = None
    for slots in range(1, 17):
        p = predict(path, max_len, slots, lo_cache_mb, stream_layers)
        if p["process_mib_exact"] + idle_mib + margin_mib <= cap_mib:
            best = {"slots_max": slots, "pred_total_mib": round(p["process_mib_exact"] + idle_mib, 1),
                    "cached_layers": p["cached_layers"]}
    return best


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 6 and a[2] == "--plan":
        print(json.dumps(plan(a[0], int(a[1]), float(a[3]), float(a[4]), float(a[5]), float(a[6]) if len(a) > 6 else 240.0,
                              int(a[7]) if len(a) > 7 else 0)))
    elif len(a) == 7 and a[3] == "--bound":
        print(json.dumps(bound(a[0], int(a[1]), int(a[2]), float(a[4]), float(a[5]), float(a[6]))))
    elif 2 <= len(a) <= 5:
        print(json.dumps(predict(a[0], int(a[1]), int(a[2]) if len(a) > 2 else 1, float(a[3]) if len(a) > 3 else 240.0,
                                 int(a[4]) if len(a) > 4 else 0)))
    else:
        sys.exit(__doc__)
