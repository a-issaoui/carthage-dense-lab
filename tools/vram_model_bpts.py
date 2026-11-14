#!/usr/bin/env python3
"""BPTS VRAM model v2 (HWT2b-LO, docs/HWTUNE.md): allocation-by-allocation mirror of native/engine_bpts.cu
BptsEngine::init, predicting the PROCESS'S OWN device memory (= measured peak - idle baseline). ADVISORY ONLY: it states
how many low-plane layers fit under a cap; nothing reads it to choose CARTHAGE_LO_CACHE_MB (the certified 240 stays -
the cached-layer count changes the numerical path).

Per allocation (each dmalloc is one cudaMalloc), IN THE ENGINE'S ALLOCATION ORDER, by the rule of the X5 allocation
probe (research/x5/alloc_probe.cu, research/x5/results/alloc_probe_2026-11-02.txt; it replaces v1's "< 1 MiB pooled,
total rounded up to 2 MiB; > 1 MiB own 2 MiB multiple", which the 7 x 512 plan check found 10 MiB short: 448 KiB draft
rings fit 4 per chunk, not 4.57): < 2 MiB -> first fit into shared 2 MiB chunks at 512 B granularity (an allocation
never spans chunks; later ones fill earlier chunks' gaps); >= 2 MiB -> its own region, up to a 2 MiB multiple, whose
slack nobody shares. Replaying the modelled sequence on the GPU (research/x5/alloc_probe.cu replay) reproduces this
rule to the MiB for 7 x 512 / 4 x 1024 LO 120 and 8 x 512 LO 60 + 14 streamed. + the CUDA context (53.9 MiB,
results/serving/cuda_ctx_probe.txt) + ENGINE_INIT_MIB: device memory init takes beyond its cudaMallocs, MEASURED as the
server's engine allocation (after - before load, X5 startup summary) minus the replay: 14.0 MiB in all four loads of
2026-11-02 (slots 4 / 7 / 8, max_len 512 / 1024, LO 60 / 120, 0 / 14 streamed, lazy and eager module loading); 2 MiB of
it is the host buffer's cudaHostRegister (probed), 12 MiB is not attributed to one call. A fixed measured term, not a
fitted correction: the server's --plan check refuses a plan whose engine allocation exceeds the prediction + margin, so
a drift (another build, model or driver) fails closed.
Groups: fixed (arena, verify / draft / batch workspaces, stages), context-dependent (KV, draft split scratch, and
beyond the stored RoPE table the CARTHAGE_ROPE_TABLE sidecar's max_len rows, cos + sin - X5 L4),
slot-dependent (KV, draft KV rings, per-slot draft state), lo cache (whole layers from layer 0, the engine's own nominal
budget loop). K changes nothing (verify buffers are MAXR = 16 rows).
N5 G208 stage 1 (research/n5/plans/2026-11-11_g208_stage1_design.md G.1): kv="kv8v" (CARTHAGE_BPTS_KV) replaces the 2L
per-layer fp16 KV allocations by three slabs (K fp16, V int8, V scales fp16 per 32 stored elements; native/kv_layout.h)
in the same place, and family A's DT1 scratch + tickets (dt1_parts = its grid PG = max(PS, PL); 0 = family B, none)
are init's LAST allocations, after the draft vocabulary. PF-OV's lo_stage2_ (CARTHAGE_PF_OVERLAP, default on) is its
own group after misc (FIXES G233).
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
import os
import struct
import sys

MIB = 2**20
CONTEXT_MIB = 53.9
# measured, see the docstring (qwen2.5-7b-bpts on this GTX 1650 / driver, 2026-11-02): 14.0 MiB then, of which 10 MiB
# was PF-OV's second staging buffer lo_stage2_ (FIXES G233: now its own "pf_ov" group), so 4.0 remain
ENGINE_INIT_MIB = 4.0
MAXR, PREF, CHAIN, RING, SPLIT = 16, 256, 32, 64, 256
GRAPH_MIB = 4.0  # one draft CUDA graph, MEASURED (prebuilt 1 / 4 / 8 graphs = +4 / +16 / +32 MiB after load,
#                  research/x5/results/post_load_growth_r2.jsonl); native/engine_bpts.cu GRAPH_MIB


def prebuilt_graphs(slots):
    """Draft graphs CARTHAGE_PREBUILD_GRAPHS=1 builds at load (BptsEngine::prebuild_draft_graphs): one per slot, and
    with more than one slot a batched graph per batch size 1..slots."""
    return slots + (min(slots, MAXR) if slots > 1 else 0)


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


CHUNK, GRAIN = 2 * MIB, 512


def cost(sizes):
    """Device bytes of these cudaMallocs made in this order (the allocation probe's rule, see the docstring)."""
    own, free = 0, []  # free: bytes left in each shared chunk, in creation order
    for s in sizes:
        if s >= CHUNK:
            own += -(-s // CHUNK) * CHUNK
            continue
        a = -(-s // GRAIN) * GRAIN
        i = next((i for i, f in enumerate(free) if f >= a), None)
        if i is None:
            free.append(CHUNK - a)
        else:
            free[i] -= a
    return own + len(free) * CHUNK


def layer_lo(h, i):
    """One layer's cached low planes: 7 allocations of (k / 32) * n * 4 B (engine_bpts.cu cache loop)."""
    lin = h["linears"]
    return [(lin[f"layers.{i}.{n}"]["k"] // 32) * lin[f"layers.{i}.{n}"]["n"] * 4
            for n in ("q", "k", "v", "o", "gate", "up", "down")]


def draft_vocab_n(n=None):
    """N5 G221: the truncated draft head's N - the argument, else CARTHAGE_DRAFT_VOCAB_N as the engine reads it (unset or
    0: off; a malformed value is the engine's refusal, modelled as off)."""
    if n is None:
        v = os.environ.get("CARTHAGE_DRAFT_VOCAB_N", "")
        n = int(v) if v.isdigit() else 0
    return n


def allocations(h, max_len, slots, lo_cache_mb, stream_layers=0, dvocab_n=None, kv="fp16", dt1_parts=0, pf_overlap=True):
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
    rope_rows = h["tensors"]["rope_cos"]["shape"][0]  # beyond the stored table: the sidecar's max_len rows, cos + sin
    rope = [max_len * D * 2] * 2 if max_len > rope_rows else []
    act = [PREF * H * 2] * 3 + [PREF * QO * 2] + [PREF * KO * 2] * 2 + [PREF * QO * 2] * 2 + [PREF * I * 2] * 3
    act += [MAXR * V * 2] + [MAXR * KM * 4] * 6 + [PREF * KM, PREF * (KM // 64) * 4, PREF * (KM // 64) * 4, MAXR * 4, 64]
    draft = [H * 2] * 3 + [QO * 2] + [KO * 2] * 2 + [QO * 2] * 2 + [I * 2] * 3 + [V * 2, KM, (KM // 64) * 4, (KM // 64) * 4]
    batch = [MAXR * H * 2] * 3 + [MAXR * QO * 2] + [MAXR * KO * 2] * 2 + [MAXR * QO * 2] * 2 + [MAXR * I * 2] * 3
    batch += [MAXR * V * 2, MAXR * KM, MAXR * (KM // 64) * 4, MAXR * (KM // 64) * 4, MAXR * 4, 4, MAXR * 4, MAXR * 4]
    batch += [MAXR * 8] * 3 + [MAXR * CHAIN * 4] * 2
    misc = [NH * (-(-max_len // SPLIT)) * (D + 2) * 4, PREF * 8, PREF * 8, I * H // 2, I * H // 8]
    misc += [MAXR * 4, MAXR * 64 * 4, MAXR * 64 * 4]  # V1 (default on)
    dvn = draft_vocab_n(dvocab_n)  # N5 G221: the gathered head ([H/8][N] words, [H/128][N] scales, offsets) + the map
    if dvn % 64 or dvn > V:
        dvn = 0  # an N the engine refuses (native/draft_vocab.h): no such allocation
    dvocab = [H // 8 * dvn * 4, H // 128 * dvn * 2, H // 128 * dvn * 2, dvn * 4] if dvn > 0 else []
    stream = []
    if stream_layers > 0:  # X5: the PCIe ring (2 slots of the largest layer's LUT low planes) + GER's outputs
        lin = h["linears"]
        ring = max(sum(lin[f"layers.{i}.{n}"]["n"] * lin[f"layers.{i}.{n}"]["k"] // 8
                       for n in ("q", "k", "v", "o", "gate", "up", "down")) for i in range(L))
        stream = [ring, ring] + [MAXR * I * 4] * 3
    if kv == "fp16":
        kvg = [kvn * slots * 2] * (2 * L)
    elif kv == "kv8v":  # native/kv_layout.h: rows = slots x KVH x max_len per layer
        rows = KVH * max_len * slots
        kvg = [L * rows * D * 2, L * rows * D, L * rows * (D // 32) * 2]
    else:
        raise ValueError(f"kv must be fp16 or kv8v, not {kv!r}")
    # DT1 (family A): DT1R_MAX_ROWS x dt1_scratch_floats(NH, PG) floats + DT1R_MAX_ROWS x KVH tickets
    dt1 = [MAXR * NH * dt1_parts * (2 + D) * 4, MAXR * KVH * 4] if kv == "kv8v" and dt1_parts > 0 else []
    # in BptsEngine::init's order (the shared chunks make the cost order-dependent): PF-OV's second staging buffer after
    # misc, then the draft vocabulary, then the DT1 scratch (init's last); the stream group comes last (set_stream_layers,
    # after init)
    return {"arena": [arena], "lo_cache": lo, "rope": rope, "kv": kvg, "activations": act, "draft": draft,
            "draft_ring": [KVH * RING * D * slots * 2] * (2 * L), "draft_slot": [4, 4, 8, 8, CHAIN * 4, CHAIN * 4] * slots,
            "batch": batch, "misc": misc, "pf_ov": [I * H // 8] if pf_overlap else [], "draft_vocab": dvocab, "dt1": dt1,
            "stream": stream}, cached


def predict(path, max_len, slots=1, lo_cache_mb=240.0, stream_layers=0, dvocab_n=None, kv="fp16", dt1_parts=0,
            pf_overlap=True):
    h = header(path)
    groups, cached = allocations(h, max_len, slots, lo_cache_mb, stream_layers, dvocab_n, kv, dt1_parts, pf_overlap)
    # one allocation sequence: the shared chunks span groups, as the allocator does; a group's figure is what the
    # sequence grows by while that group allocates (its share of chunks opened earlier is free)
    seq, groups_mib = [], {}
    for g, v in groups.items():
        before = cost(seq)
        seq += v
        groups_mib[g] = round((cost(seq) - before) / MIB, 1)
    ctx, src = context()
    total = ctx + ENGINE_INIT_MIB + cost(seq) / MIB
    return {"process_mib_pred": round(total, 1), "process_mib_exact": total, "cached_layers": cached, "context_mib": ctx,
            "context_source": src, "engine_init_mib": ENGINE_INIT_MIB, "groups_mib": groups_mib,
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
