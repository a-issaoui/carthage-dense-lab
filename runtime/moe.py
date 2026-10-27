"""Mixture-of-experts layers whose experts do not fit in VRAM.

OLMoE-1B-7B at W4 has 16 layers x 64 experts of ~3.4 MB (~3.5 GB), more than a 4 GB GPU holds next to everything
else. Every expert lives in pinned host RAM (GPU format, one flat buffer each, so a fetch is one async copy); a VRAM
cache of `n_slots` expert slots holds the hot ones. Each token is routed to 8 experts per layer, a verification pass
of M rows needs the union over its rows, and experts missing from the cache are fetched over PCIe on demand (LRU).

Prefetch policies (`policy`):
  lru        demand fetch only
  lookahead  while layer l computes, layer l+1's router is applied to layer l's MoE input and its top experts are
             fetched on the copy stream, overlapping PCIe with compute (the residual stream changes little between
             adjacent layers, so the prediction is usually right)
  cpu        llama.cpp-style static placement (--n-cpu-moe): every expert of the last layers that fit the cache budget
             stays in VRAM; the other layers' experts live in RAM in the CPU kernel's layout and run on the CPU (AVX2
             W4A8), one small host round trip per layer and no PCIe expert traffic
Self-drafting (`restricted = True`): the same model, but each layer may only route among experts already in VRAM,
so a draft step moves no bytes over PCIe. The full router still runs, so every draft step also names the experts
the exact verification pass will want; those are prefetched immediately, while the draft keeps computing — the
speculative decoder doubles as the memory scheduler.
Counters in `stats` (expert uses, cache hits, demand misses, prefetches and how many were used, bytes moved) feed
the bytes-per-token analysis; `trace`, when set to a list, records every layer's routing.
"""
from collections import OrderedDict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, cast

import torch
import torch.nn.functional as F

if TYPE_CHECKING:  # runtime.engine imports this module lazily
    from runtime.engine import QLinear

NAMES = ("gate", "up", "down")
ALIGN = 256


class ExpertStore:
    def __init__(self, cfg, device: str):
        self.cfg, self.device = cfg, device
        self.L, self.E, self.k = cfg.layers, cfg.num_experts, cfg.experts_per_tok
        self.host: Dict[Tuple[int, int], torch.Tensor] = {}   # (layer, expert) -> flat pinned uint8 buffer
        self.layout: List[Tuple[int, torch.Size, torch.dtype]] = []  # per packed tensor: offset/shape/dtype (set by the first add)
        self.qmeta: List[Tuple[int, int, bool]] = []  # per projection: (bits, group, has offsets)
        self.slot_bytes = 0
        self.routers: List[Optional[torch.Tensor]] = [None] * cfg.layers
        self.trace: Optional[list] = None
        self.n_slots = 0
        self.policy = "lru"
        self.restricted = False      # self-draft mode: route only among resident experts, prefetch the ideal ones
        self.draft_prefetch = True
        self.draft_k = cfg.experts_per_tok  # experts per token in draft steps (fewer = cheaper, less accurate draft)
        self.draft_layers = cfg.layers      # draft steps exit after this many layers (early-exit self-draft)
        self.exit_adapter: Dict[int, torch.Tensor] = {}  # exit layer -> [hidden, hidden] fp32 residual correction
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(uses=0, hits=0, misses=0, prefetched=0, prefetch_used=0, bytes=0, passes=0,
                          draft_steps=0, draft_agree=0, draft_choices=0)

    # ------------------------------------------------------------------ loading
    def add(self, layer: int, expert: int, lins: Dict[str, "QLinear"]):
        """Packs one expert's quantized projections (QLinear on the GPU) into a pinned host buffer."""
        parts = []
        for n in NAMES:
            q = lins[n]
            assert q.bias is None
            # symmetric W8 has no offsets: a 1-element placeholder keeps the 9-tensor slot layout
            parts += [q.qweight, q.scales, q.offsets if q.offsets is not None else q.scales.new_zeros(1)]
        if not self.layout:
            off = 0
            for t in parts:
                self.layout.append((off, t.shape, t.dtype))
                off += -(-t.numel() * t.element_size() // ALIGN) * ALIGN
            self.slot_bytes = off
            self.qmeta = [(lins[n].bits, lins[n].group, lins[n].offsets is not None) for n in NAMES]
        flat = torch.zeros(self.slot_bytes, dtype=torch.uint8, device=parts[0].device)
        for (off, shape, dtype), t in zip(self.layout, parts, strict=True):
            assert t.shape == shape and t.dtype == dtype, "all experts must share one shape"
            b = t.contiguous().view(torch.uint8).flatten()
            flat[off:off + b.numel()] = b
        self.host[(layer, expert)] = flat.cpu().pin_memory()

    def finalize(self, cache_bytes: int, policy: str = "lru"):
        from runtime.engine import QLinear
        if policy not in ("lru", "lookahead", "cpu"):
            raise ValueError(f"unknown expert policy {policy!r}")
        self.policy = policy
        self.n_slots = max(self.k, min(self.L * self.E, cache_bytes // self.slot_bytes))
        self.gpu_layers: set = set()
        if policy == "cpu":  # whole layers in VRAM, from the last one down; the rest on the CPU
            moe = sorted({l for l, _ in self.host})
            n_gpu = min(len(moe), cache_bytes // (self.E * self.slot_bytes))
            self.gpu_layers = set(moe[len(moe) - n_gpu:])
            self.n_slots = max(self.k, n_gpu * self.E)
        # grouped kernels: byte offsets of the 9 tensors inside a slot, W4 with one group size everywhere
        self.offs = [off for off, _, _ in self.layout]
        self.inter = self.layout[0][1][1]  # gate qweight [K/8, N]: N = expert intermediate size
        self.group = self.qmeta[0][1]
        self.fused = all(b == 4 and g == self.group and o for b, g, o in self.qmeta)
        self.buf = torch.empty(self.n_slots, self.slot_bytes, dtype=torch.uint8, device=self.device)
        self.slots = []
        for s in range(self.n_slots):
            views = [self.buf[s, off:off + torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size()]
                     .view(dtype).view(shape) for off, shape, dtype in self.layout]
            self.slots.append([QLinear.from_parts(views[3 * i], views[3 * i + 1],
                                                  views[3 * i + 2] if self.qmeta[i][2] else None, None,
                                                  *self.qmeta[i][:2]) for i in range(3)])
        self.key_of: List[Optional[Tuple[int, int]]] = [None] * self.n_slots
        self.slot_of: Dict[Tuple[int, int], int] = {}
        self.lru: "OrderedDict[int, None]" = OrderedDict((s, None) for s in range(self.n_slots))  # LRU first
        self.unused_prefetch: set = set()
        self.copy_stream = torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in range(self.n_slots)]
        self.free = [torch.cuda.Event() for _ in range(self.n_slots)]
        for e in self.free:
            e.record()
        if policy == "cpu":
            self._place_cpu()

    def _place_cpu(self):
        """Preload the GPU layers' experts into their permanent slots; convert the other layers' experts to the CPU
        kernel's layout; drop the pinned GPU-format copies of both (nothing is fetched later)."""
        import carthage_cpu
        from runtime.hw import cpu_threads_for
        cpu_threads_for(carthage_cpu)  # S11: derived thread count, not torch's default
        self.cpu: Dict[Tuple[int, int], Dict[str, tuple]] = {}
        for key in sorted(self.host):
            if key[0] in self.gpu_layers:
                self._fetch(key, set())
                continue
            flat = self.host[key]
            views = [flat[off:off + torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size()]
                     .view(dtype).view(shape) for off, shape, dtype in self.layout]
            assert all(b == 4 for b, _, _ in self.qmeta), "CPU experts are W4 only"
            self.cpu[key] = {n: (*carthage_cpu.to_cpu_layout(views[3 * i], views[3 * i + 1], views[3 * i + 2],
                                                             self.qmeta[i][1]), self.qmeta[i][1])
                             for i, n in enumerate(NAMES)}
        self.copy_stream.synchronize()
        self.host.clear()  # every expert now lives in exactly one place
        torch._C._host_emptyCache()  # return the freed pinned blocks to the OS (the caching host allocator keeps
        # them otherwise: ~8 GB of RSS for Qwen1.5-MoE on top of the CPU-layout experts)
        self.first_cpu_layer = min(l for l, _ in self.cpu) if self.cpu else -1
        self.stats["bytes"] = 0

    def _cpu_forward(self, layer: int, router: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Routed experts of a CPU layer: route on the GPU, one device->host copy, then each selected expert (ascending)
        runs gate / up -> SiLU * up -> down on its rows on the CPU and accumulates with its routing weights in fp32
        (kernels/cpu_moe.cpp, shared with the native runtime)."""
        import carthage_cpu
        from runtime.hw import cpu_threads_for
        cpu_threads_for(carthage_cpu)  # S11: derived thread count, not torch's default
        w, idx = self.route(router, h)
        H, k = h.shape[1], idx.shape[1]
        hw = torch.cat([h.float(), w.float(), idx.float()], 1).cpu()  # one copy, one sync
        hc, w_l, idx_l = hw[:, :H].contiguous(), hw[:, H:H + k].tolist(), hw[:, H + k:].long().tolist()
        out = torch.zeros(h.shape[0], H)
        union = sorted({e for row in idx_l for e in row})
        self.stats["uses"] += len(union)
        if layer == self.first_cpu_layer:
            self.stats["passes"] += 1
        for e in union:  # ascending experts, rows ascending: a fixed accumulation order
            rows = [r for r in range(len(idx_l)) if e in idx_l[r]]
            wts = [w_l[r][idx_l[r].index(e)] for r in rows]
            P = self.cpu[(layer, e)]
            carthage_cpu.moe_expert(hc, torch.tensor(rows), torch.tensor(wts, dtype=torch.float32), *P["gate"][:3],
                                    *P["up"][:3], *P["down"][:3], P["gate"][3], out)
        return out.to(h.device).half()

    def cache_mb(self) -> float:
        return self.n_slots * self.slot_bytes / 2**20

    # ------------------------------------------------------------------ cache
    def _fetch(self, key: Tuple[int, int], protect: set) -> int:
        """Copies an expert into the least recently used slot not in `protect`; returns the slot."""
        slot = next((s for s in self.lru if s not in protect), None)
        if slot is None:
            raise RuntimeError(f"expert cache of {self.n_slots} slots is too small for one layer's experts")
        old = self.key_of[slot]
        if old is not None:
            del self.slot_of[old]
            self.unused_prefetch.discard(slot)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.free[slot])  # the slot's previous expert is no longer being read
            self.buf[slot].copy_(self.host[key], non_blocking=True)
            self.ready[slot].record(self.copy_stream)
        self.key_of[slot], self.slot_of[key] = key, slot
        self.lru.move_to_end(slot)
        self.stats["bytes"] += self.slot_bytes
        return slot

    def ensure(self, layer: int, experts: List[int]) -> List[int]:
        """Slots holding these experts of `layer` (fetching misses); the compute stream waits for their copies."""
        keys = [(layer, e) for e in experts]
        protect = {self.slot_of[k] for k in keys if k in self.slot_of}
        out = []
        for k in keys:
            s = self.slot_of.get(k)
            if s is None:
                self.stats["misses"] += 1
                s = self._fetch(k, protect)
                protect.add(s)
            else:
                self.stats["hits"] += 1
                if s in self.unused_prefetch:
                    self.stats["prefetch_used"] += 1
                    self.unused_prefetch.discard(s)
                self.lru.move_to_end(s)
            torch.cuda.current_stream().wait_event(self.ready[s])
            out.append(s)
        return out

    def prefetch(self, layer: int, experts: List[int], protect: set):
        """Best effort: stops when every slot is protected (in use by the running layer or just prefetched)."""
        for e in experts:
            k = (layer, e)
            if k not in self.slot_of:
                if all(s in protect for s in self.lru):
                    return
                s = self._fetch(k, protect)
                protect.add(s)
                self.unused_prefetch.add(s)
                self.stats["prefetched"] += 1

    # ------------------------------------------------------------------ compute
    def route(self, router: torch.Tensor, h: torch.Tensor):
        """Top-k experts and their weights per row (kernels/carthage_moe.cu moe_route: shared with the native runtime;
        per-row and fixed-order, so a row's routing does not depend on the other rows of the pass)."""
        from runtime import engine as E
        _, idx, w = E.carthage_qlinear.moe_route(h.contiguous(), router, self.k, self.cfg.norm_topk_prob,
                                                 self.cfg.routed_scale)
        return w, idx.long()

    def prefetch_skipped(self, first: int, layers, x: torch.Tensor):
        """Early-exit draft: predict the experts of layers first..L-1 by applying their routers to the last hidden
        state (normed with each layer's post-attention norm) and prefetch them for the verification pass."""
        from runtime.engine import rms_norm
        if not self.draft_prefetch:
            return
        for li in range(first, self.L):
            router = self.routers[li]
            if router is None:  # dense layer
                continue
            h = rms_norm(x, layers[li].post_norm, self.cfg.eps)
            _, idx = torch.topk(self._probs(router, h), self.k, dim=-1)
            self.prefetch(li, sorted(set(idx.flatten().tolist())), set())

    @staticmethod
    def _probs(router: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Full router softmax [M, E] (fp32 logits, per row: batch-invariant)."""
        from runtime import engine as E
        return E.carthage_qlinear.moe_route(h.contiguous(), router, 1, False, 1.0)[0]

    def forward(self, layer: int, router: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """MoE block for h [M, hidden] (already normed): route, make the experts resident, run and combine them."""
        if self.restricted:
            return self._restricted_forward(layer, router, h)
        if self.policy == "cpu" and layer not in self.gpu_layers:
            return self._cpu_forward(layer, router, h)
        w, idx = self.route(router, h)
        idx_l = idx.tolist()  # host sync: which experts to run is data dependent
        if self.trace is not None:
            self.trace.append((layer, idx_l))
        # always ascending expert order: the fp32 accumulation order (hence the result, bit for bit) must not depend
        # on what happens to be cached. A wide pass (prefill) may need more experts than the cache holds, so they
        # run in cache-sized chunks.
        union = sorted({e for row in idx_l for e in row})
        self.stats["uses"] += len(union)
        if layer == 0:
            self.stats["passes"] += 1
        out = None
        nxt = self.routers[layer + 1] if layer + 1 < self.L else None  # the next layer may be dense (Qwen3-MoE)
        for i in range(0, len(union), self.n_slots):
            chunk = union[i:i + self.n_slots]
            slots = self.ensure(layer, chunk)
            if i == 0 and len(union) <= self.n_slots and self.policy == "lookahead" and nxt is not None:
                _, nidx = self.route(nxt, h)
                self.prefetch(layer + 1, sorted(set(nidx.flatten().tolist())), set(slots))
            out = self._run(h, w, idx, idx_l, chunk, slots, out)
        assert out is not None  # every token routes to k >= 1 experts: union is not empty
        return out.half()

    def _restricted_forward(self, layer: int, router: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Draft step: route among resident experts only (no PCIe wait); prefetch the ideal routing's experts."""
        resident = [e for e in range(self.E) if (layer, e) in self.slot_of]
        probs = self._probs(router, h)
        ideal = torch.topk(probs, self.k, dim=-1).indices.tolist()
        mask = torch.full((self.E,), float("-inf"), device=h.device)
        mask[resident] = 0.0
        w, idx = torch.topk(probs + mask, min(self.draft_k, len(resident)), dim=-1)
        w = probs.gather(1, idx)  # the true router weights of the chosen (resident) experts
        if self.cfg.norm_topk_prob:
            w = w / w.sum(-1, keepdim=True)
        idx_l = idx.tolist()
        union = sorted({e for row in idx_l for e in row})
        slots = [self.slot_of[(layer, e)] for e in union]
        for s in slots:
            self.lru.move_to_end(s)
            torch.cuda.current_stream().wait_event(self.ready[s])
        self.stats["draft_choices"] += sum(len(r) for r in ideal)
        self.stats["draft_agree"] += sum(len(set(a) & set(b)) for a, b in zip(ideal, idx_l, strict=False))
        if layer == 0:
            self.stats["draft_steps"] += 1
        if self.draft_prefetch:
            want = sorted({e for row in ideal for e in row} - set(resident))
            self.prefetch(layer, want, set(slots))
        return self._run(h, w, idx, idx_l, union, slots, None).half()

    def _run_grouped(self, h, w, idx_l, union, slots, out: torch.Tensor):
        """All routed experts of a <= 16-row pass in three grouped launches (kernels/carthage_moe.cu)."""
        from runtime import engine as E
        q = E.carthage_qlinear
        M, kk = h.shape[0], w.shape[1]
        meta_exp, pair_row, pair_widx = [], [], []
        max_rows = 1
        for e, s in zip(union, slots, strict=True):  # union is ascending: pairs come out expert-major, ascending
            rows = [(r, idx_l[r].index(e)) for r in range(M) if e in idx_l[r]]
            meta_exp += [s, len(pair_row), len(rows)]
            pair_row += [r for r, _ in rows]
            pair_widx += [r * kk + j for r, j in rows]
            max_rows = max(max_rows, len(rows))
        P, n_exp = len(pair_row), len(union)
        meta = torch.tensor(meta_exp + pair_row + pair_widx, dtype=torch.int32).to(h.device, non_blocking=True)
        hidden, inter = h.shape[1], self.inter
        a = q.quantize_per_token(h)
        H = q.moe_gate_up(*a, self.buf, self.offs, meta, n_exp, P, max_rows, inter, hidden, self.group)
        aH = q.quantize_per_token(H)
        Y = q.moe_down(*aH, self.buf, self.offs, meta, n_exp, P, max_rows, hidden, inter, self.group)
        q.moe_combine(Y, w.float().contiguous().view(-1), meta, n_exp, out)

    def _run(self, h, w, idx, idx_l, union, slots, out) -> torch.Tensor:
        """Runs experts `union` (in `slots`) on their routed rows and accumulates into out (fp32, created if None)."""
        from runtime import engine as E
        M = h.shape[0]
        ref = E.REFERENCE_MATH
        if not union:  # a restricted draft step with no resident expert in this layer: the MoE block adds nothing
            return torch.zeros_like(h, dtype=torch.float32) if out is None else out
        if not ref and M <= 16 and self.fused:
            if out is None:
                out = torch.zeros_like(h, dtype=torch.float32)
            self._run_grouped(h, w, idx_l, union, slots, out)
            for s in slots:
                self.free[s].record()
            return out
        a = None if ref else E.carthage_qlinear.quantize_per_token(h)
        if out is None:
            out = torch.zeros_like(h, dtype=torch.float32)
        wmat = torch.zeros(M, self.E, device=h.device).scatter_(1, idx, w)  # [M, E] combine weights
        for e, s in zip(union, slots, strict=True):
            rows = [r for r in range(M) if e in idx_l[r]]
            g, u, d = self.slots[s]
            if len(rows) == M:
                ri, hs, aa = None, h, a
            else:
                ri = torch.tensor(rows, device=h.device)
                hs = h.index_select(0, ri)
                aa = None if ref else tuple(t.index_select(0, ri) for t in cast(tuple, a))  # a is set when not ref
            if ref:
                y = d.ref(F.silu(g.ref(hs)) * u.ref(hs))
            else:
                y = d(F.silu(g.q(*cast(tuple, aa))) * u.q(*cast(tuple, aa)))  # aa is set when not ref
            we = wmat[:, e] if ri is None else wmat[:, e].index_select(0, ri)
            if ri is None:
                out += y.float() * we[:, None]
            else:
                out.index_add_(0, ri, y.float() * we[:, None])
        for s in slots:
            self.free[s].record()
        return out
