// N5 G208 stage 1 (research/n5/plans/2026-11-11_g208_stage1_design.md D.1, FIXES G249): the 7B's KV8V cache layout,
// host only (no CUDA), so the host test and the lint build it. Three slabs over all layers: K (fp16 elements), V (int8
// bytes) and the V scales (fp16, one per KV8_GROUP = 32 stored elements). Row order [layer][slot][KVH][N] as
// launch_rope_kv8 indexes a per-layer cache (r = (slot * KVH + h) * N + p, kernels/carthage_kv8.cu), so a per-layer
// view (slab + layer_kv() * li) looks exactly like a per-layer allocation. Every offset is size_t.
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace carthage {

struct KvLayout {
    int L = 0, slots = 0, KVH = 0, N = 0, D = 0, NG = 0;  // N = max_len, NG = D / 32
    size_t rows_layer() const { return (size_t)slots * KVH * N; }
    size_t row(int s, int h, int64_t p) const { return ((size_t)s * KVH + h) * (size_t)N + (size_t)p; }
    // element offsets (K: __half elements, V: int8 bytes, S: __half elements) of (layer, slot, head, pos, j / group)
    size_t k_off(int li, int s, int h, int64_t p, int j) const { return ((size_t)li * rows_layer() + row(s, h, p)) * D + j; }
    size_t v_off(int li, int s, int h, int64_t p, int j) const { return k_off(li, s, h, p, j); }
    size_t s_off(int li, int s, int h, int64_t p, int g) const { return ((size_t)li * rows_layer() + row(s, h, p)) * NG + g; }
    size_t layer_kv() const { return rows_layer() * D; }  // per-layer stride, K / V elements
    size_t layer_s() const { return rows_layer() * NG; }  // per-layer stride, scale elements
    size_t slot_kv(int s) const { return (size_t)s * KVH * N * D; }  // = the fp16 engine's kv_off_
    size_t slot_s(int s) const { return (size_t)s * KVH * N * NG; }
    size_t k_bytes() const { return layer_kv() * L * 2; }
    size_t v_bytes() const { return layer_kv() * L; }
    size_t s_bytes() const { return layer_s() * L * 2; }

    // fails closed: every dimension >= 1, D % 32 == 0, N <= INT_MAX / D (the kernels index positions with int), and
    // L * slots * KVH * N * D * 2 (the K slab's bytes) representable in size_t
    static KvLayout make(int L, int slots, int KVH, int N, int D) {
        if (L < 1 || slots < 1 || KVH < 1 || N < 1 || D < 1)
            throw std::runtime_error("KvLayout: every dimension must be >= 1");
        if (D % 32) throw std::runtime_error("KvLayout: head_dim " + std::to_string(D) + " is not a multiple of 32");
        if (N > std::numeric_limits<int>::max() / D) throw std::runtime_error("KvLayout: max_len x head_dim exceeds INT_MAX");
        size_t b = 2;
        for (int f : {L, slots, KVH, N, D})
            if (__builtin_mul_overflow(b, (size_t)f, &b)) throw std::runtime_error("KvLayout: the cache size overflows size_t");
        KvLayout k;
        k.L = L; k.slots = slots; k.KVH = KVH; k.N = N; k.D = D; k.NG = D / 32;
        return k;
    }
};

}  // namespace carthage
