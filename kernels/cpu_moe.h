// CPU W4A8 kernels shared by the Python extension (kernels/carthage_cpu.cpp) and the native runtime, so the Python
// engine stays an exact oracle for CPU-resident MoE experts. Compiled with -ffp-contract=off in both builds.
#pragma once
#include <cstdint>

struct W4Cpu {           // one linear in the CPU layout (runtime/qlinear.py to_cpu_layout)
    const uint8_t* w;    // [N, K/2]: per 32-k block, byte j = q[k0+j] | q[k0+16+j] << 4
    const uint16_t* s;   // scales  [N, K/group] fp16 (the checkpoint's own precision: lossless)
    const uint16_t* o;   // offsets [N, K/group] fp16, or nullptr for symmetric quantization: o = -8 s (exact in
                         // fp32 and fp16, so the same bits as a stored offset; 4x fewer scale bytes per token)
    int64_t N, K, group;
};

// x [M, K] f32 -> a [M, K] int8, xs [M, K/64] f32 (one scale per 64-wide chunk)
void cm_quantize(const float* x, int64_t M, int64_t K, int8_t* a, float* xs);
// y [M, N] f32 = W4A8 product (+ bias); M <= 64
void cm_qlinear(const int8_t* a, const float* xs, int64_t M, const W4Cpu& L, const float* bias, float* y);
// One MoE expert on rows `rows` of h [*, H]: gate / up -> SiLU(gate) * up -> down, out[rows[i]] += wts[i] * y[i]
// (fp32, in the given row order; any number of rows, processed 64 at a time)
void cm_expert_accumulate(const float* h, int64_t H, const int64_t* rows, int64_t n_rows, const float* wts,
                          const W4Cpu& gate, const W4Cpu& up, const W4Cpu& down, float* out);
// CF1: the routed experts of ONE row in two OpenMP regions (every expert's gate + up columns, then every expert's down
// columns) instead of three per expert; out[k] += wts[e] * y_e[k] in the given expert order. Bit-identical to calling
// cm_expert_accumulate per expert in that order (same per-column arithmetic). ex = n x {gate, up, down}. Returns false
// (nothing done) for shapes it does not take; the caller then uses cm_expert_accumulate.
bool cm_experts_accumulate_row(const float* h, int64_t H, int n, const W4Cpu* const* ex, const float* wts, float* out);
// NE1: as cm_experts_accumulate_row, but expert e's y_e is taken from yg[e] when yg && yg[e] (computed elsewhere in
// the same numerics, e.g. by the GPU NE1 kernels; ex[3e..3e+2] are then not read) - same combine order and arithmetic
// before_combine(arg), if given, runs after this function's own experts and before the combine (NE1: wait for the
// GPU experts' y_e while the CPU computed its own)
bool cm_experts_accumulate_row_y(const float* h, int64_t H, int n, const W4Cpu* const* ex, const float* wts,
                                 const float* const* yg, float* out, void (*before_combine)(void*) = nullptr,
                                 void* arg = nullptr);
// The rows path (N5 G385): n experts in one OpenMP region, one expert per thread, expert e on rows
// rows[off[e]..off[e+1]) of h with weights wts[off[e]..off[e+1]) (off: n + 1 entries from 0, nondecreasing, at most 64 rows per
// expert); then out[row] += w * y in the given expert order, each expert's rows in its order. Bit-identical to calling
// cm_expert_accumulate per expert in that order (the same per-expert body) when out overlaps neither h nor an expert. Returns false
// with out untouched for shapes or offsets it does not take, and when a worker fails (allocation).
// G356 c: entry i's y is taken from yg[i] when yg && yg[i] (as cm_experts_accumulate_row_y; an expert has all of its
// entries there or none, else false), and before_combine(arg) runs after this function's own experts (not when a
// shape or offset is refused: the caller's fallback then reads no yg).
bool cm_experts_accumulate_rows(const float* h, int64_t H, int n, const W4Cpu* const* ex, const int64_t* rows,
                                const float* wts, const int64_t* off, float* out, const float* const* yg = nullptr,
                                void (*before_combine)(void*) = nullptr, void* arg = nullptr);
// GPU W4 packing ([K/8, N] int32, runtime/qlinear.py pack_w4) + fp16 scales/offsets [K/group, N] -> CPU layout
// (o may be nullptr: offsets not stored, see W4Cpu)
void cm_to_cpu_layout(const int32_t* qweight, const uint16_t* scales_f16, const uint16_t* offsets_f16, int64_t K,
                      int64_t N, int64_t group, uint8_t* w, uint16_t* s, uint16_t* o);
// true if every offset equals -8 * scale exactly (symmetric quantization: the offsets need not be stored)
bool cm_offsets_symmetric(const uint16_t* scales_f16, const uint16_t* offsets_f16, int64_t n);
// OpenMP threads = physical cores unless OMP_NUM_THREADS is set: hyper-threads compete for the same load ports and
// memory bandwidth (measured on the 6-core i7: native MoE decode 49.7 ms/token with 12 threads, 36.7 with 6)
void cm_default_threads();
