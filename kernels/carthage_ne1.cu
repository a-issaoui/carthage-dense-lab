// NE1 (results/step5/PREREG_MOE6R.md): GPU MoE experts in the CPU experts' EXACT numerics, so a decoded token does not
// depend on which (layer, expert) pairs sit in VRAM. The arithmetic is native/test_ne1_expert.cu's (bit-identical to
// kernels/cpu_moe.cpp cm_experts_accumulate_row at the MoE shapes; glibc expf port: native/test_ne1_expf.cu), driven
// by the DEVICE routing (ridx) so the work can be queued before the host knows the routing (HG1). Experts are in the
// CPU layout in a VRAM cache of blocks; tab[e] = this layer's block of expert e, or -1 (not resident: skipped).
// M rows (1 = decode, 2..16 = a verify pass, N5 G356 c), k routed slots per row. Slot j = row * k + i: e = ridx[j];
// outputs y[j][N] (fp32). Every slot is computed by the same threads' arithmetic whatever M is.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef NE1_EXPF_V
#define NE1_EXPF_V 31  // test_ne1_expf 2026-10-16: every variant with bit 4 (r fused) matches glibc on all 2^32 inputs
#endif

__constant__ uint64_t NE1_T[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull};

template <int V>
__device__ __forceinline__ float ne1_expf(float x) {  // = native/test_ne1_expf.cu (keep in sync)
    const double N = 32.0, InvLn2N = 0x1.71547652b82fep+0 * N, SHIFT = 0x1.8p+52;
    const double C0 = 0x1.c6af84b912394p-5 / N / N / N, C1 = 0x1.ebfce50fac4f3p-3 / N / N, C2 = 0x1.62e42ff0c52d6p-1 / N;
    const uint32_t ux = __float_as_uint(x), abstop = (ux >> 20) & 0x7ff;
    if (abstop >= (__float_as_uint(88.0f) >> 20)) {
        if (ux == __float_as_uint(-INFINITY)) return 0.0f;
        if (abstop >= (__float_as_uint(INFINITY) >> 20)) return x + x;
        if (x > 0x1.62e42ep6f) return __int_as_float(0x7f800000);
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = (double)x;
    const double z = __dmul_rn(InvLn2N, xd);
    double kd = (V & 1) ? __fma_rn(InvLn2N, xd, SHIFT) : __dadd_rn(z, SHIFT);
    const uint64_t ki = (uint64_t)__double_as_longlong(kd);
    kd = __dsub_rn(kd, SHIFT);
    const double r = (V & 16) ? __fma_rn(InvLn2N, xd, -kd) : __dsub_rn(z, kd);
    uint64_t t = NE1_T[ki % 32];
    t += ki << (52 - 5);
    const double s = __longlong_as_double((long long)t);
    const double zz = (V & 2) ? __fma_rn(C0, r, C1) : __dadd_rn(__dmul_rn(C0, r), C1);
    const double r2 = __dmul_rn(r, r);
    double y = (V & 4) ? __fma_rn(C2, r, 1.0) : __dadd_rn(__dmul_rn(C2, r), 1.0);
    y = (V & 8) ? __fma_rn(zz, r2, y) : __dadd_rn(__dmul_rn(zz, r2), y);
    y = __dmul_rn(y, s);
    return __double2float_rn(y);
}

// cm_quantize of one 64-chunk per warp (exact: amax is order-free, the integer sum exact). Row j's input at
// x + j * xstride; with tab / ridx, rows of non-resident experts are skipped. f16 input = the CPU path's __half2float.
template <typename T>
__global__ void ne1_quantize_kernel(const T* x, int K, int xstride, int8_t* a, float* xs, float* asum,
                                    const int* tab, const int32_t* ridx) {
    const int c = blockIdx.x, j = blockIdx.y, lane = threadIdx.x;
    if (tab && tab[ridx[j]] < 0) return;
    const T* xr = x + (size_t)j * xstride;
    float v0, v1;
    if constexpr (sizeof(T) == 2) { v0 = __half2float(xr[c * 64 + lane]); v1 = __half2float(xr[c * 64 + 32 + lane]); }
    else { v0 = xr[c * 64 + lane]; v1 = xr[c * 64 + 32 + lane]; }
    float m = fmaxf(fabsf(v0), fabsf(v1));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float amax = fmaxf(1e-8f, m);
    const float inv = __fdiv_rn(127.f, amax);
    const int q0 = max(-127, min(127, (int)rintf(__fmul_rn(v0, inv))));
    const int q1 = max(-127, min(127, (int)rintf(__fmul_rn(v1, inv))));
    int8_t* ar = a + (size_t)j * K;
    ar[c * 64 + lane] = (int8_t)q0;
    ar[c * 64 + 32 + lane] = (int8_t)q1;
    int s = q0 + q1;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) { xs[(size_t)j * (K / 64) + c] = __fdiv_rn(amax, 127.f); asum[(size_t)j * (K / 64) + c] = (float)s; }
}

// y[j][n] = cm_col_pair_row's column n for routed slot j's expert; one warp per column. part: byte offsets of this
// matrix's w / s / o inside an expert block (o < 0: symmetric, o = -8 s). Slot j reads input row j / a_div (k: the
// slots of a row share its input; 1: one input row per slot).
__global__ void ne1_routed_gemv_kernel(const int8_t* a, const float* xs, const float* asum, int a_div,
                                       const uint8_t* cache, long long block_bytes, long long off_w, long long off_s,
                                       long long off_o, const int* tab, const int32_t* ridx, int N, int K, int group,
                                       float* y) {
    const int j = blockIdx.y, blk = tab[ridx[j]];
    if (blk < 0) return;
    const int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (n >= N) return;
    const uint8_t* base = cache + (size_t)blk * block_bytes;
    const uint8_t* w = base + off_w;
    const __half* s = (const __half*)(base + off_s);
    const __half* o = off_o >= 0 ? (const __half*)(base + off_o) : nullptr;
    const int C = K / 64, G = K / group, cpg = group / 64;
    const int8_t* ar = a + (size_t)(j / a_div) * K;
    const float* xr = xs + (size_t)(j / a_div) * C;
    const float* sr = asum + (size_t)(j / a_div) * C;
    float acc = 0.f;
    for (int c0 = 0; c0 < C; c0 += 32) {
        const int ch = c0 + lane;
        int isum = 0;
        if (ch < C) {
            const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)n * (K / 2) + (size_t)ch * 32);
            const int4* av = reinterpret_cast<const int4*>(ar + (size_t)ch * 64);
            for (int b = 0; b < 2; ++b) {
                const uint4 wb = wv[b];
                const int4 alo = av[2 * b], ahi = av[2 * b + 1];
                const uint32_t ws[4] = {wb.x, wb.y, wb.z, wb.w};
                const int al[4] = {alo.x, alo.y, alo.z, alo.w}, ah[4] = {ahi.x, ahi.y, ahi.z, ahi.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    isum = __dp4a((int)(ws[q] & 0x0F0F0F0Fu), al[q], isum);
                    isum = __dp4a((int)((ws[q] >> 4) & 0x0F0F0F0Fu), ah[q], isum);
                }
            }
        }
        float term = 0.f;
        if (ch < C) {
            const int g = ch / cpg;
            const float s0 = __half2float(s[(size_t)n * G + g]);
            const float o0 = o ? __half2float(o[(size_t)n * G + g]) : __fmul_rn(-8.f, s0);
            term = __fmul_rn(xr[ch], __fadd_rn(__fmul_rn(s0, (float)isum), __fmul_rn(o0, sr[ch])));
        }
        for (int l = 0; l < 32 && c0 + l < C; ++l) {
            const float tl = __shfl_sync(0xffffffffu, term, l);
            if (lane == 0) acc = __fadd_rn(acc, tl);
        }
    }
    if (lane == 0) y[(size_t)j * N + n] = __fadd_rn(acc, 0.f);
}

__global__ void ne1_silu_mul_kernel(float* g, const float* u, int I, const int* tab, const int32_t* ridx) {
    const int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (tab[ridx[j]] < 0 || i >= I) return;
    float* gr = g + (size_t)j * I;
    const float* ur = u + (size_t)j * I;
    gr[i] = __fmul_rn(__fdiv_rn(gr[i], __fadd_rn(1.f, ne1_expf<NE1_EXPF_V>(-gr[i]))), ur[i]);
}

// G359: one cache replacement's table update, by value in stream order (old_id < 0: the block was empty)
__global__ void ne1_tab_set_kernel(int* tab, int old_id, int new_id, int block) {
    if (old_id >= 0) tab[old_id] = -1;
    tab[new_id] = block;
}

void launch_ne1_tab_set(int* tab, int old_id, int new_id, int block, cudaStream_t st) {
    ne1_tab_set_kernel<<<1, 1, 0, st>>>(tab, old_id, new_id, block);
}

// The resident routed experts of M rows: h (fp16 [M][H]) -> y[M * k][H] (fp32; slots of non-resident experts untouched).
// Scratch: a [M * k * max(H, I)] int8, xs / asum [M * k * max(H, I) / 64], g / u [M * k * I] fp32.
// part offsets: off[0..8] = gate w, up w, down w, gate s, gate o, up s, up o, down s, down o (o < 0: symmetric).
bool launch_ne1_experts(const __half* h, int M, int H, int I, int group, int k, const uint8_t* cache,
                        long long block_bytes, const long long* off, const int* tab, const int32_t* ridx, int8_t* a,
                        float* xs, float* asum, float* g, float* u, float* y, cudaStream_t st) {
    if (H % 64 || I % 64 || group % 64 || H % group || I % group || k < 1 || M < 1) return false;
    if (block_bytes % 16 || off[0] % 16 || off[1] % 16 || off[2] % 16) return false;  // uint4 weight loads (Codex NE1 #2)
    const int S = M * k;
    ne1_quantize_kernel<__half><<<dim3(H / 64, M), 32, 0, st>>>(h, H, H, a, xs, asum, nullptr, nullptr);
    const dim3 gi((I + 7) / 8, S), gh((H + 7) / 8, S);
    ne1_routed_gemv_kernel<<<gi, 256, 0, st>>>(a, xs, asum, k, cache, block_bytes, off[0], off[3], off[4], tab, ridx,
                                               I, H, group, g);
    ne1_routed_gemv_kernel<<<gi, 256, 0, st>>>(a, xs, asum, k, cache, block_bytes, off[1], off[5], off[6], tab, ridx,
                                               I, H, group, u);
    ne1_silu_mul_kernel<<<dim3((I + 255) / 256, S), 256, 0, st>>>(g, u, I, tab, ridx);
    ne1_quantize_kernel<float><<<dim3(I / 64, S), 32, 0, st>>>(g, I, I, a, xs, asum, tab, ridx);
    ne1_routed_gemv_kernel<<<gh, 256, 0, st>>>(a, xs, asum, 1, cache, block_bytes, off[2], off[7], off[8], tab, ridx,
                                               H, I, group, y);
    return true;
}
