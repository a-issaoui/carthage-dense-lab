#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

enum class W3Mode { kBaseOnly, kFused, kSecondKernel };

struct W3Args {
    const int32_t* a;       // [K/4] int8 x4 activations (engine format, M = 1)
    const float* xs;        // [K/64] chunk scales
    const int32_t* asum;    // [K/64] chunk sums of a
    const uint32_t* qw3;    // [K/64 * 6, N] packed 3-bit codes
    const __half* scales;   // [K/64, N]
    __half* y;              // [N]
    int N, K;
    const int32_t* idx;     // [n_sel] sorted selected input channels
    const float* rscale;    // [n_sel] per-channel residual scale
    const uint32_t* rq;     // [ceil(n_sel/4), N] packed int8 residuals
    int n_sel;
};

struct W3AArgs {
    const int32_t* a;       // [K/4] int8 x4 activations (engine format, M = 1)
    const float* xs;        // [K/64] activation scales
    const int32_t* asum;    // [K/64] activation integer sums
    const uint32_t* qw3;    // [K/64 * 6, N] packed unsigned codes 0..7
    const __half* scales;   // [K/64, N]
    const __half* offsets;  // [K/64, N]
    __half* y;              // [N]
    int N, K;
};

void launch_w3_gemv(const W3Args& p, W3Mode mode, cudaStream_t st);
void launch_w3a_gemv(const W3AArgs& p, cudaStream_t st);
// Diagnostic-only scalar decode of one output column.  This intentionally does
// not reuse the optimized W3Dot path: it exposes the integer dot product and
// scaled contribution of every 64-value group so packing, activation sums,
// metadata indexing, and the final reduction can be checked independently.
void launch_w3a_debug(const W3AArgs& p, int output_col, int32_t* group_dots,
                      float* group_values, float* output_sum, cudaStream_t st);
int w3_max_sel();
