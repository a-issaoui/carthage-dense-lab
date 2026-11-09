// G191 step 2b: the load-time GEMV choice (kernels/carthage_qlinear.cu gemv_tune): the engine lists each one-row linear
// shape with its layer instances; every candidate is byte-identical, the fastest is cached per (GPU, driver, build).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

struct GemvTuneInst { const uint32_t* qw; const __half* scales; const __half* offsets; const __half* bias; };
struct GemvTuneShape { int bits, n, k, group; std::vector<GemvTuneInst> inst; };
void gemv_tune(const std::vector<GemvTuneShape>& shapes, const int32_t* a, const float* xs, const int32_t* asum,
               cudaStream_t st);
// the one GEMV launcher (kernels/carthage_qlinear.cu): the tuner times the rules' own launch through it
void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y,
                    int M, int N, int K, int group, cudaStream_t st);
