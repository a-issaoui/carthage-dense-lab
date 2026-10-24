#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define WARP_SIZE 32
#define BLOCK_SIZE 128

// Extract signed 4-bit integer from a 32-bit register and sign-extend to 8-bit
__device__ __forceinline__ int8_t extract_s4(uint32_t val, int bit_pos) {
    int32_t res;
    asm("bfe.s32 %0, %1, %2, 4;" : "=r"(res) : "r"(val), "r"(bit_pos));
    return (int8_t)res;
}

// Convert 8 signed INT4 weights in a 32-bit register into TWO 32-bit registers (each 4 int8s)
__device__ __forceinline__ void unpack_8s4_to_2s8(uint32_t packed_w, int32_t &w_low_4s8, int32_t &w_high_4s8) {
    int8_t w0 = extract_s4(packed_w, 0);
    int8_t w1 = extract_s4(packed_w, 4);
    int8_t w2 = extract_s4(packed_w, 8);
    int8_t w3 = extract_s4(packed_w, 12);
    int8_t w4 = extract_s4(packed_w, 16);
    int8_t w5 = extract_s4(packed_w, 20);
    int8_t w6 = extract_s4(packed_w, 24);
    int8_t w7 = extract_s4(packed_w, 28);

    uint8_t u0 = (uint8_t)w0, u1 = (uint8_t)w1, u2 = (uint8_t)w2, u3 = (uint8_t)w3;
    uint8_t u4 = (uint8_t)w4, u5 = (uint8_t)w5, u6 = (uint8_t)w6, u7 = (uint8_t)w7;

    w_low_4s8  = (int32_t)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
    w_high_4s8 = (int32_t)(u4 | (u5 << 8) | (u6 << 16) | (u7 << 24));
}

// Convert 16 signed INT2 weights in a 32-bit register into FOUR 32-bit registers (each 4 int8s)
__device__ __forceinline__ void unpack_16s2_to_4s8(uint32_t packed_w, int32_t &b0, int32_t &b1, int32_t &b2, int32_t &b3) {
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
        int32_t w0, w1, w2, w3;
        int base = group * 8;
        asm("bfe.s32 %0, %1, %2, 2;" : "=r"(w0) : "r"(packed_w), "r"(base + 0));
        asm("bfe.s32 %0, %1, %2, 2;" : "=r"(w1) : "r"(packed_w), "r"(base + 2));
        asm("bfe.s32 %0, %1, %2, 2;" : "=r"(w2) : "r"(packed_w), "r"(base + 4));
        asm("bfe.s32 %0, %1, %2, 2;" : "=r"(w3) : "r"(packed_w), "r"(base + 6));
        uint32_t pack = (uint32_t)(w0 & 0xFF) |
                        ((uint32_t)(w1 & 0xFF) << 8) |
                        ((uint32_t)(w2 & 0xFF) << 16) |
                        ((uint32_t)(w3 & 0xFF) << 24);
        if (group == 0) b0 = (int32_t)pack;
        else if (group == 1) b1 = (int32_t)pack;
        else if (group == 2) b2 = (int32_t)pack;
        else b3 = (int32_t)pack;
    }
}

// =============================================================================
// INT8 Kernels
// =============================================================================
__global__ void dp4a_gemv_coalesced_device_kernel(
    const int32_t* __restrict__ A, const int32_t* __restrict__ B, float* __restrict__ C,
    int N, int K_packed, float alpha
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    int32_t sum = 0;
    #pragma unroll 4
    for (int k = 0; k < K_packed; ++k) {
        sum = __dp4a(A[k], B[k * N + col], sum);
    }
    C[col] = (float)sum * alpha;
}

__global__ void dp4a_gemv_coalesced_gpu_scale_kernel(
    const int32_t* __restrict__ A, const int32_t* __restrict__ B, float* __restrict__ C,
    int N, int K_packed, const float* __restrict__ alpha_ptr
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    float alpha = *alpha_ptr;
    int32_t sum = 0;
    #pragma unroll 4
    for (int k = 0; k < K_packed; ++k) {
        sum = __dp4a(A[k], B[k * N + col], sum);
    }
    C[col] = (float)sum * alpha;
}

void launch_dp4a_gemv_coalesced(
    const int32_t* A, const int32_t* B, float* C,
    int N, int K_packed, float alpha, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dp4a_gemv_coalesced_device_kernel<<<grid, block, 0, stream>>>(A, B, C, N, K_packed, alpha);
}

void launch_dp4a_gemv_coalesced_gpu_scale(
    const int32_t* A, const int32_t* B, float* C,
    int N, int K_packed, const float* alpha_ptr, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dp4a_gemv_coalesced_gpu_scale_kernel<<<grid, block, 0, stream>>>(A, B, C, N, K_packed, alpha_ptr);
}

// Tiled Batched GEMM (M >= 2)
#define BM 64
#define BN 64
#define BK_PACKED 16
#define TM 4
#define TN 4

template<bool USE_PTR>
__global__ void __launch_bounds__(256) dp4a_tiled_gemm_device_template_kernel(
    const int32_t* __restrict__ A, const int32_t* __restrict__ B, float* __restrict__ C,
    int M, int N, int K_packed, float alpha_scalar, const float* __restrict__ alpha_ptr
) {
    __shared__ int32_t s_A[BM][BK_PACKED];
    __shared__ int32_t s_B[BK_PACKED][BN];

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int bx = blockIdx.x, by = blockIdx.y;
    int32_t accum[TM][TN] = {0};
    int row_start = by * BM, col_start = bx * BN;
    int num_tiles = (K_packed + BK_PACKED - 1) / BK_PACKED;

    for (int t = 0; t < num_tiles; ++t) {
        int k_offset = t * BK_PACKED;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int load_idx = tid * 4 + i;
            int r = load_idx / BK_PACKED, c = load_idx % BK_PACKED;
            s_A[r][c] = ((row_start + r) < M && (k_offset + c) < K_packed) ? A[(row_start + r) * K_packed + k_offset + c] : 0;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int load_idx = tid * 4 + i;
            int r = load_idx / BN, c = load_idx % BN;
            s_B[r][c] = ((k_offset + r) < K_packed && (col_start + c) < N) ? B[(k_offset + r) * N + col_start + c] : 0;
        }
        __syncthreads();

        int thread_row = threadIdx.y * TM, thread_col = threadIdx.x * TN;
        #pragma unroll
        for (int k = 0; k < BK_PACKED; ++k) {
            int32_t reg_A[TM], reg_B[TN];
            #pragma unroll
            for (int m = 0; m < TM; ++m) reg_A[m] = s_A[thread_row + m][k];
            #pragma unroll
            for (int n = 0; n < TN; ++n) reg_B[n] = s_B[k][thread_col + n];
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    accum[m][n] = __dp4a(reg_A[m], reg_B[n], accum[m][n]);
                }
            }
        }
        __syncthreads();
    }

    float final_alpha = USE_PTR ? (*alpha_ptr) : alpha_scalar;
    int thread_row = threadIdx.y * TM, thread_col = threadIdx.x * TN;
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int global_r = row_start + thread_row + m;
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            int global_c = col_start + thread_col + n;
            if (global_r < M && global_c < N) {
                C[global_r * N + global_c] = (float)accum[m][n] * final_alpha;
            }
        }
    }
}

void launch_dp4a_tiled_gemm(
    const int32_t* A, const int32_t* B, float* C,
    int M, int N, int K_packed, float alpha, cudaStream_t stream) {
    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_tiled_gemm_device_template_kernel<false><<<grid, block, 0, stream>>>(A, B, C, M, N, K_packed, alpha, nullptr);
}

void launch_dp4a_tiled_gemm_gpu_scale(
    const int32_t* A, const int32_t* B, float* C,
    int M, int N, int K_packed, const float* alpha_ptr, cudaStream_t stream) {
    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_tiled_gemm_device_template_kernel<true><<<grid, block, 0, stream>>>(A, B, C, M, N, K_packed, 0.0f, alpha_ptr);
}

// =============================================================================
// W4A8 Kernels (Weights INT4, Activations INT8)
// =============================================================================
template<bool USE_PTR>
__global__ void dp4a_w4a8_gemv_device_kernel(
    const int32_t* __restrict__ A, const uint32_t* __restrict__ B, float* __restrict__ C,
    int N, int K_packed_w4, float alpha_scalar, const float* __restrict__ alpha_ptr
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    int32_t sum = 0;
    #pragma unroll 4
    for (int k = 0; k < K_packed_w4; ++k) {
        int32_t a_low  = A[2 * k];
        int32_t a_high = A[2 * k + 1];
        uint32_t b_raw = B[k * N + col];
        int32_t b_low, b_high;
        unpack_8s4_to_2s8(b_raw, b_low, b_high);
        sum = __dp4a(a_low, b_low, sum);
        sum = __dp4a(a_high, b_high, sum);
    }
    float final_alpha = USE_PTR ? (*alpha_ptr) : alpha_scalar;
    C[col] = (float)sum * final_alpha;
}

void launch_dp4a_w4a8_gemv(
    const int32_t* A, const uint32_t* B, float* C,
    int N, int K_packed_w4, float alpha, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dp4a_w4a8_gemv_device_kernel<false><<<grid, block, 0, stream>>>(A, B, C, N, K_packed_w4, alpha, nullptr);
}

void launch_dp4a_w4a8_gemv_gpu_scale(
    const int32_t* A, const uint32_t* B, float* C,
    int N, int K_packed_w4, const float* alpha_ptr, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dp4a_w4a8_gemv_device_kernel<true><<<grid, block, 0, stream>>>(A, B, C, N, K_packed_w4, 0.0f, alpha_ptr);
}

// W4A8 Tiled GEMM with cooperative shared-memory unpack
#define BK_INT8 64
#define BK_PACKED_W4 (BK_INT8 / 8)

template<bool USE_PTR>
__global__ void __launch_bounds__(256) dp4a_w4a8_tiled_gemm_device_kernel(
    const int32_t* __restrict__ A, const uint32_t* __restrict__ B, float* __restrict__ C,
    int M, int N, int K_packed_w4, float alpha_scalar, const float* __restrict__ alpha_ptr
) {
    __shared__ int32_t s_A[BM][BK_INT8 / 4];
    __shared__ int32_t s_B[BK_INT8 / 4][BN];

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int bx = blockIdx.x, by = blockIdx.y;
    int32_t accum[TM][TN] = {0};
    int row_start = by * BM, col_start = bx * BN;
    int num_tiles = (K_packed_w4 + BK_PACKED_W4 - 1) / BK_PACKED_W4;

    for (int t = 0; t < num_tiles; ++t) {
        int k_offset_w4 = t * BK_PACKED_W4;
        int k_offset_int8 = k_offset_w4 * 2;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int load_idx = tid * 4 + i;
            int r = load_idx / 16, c = load_idx % 16;
            s_A[r][c] = ((row_start + r) < M && (k_offset_int8 + c) < (K_packed_w4 * 2)) ? A[(row_start + r) * (K_packed_w4 * 2) + k_offset_int8 + c] : 0;
        }

        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int load_idx = tid * 2 + i;
            int r = load_idx / BN, c = load_idx % BN;
            int global_r = k_offset_w4 + r, global_c = col_start + c;
            uint32_t b_packed = (global_r < K_packed_w4 && global_c < N) ? B[global_r * N + global_c] : 0;
            int32_t b_low, b_high;
            unpack_8s4_to_2s8(b_packed, b_low, b_high);
            s_B[2 * r][c]     = b_low;
            s_B[2 * r + 1][c] = b_high;
        }
        __syncthreads();

        int thread_row = threadIdx.y * TM, thread_col = threadIdx.x * TN;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int32_t reg_A[TM], reg_B[TN];
            #pragma unroll
            for (int m = 0; m < TM; ++m) reg_A[m] = s_A[thread_row + m][k];
            #pragma unroll
            for (int n = 0; n < TN; ++n) reg_B[n] = s_B[k][thread_col + n];
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    accum[m][n] = __dp4a(reg_A[m], reg_B[n], accum[m][n]);
                }
            }
        }
        __syncthreads();
    }

    float final_alpha = USE_PTR ? (*alpha_ptr) : alpha_scalar;
    int thread_row = threadIdx.y * TM, thread_col = threadIdx.x * TN;
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int global_r = row_start + thread_row + m;
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            int global_c = col_start + thread_col + n;
            if (global_r < M && global_c < N) {
                C[global_r * N + global_c] = (float)accum[m][n] * final_alpha;
            }
        }
    }
}

void launch_dp4a_w4a8_tiled(
    const int32_t* A, const uint32_t* B, float* C,
    int M, int N, int K_packed_w4, float alpha, cudaStream_t stream) {
    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_w4a8_tiled_gemm_device_kernel<false><<<grid, block, 0, stream>>>(A, B, C, M, N, K_packed_w4, alpha, nullptr);
}

void launch_dp4a_w4a8_tiled_gpu_scale(
    const int32_t* A, const uint32_t* B, float* C,
    int M, int N, int K_packed_w4, const float* alpha_ptr, cudaStream_t stream) {
    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_w4a8_tiled_gemm_device_kernel<true><<<grid, block, 0, stream>>>(A, B, C, M, N, K_packed_w4, 0.0f, alpha_ptr);
}

// =============================================================================
// W2A8 Kernels (Weights INT2, Activations INT8) - Fused Prologue Zero-Staging
// Directly computes DP4A from 2-bit weights in registers without intermediate VRAM buffers
// =============================================================================
template<bool USE_PTR>
__global__ void dp4a_w2a8_gemv_device_kernel(
    const int32_t* __restrict__ A, const uint32_t* __restrict__ B, float* __restrict__ C,
    int N, int K_packed_w2, float alpha_scalar, const float* __restrict__ alpha_ptr
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    int32_t sum = 0;
    #pragma unroll 4
    for (int k = 0; k < K_packed_w2; ++k) {
        int32_t a0 = A[4 * k];
        int32_t a1 = A[4 * k + 1];
        int32_t a2 = A[4 * k + 2];
        int32_t a3 = A[4 * k + 3];
        uint32_t b_raw = B[k * N + col];
        int32_t b0, b1, b2, b3;
        unpack_16s2_to_4s8(b_raw, b0, b1, b2, b3);
        sum = __dp4a(a0, b0, sum);
        sum = __dp4a(a1, b1, sum);
        sum = __dp4a(a2, b2, sum);
        sum = __dp4a(a3, b3, sum);
    }
    float final_alpha = USE_PTR ? (*alpha_ptr) : alpha_scalar;
    C[col] = (float)sum * final_alpha;
}

void launch_dp4a_w2a8_gemv(
    const int32_t* A, const uint32_t* B, float* C,
    int N, int K_packed_w2, float alpha, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dp4a_w2a8_gemv_device_kernel<false><<<grid, block, 0, stream>>>(A, B, C, N, K_packed_w2, alpha, nullptr);
}

void launch_dp4a_w2a8_gemv_gpu_scale(
    const int32_t* A, const uint32_t* B, float* C,
    int N, int K_packed_w2, const float* alpha_ptr, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dp4a_w2a8_gemv_device_kernel<true><<<grid, block, 0, stream>>>(A, B, C, N, K_packed_w2, 0.0f, alpha_ptr);
}

template<bool USE_PTR>
__global__ void dp4a_w2a8_batched_gemv_device_kernel(
    const int32_t* __restrict__ A, const uint32_t* __restrict__ B, float* __restrict__ C,
    int M, int N, int K_packed_w2, float alpha_scalar, const float* __restrict__ alpha_ptr
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    int K_packed_a = K_packed_w2 * 4;
    int32_t sum[16] = {0};
    #pragma unroll 2
    for (int k = 0; k < K_packed_w2; ++k) {
        uint32_t b_raw = B[k * N + col];
        int32_t b0, b1, b2, b3;
        unpack_16s2_to_4s8(b_raw, b0, b1, b2, b3);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            int32_t a0 = A[m * K_packed_a + 4 * k];
            int32_t a1 = A[m * K_packed_a + 4 * k + 1];
            int32_t a2 = A[m * K_packed_a + 4 * k + 2];
            int32_t a3 = A[m * K_packed_a + 4 * k + 3];
            sum[m] = __dp4a(a0, b0, sum[m]);
            sum[m] = __dp4a(a1, b1, sum[m]);
            sum[m] = __dp4a(a2, b2, sum[m]);
            sum[m] = __dp4a(a3, b3, sum[m]);
        }
    }
    float final_alpha = USE_PTR ? (*alpha_ptr) : alpha_scalar;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        C[m * N + col] = (float)sum[m] * final_alpha;
    }
}

void launch_dp4a_w2a8_batched(
    const int32_t* A, const uint32_t* B, float* C,
    int M, int N, int K_packed_w2, float alpha, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dp4a_w2a8_batched_gemv_device_kernel<false><<<grid, block, 0, stream>>>(A, B, C, M, N, K_packed_w2, alpha, nullptr);
}

void launch_dp4a_w2a8_batched_gpu_scale(
    const int32_t* A, const uint32_t* B, float* C,
    int M, int N, int K_packed_w2, const float* alpha_ptr, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dp4a_w2a8_batched_gemv_device_kernel<true><<<grid, block, 0, stream>>>(A, B, C, M, N, K_packed_w2, 0.0f, alpha_ptr);
}

// =============================================================================
// Fused Macro-Kernel: RMSNorm + Dynamic Quantize + DP4A Pack
// =============================================================================
__device__ __forceinline__ float fnq_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float fnq_warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ float fnq_block_reduce_sum(float val, float* s_scratch, int tid, int num_warps) {
    int lane = tid % WARP_SIZE;
    int wid = tid / WARP_SIZE;
    val = fnq_warp_reduce_sum(val);
    if (lane == 0) s_scratch[wid] = val;
    __syncthreads();

    float block_sum = 0.0f;
    if (wid == 0) {
        float warp_val = (lane < num_warps) ? s_scratch[lane] : 0.0f;
        block_sum = fnq_warp_reduce_sum(warp_val);
    }
    __syncthreads();
    return block_sum;
}

__device__ float fnq_block_reduce_max(float val, float* s_scratch, int tid, int num_warps) {
    int lane = tid % WARP_SIZE;
    int wid = tid / WARP_SIZE;
    val = fnq_warp_reduce_max(val);
    if (lane == 0) s_scratch[wid] = val;
    __syncthreads();

    float block_max = 0.0f;
    if (wid == 0) {
        float warp_val = (lane < num_warps) ? s_scratch[lane] : 0.0f;
        block_max = fnq_warp_reduce_max(warp_val);
    }
    __syncthreads();
    return block_max;
}

__device__ __forceinline__ float to_float_val(float v) { return v; }
__device__ __forceinline__ float to_float_val(half v) { return __half2float(v); }

template<typename T>
__global__ void fused_rms_norm_quant_pack_device_kernel(
    const T* __restrict__ X,
    const T* __restrict__ Weight,
    int32_t* __restrict__ Out_Packed,
    float* __restrict__ Out_Scale,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x / WARP_SIZE;

    __shared__ float s_scratch[32];
    __shared__ float s_r_rms;
    __shared__ float s_inv_scale;
    extern __shared__ float s_norm[];

    const T* row_x = X + row * D;

    float thread_sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float xi = to_float_val(row_x[i]);
        thread_sum_sq += xi * xi;
    }

    float total_sum_sq = fnq_block_reduce_sum(thread_sum_sq, s_scratch, tid, num_warps);
    if (tid == 0) {
        float mean_sq = total_sum_sq / (float)D;
        s_r_rms = rsqrtf(mean_sq + eps);
    }
    __syncthreads();

    float r_rms = s_r_rms;
    float thread_max_val = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float xi = to_float_val(row_x[i]);
        float wi = to_float_val(Weight[i]);
        float x_norm = xi * r_rms * wi;
        s_norm[i] = x_norm;
        thread_max_val = fmaxf(thread_max_val, fabsf(x_norm));
    }

    float total_max_val = fnq_block_reduce_max(thread_max_val, s_scratch, tid, num_warps);
    if (tid == 0) {
        float amax = fmaxf(total_max_val, 1e-7f);
        float scale = amax / 127.0f;
        Out_Scale[row] = scale;
        s_inv_scale = 127.0f / amax;
    }
    __syncthreads();

    float inv_scale = s_inv_scale;
    int D_packed = D / 4;
    int32_t* row_out = Out_Packed + row * D_packed;

    for (int k = tid; k < D_packed; k += blockDim.x) {
        int base = k * 4;
        float v0 = s_norm[base + 0] * inv_scale;
        float v1 = s_norm[base + 1] * inv_scale;
        float v2 = s_norm[base + 2] * inv_scale;
        float v3 = s_norm[base + 3] * inv_scale;

        int8_t q0 = (int8_t)fminf(fmaxf(roundf(v0), -128.0f), 127.0f);
        int8_t q1 = (int8_t)fminf(fmaxf(roundf(v1), -128.0f), 127.0f);
        int8_t q2 = (int8_t)fminf(fmaxf(roundf(v2), -128.0f), 127.0f);
        int8_t q3 = (int8_t)fminf(fmaxf(roundf(v3), -128.0f), 127.0f);

        uint8_t u0 = (uint8_t)q0;
        uint8_t u1 = (uint8_t)q1;
        uint8_t u2 = (uint8_t)q2;
        uint8_t u3 = (uint8_t)q3;

        row_out[k] = (int32_t)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
    }
}

void launch_fused_rms_norm_quant_fp32(
    const float* X, const float* Weight, int32_t* Out_Packed, float* Out_Scale,
    int M, int D, float eps, cudaStream_t stream
) {
    int block_size = 256;
    if (D > 1024) block_size = 512;
    size_t shared_mem = D * sizeof(float);
    fused_rms_norm_quant_pack_device_kernel<float><<<M, block_size, shared_mem, stream>>>(
        X, Weight, Out_Packed, Out_Scale, D, eps
    );
}

void launch_fused_rms_norm_quant_fp16(
    const half* X, const half* Weight, int32_t* Out_Packed, float* Out_Scale,
    int M, int D, float eps, cudaStream_t stream
) {
    int block_size = 256;
    if (D > 1024) block_size = 512;
    size_t shared_mem = D * sizeof(float);
    fused_rms_norm_quant_pack_device_kernel<half><<<M, block_size, shared_mem, stream>>>(
        X, Weight, Out_Packed, Out_Scale, D, eps
    );
}

// =============================================================================
// Standalone Ultra-Fast RMSNorm Kernel (Eliminates 8 PyTorch Sub-Kernels)
// =============================================================================
template<typename T>
__global__ void fast_rms_norm_device_kernel(
    const T* __restrict__ X,
    const T* __restrict__ Weight,
    T* __restrict__ Out,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x / WARP_SIZE;

    __shared__ float s_scratch[32];
    __shared__ float s_r_rms;

    const T* row_x = X + row * D;
    T* row_out = Out + row * D;

    float thread_sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float xi = to_float_val(row_x[i]);
        thread_sum_sq += xi * xi;
    }

    float total_sum_sq = fnq_block_reduce_sum(thread_sum_sq, s_scratch, tid, num_warps);
    if (tid == 0) {
        float mean_sq = total_sum_sq / (float)D;
        s_r_rms = rsqrtf(mean_sq + eps);
    }
    __syncthreads();

    float r_rms = s_r_rms;
    for (int i = tid; i < D; i += blockDim.x) {
        float xi = to_float_val(row_x[i]);
        float wi = to_float_val(Weight[i]);
        float val = xi * r_rms * wi;
        if constexpr (std::is_same_v<T, half>) {
            row_out[i] = __float2half(val);
        } else {
            row_out[i] = val;
        }
    }
}

void launch_fast_rms_norm_fp16(
    const half* X, const half* Weight, half* Out,
    int M, int D, float eps, cudaStream_t stream
) {
    int block_size = 256;
    if (D > 1024) block_size = 512;
    fast_rms_norm_device_kernel<half><<<M, block_size, 0, stream>>>(X, Weight, Out, D, eps);
}

void launch_fast_rms_norm_fp32(
    const float* X, const float* Weight, float* Out,
    int M, int D, float eps, cudaStream_t stream
) {
    int block_size = 256;
    if (D > 1024) block_size = 512;
    fast_rms_norm_device_kernel<float><<<M, block_size, 0, stream>>>(X, Weight, Out, D, eps);
}

// =============================================================================
// Fused Macro-Kernel: SwiGLU + Dynamic INT8 Quantizer + DP4A Bitpacker
// =============================================================================
__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

template<typename T>
__global__ void fused_swiglu_quant_pack_device_kernel(
    const T* __restrict__ Gate,
    const T* __restrict__ Up,
    int32_t* __restrict__ Out_Packed,
    float* __restrict__ Out_Scale,
    int D
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x / WARP_SIZE;

    __shared__ float s_scratch[32];
    __shared__ float s_inv_scale;
    extern __shared__ float s_swiglu[];

    const T* row_g = Gate + row * D;
    const T* row_u = Up + row * D;

    float thread_max_val = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float g = to_float_val(row_g[i]);
        float u = to_float_val(row_u[i]);
        float val = fast_silu(g) * u;
        s_swiglu[i] = val;
        thread_max_val = fmaxf(thread_max_val, fabsf(val));
    }

    float total_max_val = fnq_block_reduce_max(thread_max_val, s_scratch, tid, num_warps);
    if (tid == 0) {
        float amax = fmaxf(total_max_val, 1e-7f);
        float scale = amax / 127.0f;
        Out_Scale[row] = scale;
        s_inv_scale = 127.0f / amax;
    }
    __syncthreads();

    float inv_scale = s_inv_scale;
    int D_packed = D / 4;
    int32_t* row_out = Out_Packed + row * D_packed;

    for (int k = tid; k < D_packed; k += blockDim.x) {
        int base = k * 4;
        float v0 = s_swiglu[base + 0] * inv_scale;
        float v1 = s_swiglu[base + 1] * inv_scale;
        float v2 = s_swiglu[base + 2] * inv_scale;
        float v3 = s_swiglu[base + 3] * inv_scale;

        int8_t q0 = (int8_t)fminf(fmaxf(roundf(v0), -128.0f), 127.0f);
        int8_t q1 = (int8_t)fminf(fmaxf(roundf(v1), -128.0f), 127.0f);
        int8_t q2 = (int8_t)fminf(fmaxf(roundf(v2), -128.0f), 127.0f);
        int8_t q3 = (int8_t)fminf(fmaxf(roundf(v3), -128.0f), 127.0f);

        uint8_t u0 = (uint8_t)q0;
        uint8_t u1 = (uint8_t)q1;
        uint8_t u2 = (uint8_t)q2;
        uint8_t u3 = (uint8_t)q3;

        row_out[k] = (int32_t)(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
    }
}

void launch_fused_swiglu_quant_fp16(
    const half* Gate, const half* Up, int32_t* Out_Packed, float* Out_Scale,
    int M, int D, cudaStream_t stream
) {
    int block_size = 512;
    size_t shared_mem = D * sizeof(float);
    fused_swiglu_quant_pack_device_kernel<half><<<M, block_size, shared_mem, stream>>>(
        Gate, Up, Out_Packed, Out_Scale, D
    );
}

void launch_fused_swiglu_quant_fp32(
    const float* Gate, const float* Up, int32_t* Out_Packed, float* Out_Scale,
    int M, int D, cudaStream_t stream
) {
    int block_size = 512;
    size_t shared_mem = D * sizeof(float);
    fused_swiglu_quant_pack_device_kernel<float><<<M, block_size, shared_mem, stream>>>(
        Gate, Up, Out_Packed, Out_Scale, D
    );
}

// =============================================================================
// M=1 Decode-Specialized GQA Attention Kernel
// =============================================================================
template<bool USE_PTR>
__global__ void carthage_decode_attn_gqa_device_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ Out,
    int T_curr_scalar,
    const int64_t* __restrict__ T_curr_ptr,
    int T_max,
    int H,
    int KV_H,
    int D,
    float scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x;
    int gqa_ratio = H / KV_H;
    int kv_h = h / gqa_ratio;

    int T_curr = USE_PTR ? ((int)(*T_curr_ptr) + 1) : T_curr_scalar;

    float q_val = __half2float(Q[(b * H + h) * D + i]) * scale;

    float m_prev = -1e20f;
    float l_prev = 0.0f;
    float o_val = 0.0f;

    const half* k_head = K + ((b * KV_H + kv_h) * T_max) * D;
    const half* v_head = V + ((b * KV_H + kv_h) * T_max) * D;

    __shared__ float s_warp[32];  // one slot per warp: blockDim.x == D (multiple of 32, <= 1024)

    for (int t = 0; t < T_curr; ++t) {
        float k_val = __half2float(k_head[t * D + i]);
        float prod = q_val * k_val;

        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            prod += __shfl_down_sync(0xffffffff, prod, offset);
        }

        int lane = i % WARP_SIZE;
        int wid = i / WARP_SIZE;
        if (lane == 0) s_warp[wid] = prod;
        __syncthreads();

        float score = 0.0f;
        for (int w = 0; w < (D + WARP_SIZE - 1) / WARP_SIZE; ++w) score += s_warp[w];
        __syncthreads();

        float m_new = fmaxf(m_prev, score);
        float alpha = __expf(m_prev - m_new);
        float p = __expf(score - m_new);
        float l_new = l_prev * alpha + p;

        float v_val = __half2float(v_head[t * D + i]);
        o_val = o_val * alpha + p * v_val;

        m_prev = m_new;
        l_prev = l_new;
    }

    float inv_l = 1.0f / fmaxf(l_prev, 1e-7f);
    Out[(b * H + h) * D + i] = __float2half(o_val * inv_l);
}

void launch_carthage_decode_attn(
    const half* Q, const half* K, const half* V, half* Out,
    int B, int H, int KV_H, int T_curr, int T_max, int D, float scale,
    cudaStream_t stream
) {
    dim3 grid(H, B, 1);
    dim3 block(D, 1, 1);
    carthage_decode_attn_gqa_device_kernel<false><<<grid, block, 0, stream>>>(
        Q, K, V, Out, T_curr, nullptr, T_max, H, KV_H, D, scale
    );
}

void launch_carthage_decode_attn_gpu_pos(
    const half* Q, const half* K, const half* V, half* Out,
    int B, int H, int KV_H, const int64_t* T_curr_ptr, int T_max, int D, float scale,
    cudaStream_t stream
) {
    dim3 grid(H, B, 1);
    dim3 block(D, 1, 1);
    carthage_decode_attn_gqa_device_kernel<true><<<grid, block, 0, stream>>>(
        Q, K, V, Out, 0, T_curr_ptr, T_max, H, KV_H, D, scale
    );
}

// =============================================================================
// INT4 Quantized KV-Cache Decode GQA Attention Kernel
// Slashes KV-cache bandwidth by 4x (16-bit -> 4-bit) to prevent L2 thrashing
// =============================================================================
template<bool USE_PTR>
__global__ void carthage_decode_attn_int4_kv_device_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ K_packed,
    const half* __restrict__ K_scale,
    const uint8_t* __restrict__ V_packed,
    const half* __restrict__ V_scale,
    half* __restrict__ Out,
    int T_curr_scalar,
    const int64_t* __restrict__ T_curr_ptr,
    int T_max, int H, int KV_H, int D, float scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x;
    int gqa_ratio = H / KV_H;
    int kv_h = h / gqa_ratio;

    int T_curr = USE_PTR ? ((int)(*T_curr_ptr) + 1) : T_curr_scalar;

    float q_val = __half2float(Q[(b * H + h) * D + i]) * scale;

    float m_prev = -1e20f;
    float l_prev = 0.0f;
    float o_val = 0.0f;

    int d_half = D / 2;
    const uint8_t* k_head = K_packed + ((b * KV_H + kv_h) * T_max) * d_half;
    const half* k_s = K_scale + (b * KV_H + kv_h) * T_max;
    const uint8_t* v_head = V_packed + ((b * KV_H + kv_h) * T_max) * d_half;
    const half* v_s = V_scale + (b * KV_H + kv_h) * T_max;

    __shared__ float s_warp[32];  // one slot per warp: blockDim.x == D (multiple of 32, <= 1024)

    for (int t = 0; t < T_curr; ++t) {
        uint8_t k_byte = k_head[t * d_half + (i / 2)];
        int8_t k_nibble = (i % 2 == 0) ? extract_s4(k_byte, 0) : extract_s4(k_byte, 4);
        float k_val = (float)k_nibble * __half2float(k_s[t]);
        float prod = q_val * k_val;

        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            prod += __shfl_down_sync(0xffffffff, prod, offset);
        }

        int lane = i % WARP_SIZE;
        int wid = i / WARP_SIZE;
        if (lane == 0) s_warp[wid] = prod;
        __syncthreads();

        float score = 0.0f;
        for (int w = 0; w < (D + WARP_SIZE - 1) / WARP_SIZE; ++w) score += s_warp[w];
        __syncthreads();

        float m_new = fmaxf(m_prev, score);
        float alpha = __expf(m_prev - m_new);
        float p = __expf(score - m_new);
        float l_new = l_prev * alpha + p;

        uint8_t v_byte = v_head[t * d_half + (i / 2)];
        int8_t v_nibble = (i % 2 == 0) ? extract_s4(v_byte, 0) : extract_s4(v_byte, 4);
        float v_val = (float)v_nibble * __half2float(v_s[t]);
        o_val = o_val * alpha + p * v_val;

        m_prev = m_new;
        l_prev = l_new;
    }

    float inv_l = 1.0f / fmaxf(l_prev, 1e-7f);
    Out[(b * H + h) * D + i] = __float2half(o_val * inv_l);
}

void launch_carthage_decode_attn_int4_kv(
    const half* Q, const uint8_t* K_packed, const half* K_scale,
    const uint8_t* V_packed, const half* V_scale, half* Out,
    int B, int H, int KV_H, int T_curr, int T_max, int D, float scale,
    cudaStream_t stream
) {
    dim3 grid(H, B, 1);
    dim3 block(D, 1, 1);
    carthage_decode_attn_int4_kv_device_kernel<false><<<grid, block, 0, stream>>>(
        Q, K_packed, K_scale, V_packed, V_scale, Out, T_curr, nullptr, T_max, H, KV_H, D, scale
    );
}

void launch_carthage_decode_attn_int4_kv_gpu_pos(
    const half* Q, const uint8_t* K_packed, const half* K_scale,
    const uint8_t* V_packed, const half* V_scale, half* Out,
    int B, int H, int KV_H, const int64_t* T_curr_ptr, int T_max, int D, float scale,
    cudaStream_t stream
) {
    dim3 grid(H, B, 1);
    dim3 block(D, 1, 1);
    carthage_decode_attn_int4_kv_device_kernel<true><<<grid, block, 0, stream>>>(
        Q, K_packed, K_scale, V_packed, V_scale, Out, 0, T_curr_ptr, T_max, H, KV_H, D, scale
    );
}


// =============================================================================
// Asymmetric Cold Expert INT2 -> W4 Decompression Kernel
// Expands packed INT2 (16 weights/uint32) to packed INT4 (8 weights/uint32)
// at >100 GB/s bandwidth on Turing SM 7.5
// =============================================================================
__global__ void decompress_int2_to_w4_kernel(
    const uint32_t* __restrict__ in_int2,
    uint32_t* __restrict__ out_w4,
    int num_int2_words
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_int2_words) return;

    uint32_t w2 = in_int2[idx];

    // Unpack low 8 weights (bits 0..15) into out0
    uint32_t out0 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t s2;
        asm("bfe.s32 %0, %1, %2, 2;" : "=r"(s2) : "r"(w2), "r"(i * 2));
        uint32_t nibble = (uint32_t)(s2 & 0x0F);
        out0 |= (nibble << (i * 4));
    }

    // Unpack high 8 weights (bits 16..31) into out1
    uint32_t out1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t s2;
        asm("bfe.s32 %0, %1, %2, 2;" : "=r"(s2) : "r"(w2), "r"(16 + i * 2));
        uint32_t nibble = (uint32_t)(s2 & 0x0F);
        out1 |= (nibble << (i * 4));
    }

    out_w4[idx * 2]     = out0;
    out_w4[idx * 2 + 1] = out1;
}

void launch_decompress_int2_to_w4(
    const uint32_t* in_int2,
    uint32_t* out_w4,
    int num_int2_words,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_int2_words + threads - 1) / threads;
    decompress_int2_to_w4_kernel<<<blocks, threads, 0, stream>>>(in_int2, out_w4, num_int2_words);
}

// =============================================================================
// Universal INT4 Embedding Lookup Kernel (Dequant on-the-fly)
// Packed INT4 table [V, D / 2] + per-channel float16 scale [D]
// Drops embedding VRAM footprint from 272 MB -> 68 MB (4x compression)
// =============================================================================
__global__ void dequant_embed_int4_kernel(
    const uint8_t* __restrict__ packed_table,
    const half* __restrict__ scale,
    const int64_t* __restrict__ token_ids,
    half* __restrict__ out,
    int N, int D
) {
    int token_idx = blockIdx.x;
    if (token_idx >= N) return;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;

    int64_t tid = token_ids[token_idx];
    int byte_idx = d / 2;
    uint8_t byte_val = packed_table[tid * (D / 2) + byte_idx];
    int8_t nibble = (d % 2 == 0) ? extract_s4(byte_val, 0) : extract_s4(byte_val, 4);

    float s = __half2float(scale[d]);
    float val = (float)nibble * s;
    out[token_idx * D + d] = __float2half(val);
}

void launch_dequant_embed_int4(
    const uint8_t* packed_table,
    const half* scale,
    const int64_t* token_ids,
    half* out,
    int N, int D,
    cudaStream_t stream
) {
    int threads = 128;
    int blocks_d = (D + threads - 1) / threads;
    dim3 grid(N, blocks_d, 1);
    dim3 block(threads, 1, 1);
    dequant_embed_int4_kernel<<<grid, block, 0, stream>>>(packed_table, scale, token_ids, out, N, D);
}

// =============================================================================
// Model-Agnostic Paged INT4 KV-Cache Decode GQA Attention Kernel
// Reads K and V from physical page pool [Total_Blocks, PAGE_SIZE, KV_H, D / 2]
// using block table [B, Max_Blocks]
// =============================================================================
template<bool USE_PTR>
__global__ void carthage_decode_paged_attn_int4_kv_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ K_pool,
    const half* __restrict__ K_scale_pool,
    const uint8_t* __restrict__ V_pool,
    const half* __restrict__ V_scale_pool,
    const int32_t* __restrict__ block_table,
    half* __restrict__ Out,
    int T_curr_scalar,
    const int64_t* __restrict__ T_curr_ptr,
    int max_blocks, int page_size, int H, int KV_H, int D, float scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x;
    int gqa_ratio = H / KV_H;
    int kv_h = h / gqa_ratio;

    int T_curr = USE_PTR ? ((int)(*T_curr_ptr) + 1) : T_curr_scalar;

    float q_val = __half2float(Q[(b * H + h) * D + i]) * scale;

    float m_prev = -1e20f;
    float l_prev = 0.0f;
    float o_val = 0.0f;

    int d_half = D / 2;
    __shared__ float s_warp[32];  // one slot per warp: blockDim.x == D (multiple of 32, <= 1024)

    const int32_t* b_row = block_table + b * max_blocks;

    for (int t = 0; t < T_curr; ++t) {
        int logical_block = t / page_size;
        int block_offset = t % page_size;
        int physical_block = b_row[logical_block];

        int token_slot_idx = (physical_block * page_size + block_offset) * KV_H + kv_h;
        const uint8_t* k_slot = K_pool + token_slot_idx * d_half;
        const uint8_t* v_slot = V_pool + token_slot_idx * d_half;
        half k_scale_val = K_scale_pool[token_slot_idx];
        half v_scale_val = V_scale_pool[token_slot_idx];

        uint8_t k_byte = k_slot[i / 2];
        int8_t k_nibble = (i % 2 == 0) ? extract_s4(k_byte, 0) : extract_s4(k_byte, 4);
        float k_val = (float)k_nibble * __half2float(k_scale_val);
        float prod = q_val * k_val;

        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            prod += __shfl_down_sync(0xffffffff, prod, offset);
        }

        int lane = i % WARP_SIZE;
        int wid = i / WARP_SIZE;
        if (lane == 0) s_warp[wid] = prod;
        __syncthreads();

        float score = 0.0f;
        for (int w = 0; w < (D + WARP_SIZE - 1) / WARP_SIZE; ++w) score += s_warp[w];
        __syncthreads();

        float m_new = fmaxf(m_prev, score);
        float alpha = __expf(m_prev - m_new);
        float p = __expf(score - m_new);
        float l_new = l_prev * alpha + p;

        uint8_t v_byte = v_slot[i / 2];
        int8_t v_nibble = (i % 2 == 0) ? extract_s4(v_byte, 0) : extract_s4(v_byte, 4);
        float v_val = (float)v_nibble * __half2float(v_scale_val);
        o_val = o_val * alpha + p * v_val;

        m_prev = m_new;
        l_prev = l_new;
    }

    float inv_l = 1.0f / fmaxf(l_prev, 1e-7f);
    Out[(b * H + h) * D + i] = __float2half(o_val * inv_l);
}

void launch_carthage_decode_paged_attn_int4_kv(
    const half* Q, const uint8_t* K_pool, const half* K_scale_pool,
    const uint8_t* V_pool, const half* V_scale_pool, const int32_t* block_table,
    half* Out, int B, int H, int KV_H, int T_curr, int max_blocks, int page_size, int D, float scale,
    cudaStream_t stream
) {
    dim3 grid(H, B, 1);
    dim3 block(D, 1, 1);
    carthage_decode_paged_attn_int4_kv_kernel<false><<<grid, block, 0, stream>>>(
        Q, K_pool, K_scale_pool, V_pool, V_scale_pool, block_table,
        Out, T_curr, nullptr, max_blocks, page_size, H, KV_H, D, scale
    );
}

void launch_carthage_decode_paged_attn_int4_kv_gpu_pos(
    const half* Q, const uint8_t* K_pool, const half* K_scale_pool,
    const uint8_t* V_pool, const half* V_scale_pool, const int32_t* block_table,
    half* Out, int B, int H, int KV_H, const int64_t* T_curr_ptr, int max_blocks, int page_size, int D, float scale,
    cudaStream_t stream
) {
    dim3 grid(H, B, 1);
    dim3 block(D, 1, 1);
    carthage_decode_paged_attn_int4_kv_kernel<true><<<grid, block, 0, stream>>>(
        Q, K_pool, K_scale_pool, V_pool, V_scale_pool, block_table,
        Out, 0, T_curr_ptr, max_blocks, page_size, H, KV_H, D, scale
    );
}







