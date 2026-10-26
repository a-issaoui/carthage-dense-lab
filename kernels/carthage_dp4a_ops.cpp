#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Forward declarations for INT8
void launch_dp4a_gemv_coalesced(const int32_t* A, const int32_t* B, float* C, int N, int K_packed, float alpha, cudaStream_t stream);
void launch_dp4a_gemv_coalesced_gpu_scale(const int32_t* A, const int32_t* B, float* C, int N, int K_packed, const float* alpha_ptr, cudaStream_t stream);
void launch_dp4a_tiled_gemm(const int32_t* A, const int32_t* B, float* C, int M, int N, int K_packed, float alpha, cudaStream_t stream);
void launch_dp4a_tiled_gemm_gpu_scale(const int32_t* A, const int32_t* B, float* C, int M, int N, int K_packed, const float* alpha_ptr, cudaStream_t stream);

// Forward declarations for W4A8
void launch_dp4a_w4a8_gemv(const int32_t* A, const uint32_t* B, float* C, int N, int K_packed_w4, float alpha, cudaStream_t stream);
void launch_dp4a_w4a8_gemv_gpu_scale(const int32_t* A, const uint32_t* B, float* C, int N, int K_packed_w4, const float* alpha_ptr, cudaStream_t stream);
void launch_dp4a_w4a8_tiled(const int32_t* A, const uint32_t* B, float* C, int M, int N, int K_packed_w4, float alpha, cudaStream_t stream);
void launch_dp4a_w4a8_tiled_gpu_scale(const int32_t* A, const uint32_t* B, float* C, int M, int N, int K_packed_w4, const float* alpha_ptr, cudaStream_t stream);

// Forward declarations for W2A8 (Fused Prologue Zero-Staging Buffer)
void launch_dp4a_w2a8_gemv(const int32_t* A, const uint32_t* B, float* C, int N, int K_packed_w2, float alpha, cudaStream_t stream);
void launch_dp4a_w2a8_gemv_gpu_scale(const int32_t* A, const uint32_t* B, float* C, int N, int K_packed_w2, const float* alpha_ptr, cudaStream_t stream);
void launch_dp4a_w2a8_batched(const int32_t* A, const uint32_t* B, float* C, int M, int N, int K_packed_w2, float alpha, cudaStream_t stream);
void launch_dp4a_w2a8_batched_gpu_scale(const int32_t* A, const uint32_t* B, float* C, int M, int N, int K_packed_w2, const float* alpha_ptr, cudaStream_t stream);

// Forward declarations for Fused RMSNorm + Quant
void launch_fused_rms_norm_quant_fp32(const float* X, const float* Weight, int32_t* Out_Packed, float* Out_Scale, int M, int D, float eps, cudaStream_t stream);
void launch_fused_rms_norm_quant_fp16(const half* X, const half* Weight, int32_t* Out_Packed, float* Out_Scale, int M, int D, float eps, cudaStream_t stream);
void launch_fast_rms_norm_fp16(const half* X, const half* Weight, half* Out, int M, int D, float eps, cudaStream_t stream);
void launch_fast_rms_norm_fp32(const float* X, const float* Weight, float* Out, int M, int D, float eps, cudaStream_t stream);

// Forward declarations for Fused SwiGLU + Quant
void launch_fused_swiglu_quant_fp16(const half* Gate, const half* Up, int32_t* Out_Packed, float* Out_Scale, int M, int D, cudaStream_t stream);
void launch_fused_swiglu_quant_fp32(const float* Gate, const float* Up, int32_t* Out_Packed, float* Out_Scale, int M, int D, cudaStream_t stream);

// Forward declarations for Decode Attention
void launch_carthage_decode_attn(const half* Q, const half* K, const half* V, half* Out, int B, int H, int KV_H, int T_curr, int T_max, int D, float scale, cudaStream_t stream);
void launch_carthage_decode_attn_gpu_pos(const half* Q, const half* K, const half* V, half* Out, int B, int H, int KV_H, const int64_t* T_curr_ptr, int T_max, int D, float scale, cudaStream_t stream);
void launch_carthage_decode_attn_int4_kv(const half* Q, const uint8_t* K_packed, const half* K_scale, const uint8_t* V_packed, const half* V_scale, half* Out, int B, int H, int KV_H, int T_curr, int T_max, int D, float scale, cudaStream_t stream);
void launch_carthage_decode_attn_int4_kv_gpu_pos(const half* Q, const uint8_t* K_packed, const half* K_scale, const uint8_t* V_packed, const half* V_scale, half* Out, int B, int H, int KV_H, const int64_t* T_curr_ptr, int T_max, int D, float scale, cudaStream_t stream);
void launch_carthage_decode_paged_attn_int4_kv(const half* Q, const uint8_t* K_pool, const half* K_scale_pool, const uint8_t* V_pool, const half* V_scale_pool, const int32_t* block_table, half* Out, int B, int H, int KV_H, int T_curr, int max_blocks, int page_size, int D, float scale, cudaStream_t stream);
void launch_carthage_decode_paged_attn_int4_kv_gpu_pos(const half* Q, const uint8_t* K_pool, const half* K_scale_pool, const uint8_t* V_pool, const half* V_scale_pool, const int32_t* block_table, half* Out, int B, int H, int KV_H, const int64_t* T_curr_ptr, int max_blocks, int page_size, int D, float scale, cudaStream_t stream);

// Forward declaration for Universal INT4 Embedding Lookup
void launch_dequant_embed_int4(const uint8_t* packed_table, const half* scale, const int64_t* token_ids, half* out, int N, int D, cudaStream_t stream);

// Forward declaration for Asymmetric INT2 -> W4 Decompression
void launch_decompress_int2_to_w4(const uint32_t* in_int2, uint32_t* out_w4, int num_int2_words, cudaStream_t stream);

// Validates packed operands: A [M, K/4] int32 activations, B [K/words_per_a_word..., N] int32 weights,
// where one int32 of B covers `k_per_word` values of K (INT8: 4, W4: 8, W2: 16).
static void check_linear(const torch::Tensor& A, const torch::Tensor& B, int k_per_word, int max_m = -1) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Tensors must be CUDA");
    TORCH_CHECK(A.device() == B.device(), "A and B must be on the same device");
    TORCH_CHECK(A.scalar_type() == torch::kInt32 && B.scalar_type() == torch::kInt32, "A and B must be int32 (packed)");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A must be [M, K/4] and B must be [K/k_per_word, N]");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A and B must be contiguous");
    TORCH_CHECK(A.size(1) * 4 == B.size(0) * k_per_word, "K mismatch: A covers ", A.size(1) * 4, " values, B covers ",
                B.size(0) * k_per_word);
    TORCH_CHECK(max_m < 0 || A.size(0) <= max_m, "this kernel supports at most ", max_m, " rows, got ", A.size(0));
}

static void check_alpha(const torch::Tensor& alpha) {
    TORCH_CHECK(alpha.is_cuda() && alpha.scalar_type() == torch::kFloat32 && alpha.numel() >= 1,
                "alpha must be a CUDA float32 tensor");
}

// Red-team 15.3-15.5: every operand a kernel dereferences is a contiguous CUDA tensor of the expected dtype on the
// device of `ref` (the launchers only receive pointers and the dimensions derived from Q / K).
static void check_operand(const torch::Tensor& t, const torch::Tensor& ref, c10::ScalarType dt, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == ref.device(), name, " must be a CUDA tensor on ", ref.device());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == dt, name, " has wrong dtype");
}

// Q [B, H, 1, D] fp16, D a multiple of 32 <= 1024 (one thread per element); KV_H must divide H
static void check_decode_q(const torch::Tensor& Q, int64_t KV_H) {
    check_operand(Q, Q, torch::kHalf, "Q");
    TORCH_CHECK(Q.dim() == 4 && Q.size(2) == 1, "Q must be [B, H, 1, D]");
    TORCH_CHECK(Q.size(3) % 32 == 0 && Q.size(3) <= 1024, "head_dim must be a multiple of 32 and <= 1024, got ", Q.size(3));
    TORCH_CHECK(KV_H > 0 && Q.size(1) % KV_H == 0, "num_heads ", Q.size(1), " must be a multiple of kv_heads ", KV_H);
}

// K/V [B, KV_H, T_max, D] fp16 (or uint8 [.., D / 2] packed INT4, with fp16 scales [B, KV_H, T_max])
static void check_decode_kv(const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V, bool int4) {
    TORCH_CHECK(Q.dim() == 4, "Q must be [B, H, 1, D]");
    check_operand(K, Q, int4 ? torch::kUInt8 : torch::kHalf, "K");
    check_operand(V, Q, int4 ? torch::kUInt8 : torch::kHalf, "V");
    TORCH_CHECK(K.dim() == 4 && V.sizes() == K.sizes() && K.size(0) == Q.size(0) &&
                K.size(3) == (int4 ? Q.size(3) / 2 : Q.size(3)), "K/V must be [B, KV_H, T_max, D", int4 ? "/2]" : "]");
    check_decode_q(Q, K.size(1));
}

// Red-team 15.4: paged pools [blocks, page_size, KV_H, D / 2] uint8 with one fp16 scale per (block, slot, head),
// block_table [B, max_blocks] int32 (its entries are device-side and not range-checked)
static void check_paged(const torch::Tensor& Q, const torch::Tensor& K_pool, const torch::Tensor& K_scale_pool,
                        const torch::Tensor& V_pool, const torch::Tensor& V_scale_pool, const torch::Tensor& block_table,
                        int64_t page_size, int64_t KV_H) {
    check_decode_q(Q, KV_H);
    check_operand(K_pool, Q, torch::kUInt8, "K_pool");
    check_operand(V_pool, Q, torch::kUInt8, "V_pool");
    check_operand(K_scale_pool, Q, torch::kHalf, "K_scale_pool");
    check_operand(V_scale_pool, Q, torch::kHalf, "V_scale_pool");
    check_operand(block_table, Q, torch::kInt32, "block_table");
    TORCH_CHECK(page_size > 0, "page_size must be positive");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == Q.size(0), "block_table must be [B, max_blocks]");
    TORCH_CHECK(V_pool.sizes() == K_pool.sizes() && V_scale_pool.sizes() == K_scale_pool.sizes() &&
                K_pool.numel() == K_scale_pool.numel() * (Q.size(3) / 2) &&
                K_scale_pool.numel() % (page_size * KV_H) == 0,
                "pools must be [blocks, page_size, KV_H, D / 2] with one scale per (block, slot, head)");
}

// INT8 Python Wrappers
torch::Tensor dp4a_linear_forward(torch::Tensor A, torch::Tensor B, float alpha) {
    check_linear(A, B, 4);
    int M = A.size(0), K_packed = A.size(1), N = B.size(1);
    auto C = torch::empty({M, N}, torch::dtype(torch::kFloat32).device(A.device()));
    const c10::cuda::CUDAGuard guard(A.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (M == 1) {
        launch_dp4a_gemv_coalesced(A.data_ptr<int32_t>(), B.data_ptr<int32_t>(), C.data_ptr<float>(), N, K_packed, alpha, stream);
    } else {
        launch_dp4a_tiled_gemm(A.data_ptr<int32_t>(), B.data_ptr<int32_t>(), C.data_ptr<float>(), M, N, K_packed, alpha, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor dp4a_linear_gpu_scale(torch::Tensor A, torch::Tensor B, torch::Tensor alpha_tensor) {
    check_linear(A, B, 4);
    check_alpha(alpha_tensor);
    int M = A.size(0), K_packed = A.size(1), N = B.size(1);
    auto C = torch::empty({M, N}, torch::dtype(torch::kFloat32).device(A.device()));
    const c10::cuda::CUDAGuard guard(A.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float* alpha_ptr = alpha_tensor.data_ptr<float>();

    if (M == 1) {
        launch_dp4a_gemv_coalesced_gpu_scale(A.data_ptr<int32_t>(), B.data_ptr<int32_t>(), C.data_ptr<float>(), N, K_packed, alpha_ptr, stream);
    } else {
        launch_dp4a_tiled_gemm_gpu_scale(A.data_ptr<int32_t>(), B.data_ptr<int32_t>(), C.data_ptr<float>(), M, N, K_packed, alpha_ptr, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

// W4A8 Python Wrappers
// B_w4 is [K // 8, N] int32 (8 int4 weights per int32)
torch::Tensor dp4a_w4a8_linear_forward(torch::Tensor A, torch::Tensor B_w4, float alpha) {
    check_linear(A, B_w4, 8);
    int M = A.size(0);
    int K_packed_w4 = B_w4.size(0);
    int N = B_w4.size(1);
    auto C = torch::empty({M, N}, torch::dtype(torch::kFloat32).device(A.device()));
    const c10::cuda::CUDAGuard guard(A.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const uint32_t* b_ptr = reinterpret_cast<const uint32_t*>(B_w4.data_ptr<int32_t>());

    if (M == 1) {
        launch_dp4a_w4a8_gemv(A.data_ptr<int32_t>(), b_ptr, C.data_ptr<float>(), N, K_packed_w4, alpha, stream);
    } else {
        launch_dp4a_w4a8_tiled(A.data_ptr<int32_t>(), b_ptr, C.data_ptr<float>(), M, N, K_packed_w4, alpha, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor dp4a_w4a8_linear_gpu_scale(torch::Tensor A, torch::Tensor B_w4, torch::Tensor alpha_tensor) {
    check_linear(A, B_w4, 8);
    check_alpha(alpha_tensor);
    int M = A.size(0);
    int K_packed_w4 = B_w4.size(0);
    int N = B_w4.size(1);
    auto C = torch::empty({M, N}, torch::dtype(torch::kFloat32).device(A.device()));
    const c10::cuda::CUDAGuard guard(A.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float* alpha_ptr = alpha_tensor.data_ptr<float>();
    const uint32_t* b_ptr = reinterpret_cast<const uint32_t*>(B_w4.data_ptr<int32_t>());

    if (M == 1) {
        launch_dp4a_w4a8_gemv_gpu_scale(A.data_ptr<int32_t>(), b_ptr, C.data_ptr<float>(), N, K_packed_w4, alpha_ptr, stream);
    } else {
        launch_dp4a_w4a8_tiled_gpu_scale(A.data_ptr<int32_t>(), b_ptr, C.data_ptr<float>(), M, N, K_packed_w4, alpha_ptr, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

// W2A8 Python Wrappers (Fused Prologue Zero Staging Buffer)
// B_w2 is [K // 16, N] int32 (16 int2 weights per int32)
torch::Tensor dp4a_w2a8_linear_forward(torch::Tensor A, torch::Tensor B_w2, float alpha) {
    check_linear(A, B_w2, 16, 16);  // batched W2 kernel keeps a 16-entry per-thread accumulator
    int M = A.size(0);
    int K_packed_w2 = B_w2.size(0);
    int N = B_w2.size(1);
    auto C = torch::empty({M, N}, torch::dtype(torch::kFloat32).device(A.device()));
    const c10::cuda::CUDAGuard guard(A.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const uint32_t* b_ptr = reinterpret_cast<const uint32_t*>(B_w2.data_ptr<int32_t>());

    if (M == 1) {
        launch_dp4a_w2a8_gemv(A.data_ptr<int32_t>(), b_ptr, C.data_ptr<float>(), N, K_packed_w2, alpha, stream);
    } else {
        launch_dp4a_w2a8_batched(A.data_ptr<int32_t>(), b_ptr, C.data_ptr<float>(), M, N, K_packed_w2, alpha, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor dp4a_w2a8_linear_gpu_scale(torch::Tensor A, torch::Tensor B_w2, torch::Tensor alpha_tensor) {
    check_linear(A, B_w2, 16, 16);
    check_alpha(alpha_tensor);
    int M = A.size(0);
    int K_packed_w2 = B_w2.size(0);
    int N = B_w2.size(1);
    auto C = torch::empty({M, N}, torch::dtype(torch::kFloat32).device(A.device()));
    const c10::cuda::CUDAGuard guard(A.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float* alpha_ptr = alpha_tensor.data_ptr<float>();
    const uint32_t* b_ptr = reinterpret_cast<const uint32_t*>(B_w2.data_ptr<int32_t>());

    if (M == 1) {
        launch_dp4a_w2a8_gemv_gpu_scale(A.data_ptr<int32_t>(), b_ptr, C.data_ptr<float>(), N, K_packed_w2, alpha_ptr, stream);
    } else {
        launch_dp4a_w2a8_batched_gpu_scale(A.data_ptr<int32_t>(), b_ptr, C.data_ptr<float>(), M, N, K_packed_w2, alpha_ptr, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}


// Fused RMSNorm + Dynamic Quantizer Wrapper
std::tuple<torch::Tensor, torch::Tensor> fused_rms_norm_quant(torch::Tensor X, torch::Tensor Weight, double eps) {
    TORCH_CHECK(X.is_cuda() && Weight.is_cuda(), "Tensors must be CUDA");
    TORCH_CHECK(X.dim() == 2, "X must be 2D [M, D]");
    int M = X.size(0);
    int D = X.size(1);
    TORCH_CHECK(Weight.size(0) == D, "Weight must match dimension D");
    TORCH_CHECK(D % 4 == 0, "D must be divisible by 4");
    TORCH_CHECK(D <= 12224, "D must be <= 12224 (kernel stages D floats in 48 KB of shared memory), got ", D);

    auto out_packed = torch::empty({M, D / 4}, torch::dtype(torch::kInt32).device(X.device()));
    auto out_scale = torch::empty({M, 1}, torch::dtype(torch::kFloat32).device(X.device()));
    const c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (X.scalar_type() == torch::kFloat32) {
        launch_fused_rms_norm_quant_fp32(
            X.data_ptr<float>(), Weight.data_ptr<float>(),
            out_packed.data_ptr<int32_t>(), out_scale.data_ptr<float>(),
            M, D, (float)eps, stream
        );
    } else if (X.scalar_type() == torch::kHalf) {
        launch_fused_rms_norm_quant_fp16(
            reinterpret_cast<const half*>(X.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(Weight.data_ptr<at::Half>()),
            out_packed.data_ptr<int32_t>(), out_scale.data_ptr<float>(),
            M, D, (float)eps, stream
        );
    } else {
        TORCH_CHECK(false, "X and Weight must be Float32 or Float16");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out_packed, out_scale);
}

// Standalone Fast RMSNorm Wrapper
torch::Tensor fast_rms_norm(torch::Tensor X, torch::Tensor Weight, double eps) {
    TORCH_CHECK(X.is_cuda() && Weight.is_cuda(), "Tensors must be CUDA");
    TORCH_CHECK(X.dim() >= 1 && Weight.dim() == 1 && Weight.numel() > 0 && X.size(-1) == Weight.size(0),
                "Weight must be [D] with D > 0 the last dimension of X");  // red-team 15.11: D == 0 divided by zero
    TORCH_CHECK(X.is_contiguous() && Weight.is_contiguous(), "X and Weight must be contiguous");
    auto orig_shape = X.sizes().vec();
    int D = Weight.size(0);
    int M = X.numel() / D;

    auto out = torch::empty(orig_shape, X.options());
    const c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (X.scalar_type() == torch::kFloat32) {
        launch_fast_rms_norm_fp32(
            X.data_ptr<float>(), Weight.data_ptr<float>(), out.data_ptr<float>(),
            M, D, (float)eps, stream
        );
    } else if (X.scalar_type() == torch::kHalf) {
        launch_fast_rms_norm_fp16(
            reinterpret_cast<const half*>(X.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(Weight.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            M, D, (float)eps, stream
        );
    } else {
        TORCH_CHECK(false, "X and Weight must be Float32 or Float16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Fused SwiGLU + Dynamic Quantizer Wrapper
std::tuple<torch::Tensor, torch::Tensor> fused_swiglu_quant(torch::Tensor Gate, torch::Tensor Up) {
    TORCH_CHECK(Gate.is_cuda() && Up.is_cuda(), "Tensors must be CUDA");
    TORCH_CHECK(Gate.dim() == 2 && Up.dim() == 2, "Tensors must be 2D [M, D]");
    int M = Gate.size(0);
    int D = Gate.size(1);
    TORCH_CHECK(Up.size(0) == M && Up.size(1) == D, "Up must match Gate shape");
    TORCH_CHECK(D % 4 == 0, "D must be divisible by 4");
    TORCH_CHECK(D <= 12224, "D must be <= 12224 (kernel stages D floats in 48 KB of shared memory), got ", D);

    auto out_packed = torch::empty({M, D / 4}, torch::dtype(torch::kInt32).device(Gate.device()));
    auto out_scale = torch::empty({M, 1}, torch::dtype(torch::kFloat32).device(Gate.device()));
    const c10::cuda::CUDAGuard guard(Gate.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (Gate.scalar_type() == torch::kFloat32) {
        launch_fused_swiglu_quant_fp32(
            Gate.data_ptr<float>(), Up.data_ptr<float>(),
            out_packed.data_ptr<int32_t>(), out_scale.data_ptr<float>(),
            M, D, stream
        );
    } else if (Gate.scalar_type() == torch::kHalf) {
        launch_fused_swiglu_quant_fp16(
            reinterpret_cast<const half*>(Gate.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(Up.data_ptr<at::Half>()),
            out_packed.data_ptr<int32_t>(), out_scale.data_ptr<float>(),
            M, D, stream
        );
    } else {
        TORCH_CHECK(false, "Gate and Up must be Float32 or Float16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out_packed, out_scale);
}

// Decode Attention GQA Wrapper
torch::Tensor decode_attention_gqa(torch::Tensor Q, torch::Tensor K, torch::Tensor V, int64_t T_curr, double scale) {
    check_decode_kv(Q, K, V, false);
    TORCH_CHECK(T_curr >= 0 && T_curr <= K.size(2), "T_curr ", T_curr, " outside [0, T_max = ", K.size(2), "]");
    int B = Q.size(0);
    int H = Q.size(1);
    int D = Q.size(3);
    int KV_H = K.size(1);
    int T_max = K.size(2);

    auto out = torch::empty({B, H, 1, D}, Q.options());
    const c10::cuda::CUDAGuard guard(Q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    launch_carthage_decode_attn(
        reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(K.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(V.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        B, H, KV_H, (int)T_curr, T_max, D, (float)scale, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor decode_attention_gqa_gpu_pos(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor cache_position, double scale) {
    check_decode_kv(Q, K, V, false);
    check_operand(cache_position, Q, torch::kInt64, "cache_position");  // its value is device-side: not range-checked
    TORCH_CHECK(cache_position.numel() >= 1, "cache_position must hold the current position");
    int B = Q.size(0);
    int H = Q.size(1);
    int D = Q.size(3);
    int KV_H = K.size(1);
    int T_max = K.size(2);

    auto out = torch::empty({B, H, 1, D}, Q.options());
    const c10::cuda::CUDAGuard guard(Q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    launch_carthage_decode_attn_gpu_pos(
        reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(K.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(V.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        B, H, KV_H, cache_position.data_ptr<int64_t>(), T_max, D, (float)scale, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// INT4 Quantized KV-Cache Decode Attention Wrappers
torch::Tensor decode_attention_int4_kv(torch::Tensor Q, torch::Tensor K_packed, torch::Tensor K_scale, torch::Tensor V_packed, torch::Tensor V_scale, int64_t T_curr, double scale) {
    check_decode_kv(Q, K_packed, V_packed, true);
    check_operand(K_scale, Q, torch::kHalf, "K_scale");
    check_operand(V_scale, Q, torch::kHalf, "V_scale");
    TORCH_CHECK(K_scale.numel() == K_packed.numel() / K_packed.size(3) && V_scale.sizes() == K_scale.sizes(),
                "K_scale/V_scale must hold one scale per (B, KV_H, T_max) row");
    TORCH_CHECK(T_curr >= 0 && T_curr <= K_packed.size(2), "T_curr ", T_curr, " outside [0, T_max = ", K_packed.size(2), "]");
    int B = Q.size(0);
    int H = Q.size(1);
    int D = Q.size(3);
    int KV_H = K_packed.size(1);
    int T_max = K_packed.size(2);

    auto out = torch::empty({B, H, 1, D}, Q.options());
    const c10::cuda::CUDAGuard guard(Q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    launch_carthage_decode_attn_int4_kv(
        reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
        K_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(K_scale.data_ptr<at::Half>()),
        V_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(V_scale.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        B, H, KV_H, (int)T_curr, T_max, D, (float)scale, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor decode_attention_int4_kv_gpu_pos(torch::Tensor Q, torch::Tensor K_packed, torch::Tensor K_scale, torch::Tensor V_packed, torch::Tensor V_scale, torch::Tensor cache_position, double scale) {
    check_decode_kv(Q, K_packed, V_packed, true);
    check_operand(K_scale, Q, torch::kHalf, "K_scale");
    check_operand(V_scale, Q, torch::kHalf, "V_scale");
    TORCH_CHECK(K_scale.numel() == K_packed.numel() / K_packed.size(3) && V_scale.sizes() == K_scale.sizes(),
                "K_scale/V_scale must hold one scale per (B, KV_H, T_max) row");
    check_operand(cache_position, Q, torch::kInt64, "cache_position");  // its value is device-side: not range-checked
    TORCH_CHECK(cache_position.numel() >= 1, "cache_position must hold the current position");
    int B = Q.size(0);
    int H = Q.size(1);
    int D = Q.size(3);
    int KV_H = K_packed.size(1);
    int T_max = K_packed.size(2);

    auto out = torch::empty({B, H, 1, D}, Q.options());
    const c10::cuda::CUDAGuard guard(Q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    launch_carthage_decode_attn_int4_kv_gpu_pos(
        reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
        K_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(K_scale.data_ptr<at::Half>()),
        V_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(V_scale.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        B, H, KV_H, cache_position.data_ptr<int64_t>(), T_max, D, (float)scale, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Asymmetric INT2 -> W4 Decompression Wrappers
torch::Tensor decompress_int2_to_w4(torch::Tensor in_int2) {
    TORCH_CHECK(in_int2.is_cuda(), "in_int2 must be a CUDA tensor");
    TORCH_CHECK(in_int2.dtype() == torch::kInt32, "in_int2 must be int32");
    TORCH_CHECK(in_int2.is_contiguous(), "in_int2 must be contiguous");
    int64_t num_int2_words = in_int2.numel();
    auto out_w4 = torch::empty({num_int2_words * 2}, in_int2.options());
    if (num_int2_words == 0) return out_w4;  // a zero-block launch is an invalid configuration
    const c10::cuda::CUDAGuard guard(in_int2.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    launch_decompress_int2_to_w4(
        reinterpret_cast<const uint32_t*>(in_int2.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(out_w4.data_ptr<int32_t>()),
        (int)num_int2_words,
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_w4;
}

void decompress_int2_to_w4_out(torch::Tensor in_int2, torch::Tensor out_w4) {
    TORCH_CHECK(in_int2.is_cuda() && out_w4.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(in_int2.dtype() == torch::kInt32 && out_w4.dtype() == torch::kInt32, "tensors must be int32");
    TORCH_CHECK(out_w4.numel() >= in_int2.numel() * 2, "out_w4 buffer too small");
    TORCH_CHECK(in_int2.device() == out_w4.device() && in_int2.is_contiguous() && out_w4.is_contiguous(),
                "tensors must be contiguous and on the same device");
    int64_t num_int2_words = in_int2.numel();
    if (num_int2_words == 0) return;  // a zero-block launch is an invalid configuration
    const c10::cuda::CUDAGuard guard(in_int2.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    launch_decompress_int2_to_w4(
        reinterpret_cast<const uint32_t*>(in_int2.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(out_w4.data_ptr<int32_t>()),
        (int)num_int2_words,
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Universal INT4 Embedding Lookup Wrapper
torch::Tensor dequant_embed_int4(torch::Tensor packed_table, torch::Tensor scale, torch::Tensor token_ids) {
    TORCH_CHECK(packed_table.is_cuda() && scale.is_cuda() && token_ids.is_cuda(), "Tensors must be CUDA");
    TORCH_CHECK(packed_table.dtype() == torch::kUInt8, "packed_table must be uint8");
    TORCH_CHECK(scale.dtype() == torch::kHalf, "scale must be float16");
    TORCH_CHECK(token_ids.dtype() == torch::kInt64, "token_ids must be int64");
    TORCH_CHECK(packed_table.device() == token_ids.device() && scale.device() == token_ids.device(),
                "all tensors must be on the same device");
    TORCH_CHECK(packed_table.is_contiguous() && scale.is_contiguous() && token_ids.is_contiguous(),
                "tensors must be contiguous");

    int64_t N = token_ids.numel();
    int64_t D = scale.numel();
    // the table is [V, D / 2] packed INT4; token ids are NOT range-checked (that needs a device sync)
    TORCH_CHECK(D > 0 && D % 2 == 0 && packed_table.dim() == 2 && packed_table.size(1) * 2 == D,
                "packed_table must be [V, D / 2] for an even D = scale.numel()");
    auto out = torch::empty({N, D}, torch::dtype(torch::kHalf).device(packed_table.device()));
    const c10::cuda::CUDAGuard guard(packed_table.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    launch_dequant_embed_int4(
        packed_table.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(scale.data_ptr<at::Half>()),
        token_ids.data_ptr<int64_t>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        (int)N, (int)D, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Model-Agnostic Paged INT4 KV-Cache Decode Attention Wrappers
torch::Tensor decode_paged_attention_int4_kv(
    torch::Tensor Q, torch::Tensor K_pool, torch::Tensor K_scale_pool,
    torch::Tensor V_pool, torch::Tensor V_scale_pool, torch::Tensor block_table,
    int64_t T_curr, int64_t page_size, double scale, int64_t kv_heads
) {
    TORCH_CHECK(Q.is_cuda() && K_pool.is_cuda() && block_table.is_cuda(), "Tensors must be CUDA");
    TORCH_CHECK(Q.dim() == 4, "Q must be [B, H, 1, D]");
    int B = Q.size(0);
    int H = Q.size(1);
    int D = Q.size(3);
    int KV_H;
    if (kv_heads > 0) {
        KV_H = (int)kv_heads;
    } else if (K_pool.dim() == 4) {
        KV_H = K_pool.size(2);
    } else if (K_pool.dim() == 3) {
        KV_H = K_pool.size(1);
    } else {
        KV_H = H;
    }
    check_paged(Q, K_pool, K_scale_pool, V_pool, V_scale_pool, block_table, page_size, KV_H);
    int max_blocks = block_table.size(1);
    TORCH_CHECK(T_curr >= 0 && T_curr <= (int64_t)max_blocks * page_size, "T_curr ", T_curr, " exceeds the block table");

    auto out = torch::empty({B, H, 1, D}, Q.options());
    const c10::cuda::CUDAGuard guard(Q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    launch_carthage_decode_paged_attn_int4_kv(
        reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
        K_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(K_scale_pool.data_ptr<at::Half>()),
        V_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(V_scale_pool.data_ptr<at::Half>()),
        block_table.data_ptr<int32_t>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        B, H, KV_H, (int)T_curr, max_blocks, (int)page_size, D, (float)scale, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor decode_paged_attention_int4_kv_gpu_pos(
    torch::Tensor Q, torch::Tensor K_pool, torch::Tensor K_scale_pool,
    torch::Tensor V_pool, torch::Tensor V_scale_pool, torch::Tensor block_table,
    torch::Tensor cache_position, int64_t page_size, double scale, int64_t kv_heads
) {
    TORCH_CHECK(Q.is_cuda() && K_pool.is_cuda() && block_table.is_cuda() && cache_position.is_cuda(), "Tensors must be CUDA");
    TORCH_CHECK(Q.dim() == 4, "Q must be [B, H, 1, D]");
    int B = Q.size(0);
    int H = Q.size(1);
    int D = Q.size(3);
    int KV_H;
    if (kv_heads > 0) {
        KV_H = (int)kv_heads;
    } else if (K_pool.dim() == 4) {
        KV_H = K_pool.size(2);
    } else if (K_pool.dim() == 3) {
        KV_H = K_pool.size(1);
    } else {
        KV_H = H;
    }
    check_paged(Q, K_pool, K_scale_pool, V_pool, V_scale_pool, block_table, page_size, KV_H);
    int max_blocks = block_table.size(1);
    check_operand(cache_position, Q, torch::kInt64, "cache_position");  // its value is device-side: not range-checked
    TORCH_CHECK(cache_position.numel() >= 1, "cache_position must hold the current position");

    auto out = torch::empty({B, H, 1, D}, Q.options());
    const c10::cuda::CUDAGuard guard(Q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    launch_carthage_decode_paged_attn_int4_kv_gpu_pos(
        reinterpret_cast<const half*>(Q.data_ptr<at::Half>()),
        K_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(K_scale_pool.data_ptr<at::Half>()),
        V_pool.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(V_scale_pool.data_ptr<at::Half>()),
        block_table.data_ptr<int32_t>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        B, H, KV_H, cache_position.data_ptr<int64_t>(), max_blocks, (int)page_size, D, (float)scale, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("linear", &dp4a_linear_forward, "DP4A INT8 Linear Forward (scalar alpha)");
    m.def("linear_gpu_scale", &dp4a_linear_gpu_scale, "DP4A INT8 Linear Forward (GPU-pointer alpha)");
    m.def("w4a8_linear", &dp4a_w4a8_linear_forward, "DP4A W4A8 Linear Forward (scalar alpha)");
    m.def("w4a8_linear_gpu_scale", &dp4a_w4a8_linear_gpu_scale, "DP4A W4A8 Linear Forward (GPU-pointer alpha)");
    m.def("w2a8_linear", &dp4a_w2a8_linear_forward, "DP4A W2A8 Linear Forward (scalar alpha)");
    m.def("w2a8_linear_gpu_scale", &dp4a_w2a8_linear_gpu_scale, "DP4A W2A8 Linear Forward (GPU-pointer alpha)");
    m.def("fused_rms_norm_quant", &fused_rms_norm_quant, "Fused RMSNorm + Dynamic INT8 Quantizer and Packer", py::arg("X"), py::arg("Weight"), py::arg("eps") = 1e-6);
    m.def("fast_rms_norm", &fast_rms_norm, "Standalone Ultra-Fast Fused RMSNorm", py::arg("X"), py::arg("Weight"), py::arg("eps") = 1e-6);
    m.def("fused_swiglu_quant", &fused_swiglu_quant, "Fused SwiGLU + Dynamic INT8 Quantizer and Packer", py::arg("Gate"), py::arg("Up"));
    m.def("decode_attention_gqa", &decode_attention_gqa, "M=1 Decode Specialized GQA Attention", py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("T_curr"), py::arg("scale") = 0.125);
    m.def("decode_attention_gqa_gpu_pos", &decode_attention_gqa_gpu_pos, "M=1 Decode Specialized GQA Attention (GPU pos pointer)", py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("cache_position"), py::arg("scale") = 0.125);
    m.def("decode_attention_int4_kv", &decode_attention_int4_kv, "M=1 Decode Specialized INT4 KV Attention", py::arg("Q"), py::arg("K_packed"), py::arg("K_scale"), py::arg("V_packed"), py::arg("V_scale"), py::arg("T_curr"), py::arg("scale") = 0.125);
    m.def("decode_attention_int4_kv_gpu_pos", &decode_attention_int4_kv_gpu_pos, "M=1 Decode Specialized INT4 KV Attention (GPU pos pointer)", py::arg("Q"), py::arg("K_packed"), py::arg("K_scale"), py::arg("V_packed"), py::arg("V_scale"), py::arg("cache_position"), py::arg("scale") = 0.125);
    m.def("decode_paged_attention_int4_kv", &decode_paged_attention_int4_kv, "Paged INT4 KV Decode Attention", py::arg("Q"), py::arg("K_pool"), py::arg("K_scale_pool"), py::arg("V_pool"), py::arg("V_scale_pool"), py::arg("block_table"), py::arg("T_curr"), py::arg("page_size") = 16, py::arg("scale") = 0.125, py::arg("kv_heads") = -1);
    m.def("decode_paged_attention_int4_kv_gpu_pos", &decode_paged_attention_int4_kv_gpu_pos, "Paged INT4 KV Decode Attention (GPU pos pointer)", py::arg("Q"), py::arg("K_pool"), py::arg("K_scale_pool"), py::arg("V_pool"), py::arg("V_scale_pool"), py::arg("block_table"), py::arg("cache_position"), py::arg("page_size") = 16, py::arg("scale") = 0.125, py::arg("kv_heads") = -1);
    m.def("dequant_embed_int4", &dequant_embed_int4, "Universal On-The-Fly INT4 Embedding Dequantizer", py::arg("packed_table"), py::arg("scale"), py::arg("token_ids"));
    m.def("decompress_int2_to_w4", &decompress_int2_to_w4, "Decompress packed INT2 to packed INT4 (W4)");
    m.def("decompress_int2_to_w4_out", &decompress_int2_to_w4_out, "In-place decompress packed INT2 to destination packed INT4 (W4)");
}


