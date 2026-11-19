// PyTorch bindings for group-quantized DP4A linear layers (see carthage_qlinear.cu for the math).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <climits>
#include <cstdlib>
#include <cstring>

void launch_quantize_per_token_rot(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, bool rot,
                                   cudaStream_t st);
void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y,
                    int M, int N, int K, int group, cudaStream_t st);

bool launch_decode_attention_ext(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                 int window, float softcap, cudaStream_t st);
bool launch_prefill_attention_pa2(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  int window, float softcap, bool kv1, bool contiguous, cudaStream_t st);

#define CHECK_CUDA_CONTIG(t, dt) \
    TORCH_CHECK((t).is_cuda(), #t " must be a CUDA tensor"); \
    TORCH_CHECK((t).is_contiguous(), #t " must be contiguous"); \
    TORCH_CHECK((t).scalar_type() == (dt), #t " has wrong dtype")

// V7 (red-team 2026-10-26): the launchers take int sizes. These kernels form their offsets in size_t, so only the sizes
// themselves (not their products) must fit an int before the cast.
static void check_int(int64_t v, const char* what) {
    TORCH_CHECK(v >= 0 && v <= INT_MAX, what, " = ", v, " exceeds INT_MAX (the launcher takes an int)");
}

// V7: an out / in-place argument must not share a byte with an input (all are contiguous, so the byte range is exact)
static void check_no_overlap(const torch::Tensor& out, const torch::Tensor& in, const char* out_name, const char* in_name) {
    if (out.numel() == 0 || in.numel() == 0) return;
    const uintptr_t o0 = (uintptr_t)out.data_ptr(), o1 = o0 + out.numel() * out.element_size();
    const uintptr_t i0 = (uintptr_t)in.data_ptr(), i1 = i0 + in.numel() * in.element_size();
    TORCH_CHECK(o1 <= i0 || i1 <= o0, out_name, " must not overlap ", in_name);
}

// V7: device-side indices (slot / pos) are owned by the engine and are NOT range-checked by default: that needs a
// device -> host copy and a sync on the hot path (and breaks CUDA-graph capture). CARTHAGE_CHECK_INDICES=1 (read once)
// turns the check on for debugging.
static bool check_indices_on() {
    static const bool on = [] { const char* e = std::getenv("CARTHAGE_CHECK_INDICES"); return e && !strcmp(e, "1"); }();
    return on;
}

static void check_index_range(const torch::Tensor& t, int64_t lo, int64_t hi, const char* name) {
    if (!check_indices_on() || t.numel() == 0) return;
    const int64_t mn = t.min().item<int64_t>(), mx = t.max().item<int64_t>();
    TORCH_CHECK(mn >= lo && mx < hi, name, " values [", mn, ", ", mx, "] outside [", lo, ", ", hi, ")");
}

// x: [..., K] fp16  ->  (a [M, K/4] int32, xs [M, K/64] fp32 per-chunk scales, asum [M, K/64] int32)
// rotate: 64-wide block Hadamard of the input first (models quantized with gptq_dense.py --hadamard)
std::vector<torch::Tensor> quantize_per_token(torch::Tensor x, bool rotate) {
    CHECK_CUDA_CONTIG(x, torch::kHalf);
    const int64_t K = x.size(-1);
    TORCH_CHECK(K > 0 && K % 64 == 0, "K must be a positive multiple of 64, got ", K);
    const int64_t M = x.numel() / K;
    check_int(K, "K");
    check_int(M, "M");
    const at::cuda::CUDAGuard guard(x.device());
    auto opt = x.options();
    auto a = torch::empty({M, K / 4}, opt.dtype(torch::kInt32));
    auto xs = torch::empty({M, K / 64}, opt.dtype(torch::kFloat32));
    auto asum = torch::empty({M, K / 64}, opt.dtype(torch::kInt32));
    if (M > 0) {
        launch_quantize_per_token_rot(reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), a.data_ptr<int32_t>(),
                                  xs.data_ptr<float>(), asum.data_ptr<int32_t>(), (int)M, (int)K,
                                  rotate, at::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {a, xs, asum};
}

// Quantized linear on pre-quantized activations. qweight: [K/8, N] (bits=4) or [K/4, N] (bits=8) int32.
torch::Tensor qlinear_q(torch::Tensor a, torch::Tensor xs, torch::Tensor asum, torch::Tensor qweight,
                        torch::Tensor scales, c10::optional<torch::Tensor> offsets, c10::optional<torch::Tensor> bias,
                        int64_t bits, int64_t group) {
    TORCH_CHECK(bits == 4 || bits == 8, "bits must be 4 or 8");
    CHECK_CUDA_CONTIG(a, torch::kInt32);
    CHECK_CUDA_CONTIG(xs, torch::kFloat32);
    CHECK_CUDA_CONTIG(asum, torch::kInt32);
    CHECK_CUDA_CONTIG(qweight, torch::kInt32);
    CHECK_CUDA_CONTIG(scales, torch::kHalf);
    TORCH_CHECK(a.dim() == 2 && qweight.dim() == 2 && scales.dim() == 2, "a, qweight, scales must be 2-D");
    check_int(a.size(1), "K/4");  // V7: before K = a.size(1) * 4 (a zero-storage [0, 2**62] overflowed int64)
    const int64_t M = a.size(0), K = a.size(1) * 4, N = qweight.size(1);
    // V7: K == 0 passed every shape check; N == 0 launched a zero-block grid (M == 0 still returns an empty result)
    TORCH_CHECK(K > 0 && N > 0, "K and N must be positive, got K=", K, ", N=", N);
    check_int(M, "M");
    check_int(K, "K");
    check_int(N, "N");
    check_int(group, "group");
    TORCH_CHECK(group > 0 && group % 64 == 0 && K % group == 0, "group must be a multiple of 64 dividing K=", K);
    TORCH_CHECK(qweight.size(0) == K / (bits == 4 ? 8 : 4), "qweight rows ", qweight.size(0), " do not match K=", K);
    TORCH_CHECK(scales.size(0) == K / group && scales.size(1) == N, "scales must be [K/group, N]");
    TORCH_CHECK(xs.dim() == 2 && xs.size(0) == M && xs.size(1) == K / 64 && asum.dim() == 2 && asum.size(0) == M &&
                asum.size(1) == K / 64, "xs/asum must be [M, K/64]");
    const __half* off_ptr = nullptr;
    if (offsets.has_value()) {
        CHECK_CUDA_CONTIG(*offsets, torch::kHalf);
        TORCH_CHECK(offsets->sizes() == scales.sizes(), "offsets must match scales shape");
        off_ptr = reinterpret_cast<const __half*>(offsets->data_ptr<at::Half>());
    }
    const __half* bias_ptr = nullptr;
    if (bias.has_value()) {
        CHECK_CUDA_CONTIG(*bias, torch::kHalf);
        TORCH_CHECK(bias->numel() == N, "bias must have N elements");
        bias_ptr = reinterpret_cast<const __half*>(bias->data_ptr<at::Half>());
    }
    for (auto* t : {&xs, &asum, &qweight, &scales})
        TORCH_CHECK(t->device() == a.device(), "all tensors must be on the same device");
    if (offsets.has_value()) TORCH_CHECK(offsets->device() == a.device(), "all tensors must be on the same device");
    if (bias.has_value()) TORCH_CHECK(bias->device() == a.device(), "all tensors must be on the same device");
    const at::cuda::CUDAGuard guard(a.device());
    auto y = torch::empty({M, N}, a.options().dtype(torch::kHalf));
    if (M > 0) {
        launch_qlinear((int)bits, a.data_ptr<int32_t>(), xs.data_ptr<float>(), asum.data_ptr<int32_t>(),
                       reinterpret_cast<const uint32_t*>(qweight.data_ptr<int32_t>()),
                       reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()), off_ptr, bias_ptr,
                       reinterpret_cast<__half*>(y.data_ptr<at::Half>()), (int)M, (int)N, (int)K, (int)group,
                       at::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

// Convenience: fp16 x [..., K] -> fp16 y [..., N]
torch::Tensor qlinear(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales, c10::optional<torch::Tensor> offsets,
                      c10::optional<torch::Tensor> bias, int64_t bits, int64_t group, bool rotate) {
    auto sizes = x.sizes().vec();
    auto q = quantize_per_token(x.contiguous(), rotate);
    auto y = qlinear_q(q[0], q[1], q[2], qweight, scales, offsets, bias, bits, group);
    sizes.back() = qweight.size(1);
    return y.view(sizes);
}

// q [H, D] or [M, H, D], k/v cache [KVH, Tmax, D], pos [1] int64 (position of the first query token) -> out like q
// q [M,H,D] (or [H,D]), k/v [NS,KVH,T,D] (or [KVH,T,D] = one slot), slot/pos [M] int64 (device)
// window > 0: sliding-window attention; softcap > 0: tanh soft-capping of the scores (see carthage_attention.cu)
torch::Tensor decode_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor slot, torch::Tensor pos,
                               double scale, int64_t window, double softcap) {
    CHECK_CUDA_CONTIG(q, torch::kHalf);
    CHECK_CUDA_CONTIG(k, torch::kHalf);
    CHECK_CUDA_CONTIG(v, torch::kHalf);
    CHECK_CUDA_CONTIG(slot, torch::kInt64);
    CHECK_CUDA_CONTIG(pos, torch::kInt64);
    TORCH_CHECK((q.dim() == 2 || q.dim() == 3) && (k.dim() == 3 || k.dim() == 4) && v.sizes() == k.sizes(),
                "expected q [H,D] or [M,H,D], k/v [NS,KVH,T,D] or [KVH,T,D]");
    const int64_t M = q.dim() == 3 ? q.size(0) : 1, H = q.size(-2), D = q.size(-1);
    const int64_t KVH = k.size(-3), Tmax = k.size(-2);
    TORCH_CHECK(M >= 1 && M <= 65535, "M out of range");
    TORCH_CHECK(k.size(-1) == D, "head_dim mismatch");
    TORCH_CHECK(KVH > 0 && H % KVH == 0, "num_heads must be a multiple of num_kv_heads");
    // V7: head_dim 0 / H 0 (H % KVH == 0 holds) / an empty cache
    TORCH_CHECK(H > 0 && D > 0 && Tmax > 0, "num_heads, head_dim and Tmax must be positive, got H=", H, ", D=", D,
                ", Tmax=", Tmax);
    check_int(H, "H");
    check_int(KVH, "KVH");
    check_int(Tmax, "Tmax");
    TORCH_CHECK(k.dim() == 3 || k.size(0) > 0, "k/v must hold at least one slot (NS > 0)");  // V7 Codex round 2
    check_int(D, "D");
    TORCH_CHECK(slot.numel() == M && pos.numel() == M, "slot and pos must hold one entry per query row");
    for (auto* t : {&k, &v, &slot, &pos})
        TORCH_CHECK(t->device() == q.device(), "all tensors must be on the same device");
    // slot / pos values are device-side and owned by the engine: range-checked only with CARTHAGE_CHECK_INDICES=1
    check_index_range(slot, 0, k.dim() == 4 ? k.size(0) : 1, "slot");
    check_index_range(pos, 0, Tmax, "pos");
    const at::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty_like(q);
    bool ok = launch_decode_attention_ext(reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(v.data_ptr<at::Half>()), slot.data_ptr<int64_t>(),
                                      pos.data_ptr<int64_t>(), reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
                                      (int)M, (int)H, (int)KVH, (int)Tmax, (int)D, (float)scale, (int)window,
                                      (float)softcap, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(ok, "unsupported head_dim ", D, " (supported: 32, 64, 96, 128, 160, 192, 256)");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// G614 (a): PA2 (kernels/carthage_prefill_flash.cu), the engine's prefill attention of one slot's consecutive rows,
// for the references that mirror Engine::gated_attention. q [M,H,D], k/v [NS,KVH,T,D] (natural layout), the rows at
// positions start .. start + M - 1 of `slot`. Refused (the launcher's own rule: M <= 16, a window, D not 64 / 128 /
// 256, G > 64) -> an error, so a caller asks only where the engine takes it.
torch::Tensor prefill_attention_pa2(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t slot, int64_t start,
                                    double scale, int64_t window, double softcap) {
    CHECK_CUDA_CONTIG(q, torch::kHalf);
    CHECK_CUDA_CONTIG(k, torch::kHalf);
    CHECK_CUDA_CONTIG(v, torch::kHalf);
    TORCH_CHECK(q.dim() == 3 && k.dim() == 4 && v.sizes() == k.sizes(), "expected q [M,H,D], k/v [NS,KVH,T,D]");
    const int64_t M = q.size(0), H = q.size(1), D = q.size(2), KVH = k.size(1), Tmax = k.size(2);
    // checked on the 64-bit values, before the int launcher: H = 0 passes H % KVH and launch_pa2 divides by H / KVH
    TORCH_CHECK(H > 0 && KVH > 0, "num_heads and num_kv_heads must be positive, got H=", H, ", KVH=", KVH);
    TORCH_CHECK(window == 0, "PA2 takes no window (got window=", window, ")");  // 2^32 would narrow to 0
    TORCH_CHECK(k.size(3) == D && H % KVH == 0, "head_dim / head count mismatch");
    // no signed overflow: start + M is never formed before both bounds hold
    TORCH_CHECK(slot >= 0 && slot < k.size(0) && start >= 0 && M <= Tmax && start <= Tmax - M, "rows outside the cache");
    for (int64_t x : {M, H, KVH, Tmax, D}) check_int(x, "size");
    for (auto* t : {&k, &v}) TORCH_CHECK(t->device() == q.device(), "all tensors must be on the same device");
    const at::cuda::CUDAGuard guard(q.device());
    auto opt = torch::TensorOptions().dtype(torch::kInt64).device(q.device());
    auto slots = torch::full({M}, slot, opt), pos = torch::arange(start, start + M, opt);
    auto out = torch::empty_like(q);
    const bool ok = launch_prefill_attention_pa2(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()), reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v.data_ptr<at::Half>()), slots.data_ptr<int64_t>(), pos.data_ptr<int64_t>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), (int)M, (int)H, (int)KVH, (int)Tmax, (int)D, (float)scale,
        (int)window, (float)softcap, false, true, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(ok, "PA2 refused the launch (M ", M, ", D ", D, ", window ", window, ")");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void launch_moe_gate_up(const int32_t* a, const float* xs, const int32_t* asum, const uint8_t* buf, long long stride,
                        const long long* offs, const int* meta, int n_exp, int max_rows, __half* H, int N, int K,
                        int group, cudaStream_t st);
void launch_moe_down(const int32_t* a, const float* xs, const int32_t* asum, const uint8_t* buf, long long stride,
                     const long long* offs, const int* meta, int n_exp, int max_rows, float* Y, int N, int K,
                     int group, cudaStream_t st);
void launch_moe_combine(const float* Y, const float* w, const int* meta, int n_exp, int P, float* out, int M, int N,
                        cudaStream_t st);

static void check_moe_common(const torch::Tensor& a, const torch::Tensor& xs, const torch::Tensor& asum,
                             const torch::Tensor& buf, const torch::Tensor& meta, const std::vector<int64_t>& offs,
                             int64_t n_exp, int64_t max_rows, int64_t K, int64_t group) {
    CHECK_CUDA_CONTIG(a, torch::kInt32);
    CHECK_CUDA_CONTIG(xs, torch::kFloat32);
    CHECK_CUDA_CONTIG(asum, torch::kInt32);
    CHECK_CUDA_CONTIG(buf, torch::kUInt8);
    CHECK_CUDA_CONTIG(meta, torch::kInt32);
    for (auto* t : {&xs, &asum, &buf, &meta})  // V7
        TORCH_CHECK(t->device() == a.device(), "all tensors must be on the same device");
    TORCH_CHECK(offs.size() == 9, "offs must hold 9 byte offsets (gate/up/down x qweight/scales/offsets)");
    TORCH_CHECK(n_exp >= 1 && n_exp <= 65535 && max_rows >= 1 && max_rows <= 16, "n_exp / max_rows out of range");
    TORCH_CHECK(K > 0, "K must be positive, got K=", K);  // V7: K == 0 passed every divisibility check
    check_int(K, "K");
    check_int(group, "group");
    TORCH_CHECK(group > 0 && K % group == 0 && group % 64 == 0 && a.size(1) == K / 4 && xs.size(1) == K / 64, "bad K / group");
    TORCH_CHECK(buf.dim() == 2, "buf must be [slots, slot_bytes]");
    for (auto o : offs) TORCH_CHECK(o >= 0 && o % 4 == 0 && o < buf.size(1), "bad slot offset");
}

// a/xs/asum: quantized activations of the pass's M rows; returns H [P, N] fp16 (P = routed (expert, row) pairs)
torch::Tensor moe_gate_up(torch::Tensor a, torch::Tensor xs, torch::Tensor asum, torch::Tensor buf,
                          std::vector<int64_t> offs, torch::Tensor meta, int64_t n_exp, int64_t P, int64_t max_rows,
                          int64_t N, int64_t K, int64_t group) {
    check_moe_common(a, xs, asum, buf, meta, offs, n_exp, max_rows, K, group);
    // V7 Codex round 2: N == 0 launched a zero-block grid; P == 0 cannot come from runtime/moe.py (P >= n_exp >= 1)
    TORCH_CHECK(P > 0 && N > 0, "P and N must be positive, got P=", P, ", N=", N);
    check_int(P, "P");  // V7: cast to int for the launcher
    check_int(N, "N");
    TORCH_CHECK(meta.numel() == n_exp * 3 + 2 * P, "meta size mismatch");
    const at::cuda::CUDAGuard guard(a.device());
    auto H = torch::empty({P, N}, a.options().dtype(torch::kHalf));
    launch_moe_gate_up(a.data_ptr<int32_t>(), xs.data_ptr<float>(), asum.data_ptr<int32_t>(), buf.data_ptr<uint8_t>(),
                       buf.size(1), reinterpret_cast<const long long*>(offs.data()), meta.data_ptr<int>(), (int)n_exp,
                       (int)max_rows, reinterpret_cast<__half*>(H.data_ptr<at::Half>()), (int)N, (int)K, (int)group,
                       at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return H;
}

// a/xs/asum: quantized H [P, K]; returns Y [P, N] fp32
torch::Tensor moe_down(torch::Tensor a, torch::Tensor xs, torch::Tensor asum, torch::Tensor buf,
                       std::vector<int64_t> offs, torch::Tensor meta, int64_t n_exp, int64_t P, int64_t max_rows,
                       int64_t N, int64_t K, int64_t group) {
    check_moe_common(a, xs, asum, buf, meta, offs, n_exp, max_rows, K, group);
    TORCH_CHECK(a.size(0) == P, "down input must have one row per pair");
    TORCH_CHECK(P > 0 && N > 0, "P and N must be positive, got P=", P, ", N=", N);  // V7 Codex round 2
    check_int(P, "P");  // V7: cast to int for the launcher
    check_int(N, "N");
    TORCH_CHECK(meta.numel() == n_exp * 3 + 2 * P, "meta size mismatch");  // red-team 15.2: as in moe_gate_up
    const at::cuda::CUDAGuard guard(a.device());
    auto Y = torch::empty({P, N}, a.options().dtype(torch::kFloat32));
    launch_moe_down(a.data_ptr<int32_t>(), xs.data_ptr<float>(), asum.data_ptr<int32_t>(), buf.data_ptr<uint8_t>(),
                    buf.size(1), reinterpret_cast<const long long*>(offs.data()), meta.data_ptr<int>(), (int)n_exp,
                    (int)max_rows, Y.data_ptr<float>(), (int)N, (int)K, (int)group, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

// out [M, N] fp32, in place: per row, adds its pairs (ascending expert) of w[pair_widx] * Y[pair]
void moe_combine(torch::Tensor Y, torch::Tensor w, torch::Tensor meta, int64_t n_exp, torch::Tensor out) {
    CHECK_CUDA_CONTIG(Y, torch::kFloat32);
    CHECK_CUDA_CONTIG(w, torch::kFloat32);
    CHECK_CUDA_CONTIG(meta, torch::kInt32);
    CHECK_CUDA_CONTIG(out, torch::kFloat32);
    for (auto* t : {&w, &meta, &out}) TORCH_CHECK(t->device() == Y.device(), "all tensors must be on the same device");
    check_no_overlap(out, Y, "out", "Y");  // V7: out is accumulated in place while Y / w / meta are read
    check_no_overlap(out, w, "out", "w");
    check_no_overlap(out, meta, "out", "meta");
    TORCH_CHECK(Y.dim() == 2 && out.dim() == 2, "Y and out must be 2-D");
    const int64_t P = Y.size(0), N = Y.size(1), M = out.size(0);
    // V7: P == 0 / N == 0 launched a zero-block grid; n_exp < 1 could still match meta's length
    TORCH_CHECK(P > 0 && N > 0 && n_exp >= 1, "P, N and n_exp must be positive, got P=", P, ", N=", N, ", n_exp=", n_exp);
    check_int(P, "P");
    check_int(N, "N");
    check_int(n_exp, "n_exp");
    TORCH_CHECK(meta.numel() == n_exp * 3 + 2 * P && M >= 1 && M <= 65535 && out.size(1) == N, "meta / out mismatch");
    // red-team 15.8: every pair reads its own routing weight w[pair_widx] (the indices are device-side, unchecked)
    TORCH_CHECK(w.numel() >= P, "w must hold a routing weight per pair");
    const at::cuda::CUDAGuard guard(Y.device());
    launch_moe_combine(Y.data_ptr<float>(), w.data_ptr<float>(), meta.data_ptr<int>(), (int)n_exp, (int)P,
                       out.data_ptr<float>(), (int)M, (int)N, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_rms_norm(const __half* x, const __half* w, __half* y, int M, int K, float eps, cudaStream_t st);
void launch_rms_norm(const __half* x, const float* w, __half* y, int M, int K, float eps, cudaStream_t st);

// A weight row is fp16, or fp32 (N5 P5, the .cbin feature f32_norms): the launcher's overload selects the kernel's
// instantiation, the same one the native runtime launches (kernels/carthage_wrow.cuh).
static bool weight_is_f32(const torch::Tensor& w) {
    TORCH_CHECK(w.scalar_type() == torch::kHalf || w.scalar_type() == torch::kFloat32, "a weight row must be fp16 or fp32");
    return w.scalar_type() == torch::kFloat32;
}

// x [..., K] fp16, w [K] fp16 or fp32 -> fp16, one block per row (row results independent of the row count)
torch::Tensor rms_norm(torch::Tensor x, torch::Tensor w, double eps) {
    CHECK_CUDA_CONTIG(x, torch::kHalf);
    const bool w32 = weight_is_f32(w);
    CHECK_CUDA_CONTIG(w, w32 ? torch::kFloat32 : torch::kHalf);
    TORCH_CHECK(w.device() == x.device(), "all tensors must be on the same device");  // V7
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) > 0, "rms_norm: empty last dimension");
    check_int(x.size(-1), "K");
    const int64_t K = x.size(-1), M = x.numel() / K;
    TORCH_CHECK(w.numel() == K && M <= 2147483647, "w must have K entries");
    const at::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    if (M > 0) {
        const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
        __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
        if (w32) launch_rms_norm(xp, w.data_ptr<float>(), yp, (int)M, (int)K, (float)eps, at::cuda::getCurrentCUDAStream());
        else launch_rms_norm(xp, reinterpret_cast<const __half*>(w.data_ptr<at::Half>()), yp, (int)M, (int)K, (float)eps,
                             at::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

void launch_layer_norm(const __half* x, const __half* w, const __half* b, __half* y, int M, int K, float eps,
                       cudaStream_t st);
void launch_gelu_erf(const __half* x, __half* y, size_t n, cudaStream_t st);

// x [..., K], w / b [K] fp16 -> fp16 LayerNorm with a bias, one block per row (row results independent of the row count)
torch::Tensor layer_norm(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps) {
    CHECK_CUDA_CONTIG(x, torch::kHalf);
    CHECK_CUDA_CONTIG(w, torch::kHalf);
    CHECK_CUDA_CONTIG(b, torch::kHalf);
    TORCH_CHECK(w.device() == x.device() && b.device() == x.device(), "all tensors must be on the same device");
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) > 0, "layer_norm: empty last dimension");
    check_int(x.size(-1), "K");
    const int64_t K = x.size(-1), M = x.numel() / K;
    TORCH_CHECK(w.numel() == K && b.numel() == K && M <= 2147483647, "w and b must have K entries");
    const at::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    if (M > 0) {
        launch_layer_norm(reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
                          reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
                          reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
                          reinterpret_cast<__half*>(y.data_ptr<at::Half>()), (int)M, (int)K, (float)eps,
                          at::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

// exact (erf) GELU, fp16 in and out, fp32 inside
torch::Tensor gelu_erf(torch::Tensor x) {
    CHECK_CUDA_CONTIG(x, torch::kHalf);
    const at::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    launch_gelu_erf(reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
                    (size_t)x.numel(), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

void launch_mla_cache_write(const __half* c, const __half* kv, const __half* cosT, const __half* sinT,
                            const int64_t* slot, const int64_t* pos, __half* cache, int M, int R, int DR, int Tmax,
                            bool interleave, cudaStream_t st);
bool launch_mla_attention(const __half* q, const __half* cosT, const __half* sinT, const __half* cache,
                          const __half* w_uk, const __half* w_uv, const int64_t* slot, const int64_t* pos, __half* out,
                          int M, int H, int DN, int DR, int DV, int R, int Tmax, float scale, bool interleave,
                          cudaStream_t st);

#define HP(t) reinterpret_cast<const __half*>((t).data_ptr<at::Half>())

// c [M, R] normed latent, kv [M, R + DR] (raw rope key at column R), cos/sin [L, DR], slot/pos [M], cache [NS, T, R + DR]
void mla_cache_write(torch::Tensor c, torch::Tensor kv, torch::Tensor cos, torch::Tensor sin, torch::Tensor slot,
                     torch::Tensor pos, torch::Tensor cache, bool interleave) {
    CHECK_CUDA_CONTIG(c, torch::kHalf);
    CHECK_CUDA_CONTIG(kv, torch::kHalf);
    CHECK_CUDA_CONTIG(cos, torch::kHalf);
    CHECK_CUDA_CONTIG(sin, torch::kHalf);
    CHECK_CUDA_CONTIG(cache, torch::kHalf);
    CHECK_CUDA_CONTIG(slot, torch::kInt64);
    CHECK_CUDA_CONTIG(pos, torch::kInt64);
    TORCH_CHECK(cos.dim() == 2 && sin.sizes() == cos.sizes(), "cos/sin must be the same [L, DR] table");  // 15.7
    TORCH_CHECK(c.dim() == 2, "c must be [M, R]");
    const int64_t M = c.size(0), R = c.size(1), DR = cos.size(1);
    // V7: M == 0 launched a zero-block grid; R == 0 / DR == 0 reached the kernel
    TORCH_CHECK(M > 0 && R > 0 && DR > 0, "mla_cache_write: M, R and DR must be positive, got M=", M, ", R=", R, ", DR=", DR);
    check_int(M, "M");
    check_int(R, "R");
    check_int(DR, "DR");
    TORCH_CHECK(kv.size(0) == M && kv.size(1) == R + DR && cache.dim() == 3 && cache.size(2) == R + DR &&
                slot.numel() == M && pos.numel() == M && DR <= 64 && (!interleave || DR % 2 == 0),
                "mla_cache_write: shape mismatch (interleaved RoPE needs an even DR)");
    TORCH_CHECK(cache.size(0) > 0 && cache.size(1) > 0, "mla_cache_write: cache must be [NS, T, R + DR] with NS, T > 0");  // V7
    check_int(cache.size(1), "Tmax");
    for (auto* t : {&kv, &cos, &sin, &slot, &pos, &cache})  // V7
        TORCH_CHECK(t->device() == c.device(), "all tensors must be on the same device");
    for (auto* t : {&c, &kv, &cos, &sin, &slot, &pos})  // V7: cache is written in place
        check_no_overlap(cache, *t, "cache", "an input");
    check_index_range(slot, 0, cache.size(0), "slot");  // opt-in (CARTHAGE_CHECK_INDICES=1)
    check_index_range(pos, 0, std::min(cache.size(1), cos.size(0)), "pos");
    const at::cuda::CUDAGuard guard(c.device());
    launch_mla_cache_write(HP(c), HP(kv), HP(cos), HP(sin), slot.data_ptr<int64_t>(), pos.data_ptr<int64_t>(),
                           reinterpret_cast<__half*>(cache.data_ptr<at::Half>()), (int)M, (int)R, (int)DR,
                           (int)cache.size(1), interleave, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// q [M, H, DN + DR], w_uk [H, DN, R], w_uv [H, DV, R] -> out [M, H, DV]
torch::Tensor mla_attention(torch::Tensor q, torch::Tensor cos, torch::Tensor sin, torch::Tensor cache,
                            torch::Tensor w_uk, torch::Tensor w_uv, torch::Tensor slot, torch::Tensor pos,
                            double scale, bool interleave) {
    CHECK_CUDA_CONTIG(q, torch::kHalf);
    CHECK_CUDA_CONTIG(cos, torch::kHalf);
    CHECK_CUDA_CONTIG(sin, torch::kHalf);
    CHECK_CUDA_CONTIG(cache, torch::kHalf);
    CHECK_CUDA_CONTIG(w_uk, torch::kHalf);
    CHECK_CUDA_CONTIG(w_uv, torch::kHalf);
    CHECK_CUDA_CONTIG(slot, torch::kInt64);
    CHECK_CUDA_CONTIG(pos, torch::kInt64);
    TORCH_CHECK(cos.dim() == 2 && sin.sizes() == cos.sizes(), "cos/sin must be the same [L, DR] table");
    const int64_t M = q.size(0), H = q.size(1), DR = cos.size(1), DN = w_uk.size(1), R = w_uk.size(2);
    const int64_t DV = w_uv.size(1);
    TORCH_CHECK(q.dim() == 3 && q.size(2) == DN + DR && w_uk.size(0) == H && w_uv.size(0) == H &&
                w_uv.size(2) == R && cache.size(2) == R + DR && slot.numel() == M && pos.numel() == M,
                "mla_attention: shape mismatch");
    for (auto* t : {&cos, &sin, &cache, &w_uk, &w_uv, &slot, &pos})  // V7
        TORCH_CHECK(t->device() == q.device(), "all tensors must be on the same device");
    check_index_range(slot, 0, cache.size(0), "slot");  // opt-in (CARTHAGE_CHECK_INDICES=1)
    check_index_range(pos, 0, std::min(cache.size(1), cos.size(0)), "pos");
    const at::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty({M, H, DV}, q.options());
    const bool ok = launch_mla_attention(HP(q), HP(cos), HP(sin), HP(cache), HP(w_uk), HP(w_uv),
                                         slot.data_ptr<int64_t>(), pos.data_ptr<int64_t>(),
                                         reinterpret_cast<__half*>(out.data_ptr<at::Half>()), (int)M, (int)H, (int)DN,
                                         (int)DR, (int)DV, (int)R, (int)cache.size(1), (float)scale, interleave,
                                         at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(ok, "mla_attention: unsupported sizes (R in 64..512 powers of 2, DR 32 or 64, DN <= 256)");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

bool launch_moe_route(const __half* h, const __half* router, int M, int E, int H, int k, bool norm, float scale,
                      float* probs, int* idx, float* w, cudaStream_t st);
void launch_gate_sigmoid(const __half* h, const __half* g, int M, int H, float* out, cudaStream_t st);
bool launch_moe_route(const __half* h, const float* router, int M, int E, int H, int k, bool norm, float scale,
                      float* probs, int* idx, float* w, cudaStream_t st);
void launch_gate_sigmoid(const __half* h, const float* g, int M, int H, float* out, cudaStream_t st);

// h [M, H] fp16, router [E, H] fp16 or fp32 -> (probs [M, E] f32, idx [M, k] int32, w [M, k] f32)
std::vector<torch::Tensor> moe_route(torch::Tensor h, torch::Tensor router, int64_t k, bool norm, double scale) {
    CHECK_CUDA_CONTIG(h, torch::kHalf);
    const bool r32 = weight_is_f32(router);
    CHECK_CUDA_CONTIG(router, r32 ? torch::kFloat32 : torch::kHalf);
    TORCH_CHECK(h.dim() == 2 && router.dim() == 2, "h must be [M, H] and router [E, H]");
    const int64_t M = h.size(0), H = h.size(1), E = router.size(0);
    TORCH_CHECK(router.size(1) == H, "router shape");
    // V7: M == 0 launched a zero-block grid; H == 0 reached the kernel
    TORCH_CHECK(M > 0 && H > 0, "moe_route: M and H must be positive, got M=", M, ", H=", H);
    check_int(M, "M");
    check_int(H, "H");
    TORCH_CHECK(router.device() == h.device(), "all tensors must be on the same device");  // V7
    // red-team 15.15: the launcher's own limits, checked before the [M, E] outputs are allocated
    TORCH_CHECK(E <= 512 && k >= 1 && k <= E, "moe_route: E <= 512 and 1 <= k <= E");
    const at::cuda::CUDAGuard guard(h.device());
    auto f = h.options().dtype(torch::kFloat32);
    auto probs = torch::empty({M, E}, f), w = torch::empty({M, k}, f);
    auto idx = torch::empty({M, k}, h.options().dtype(torch::kInt32));
    const bool ok = r32 ? launch_moe_route(HP(h), router.data_ptr<float>(), (int)M, (int)E, (int)H, (int)k, norm,
                                           (float)scale, probs.data_ptr<float>(), idx.data_ptr<int>(),
                                           w.data_ptr<float>(), at::cuda::getCurrentCUDAStream())
                        : launch_moe_route(HP(h), HP(router), (int)M, (int)E, (int)H, (int)k, norm, (float)scale,
                                           probs.data_ptr<float>(), idx.data_ptr<int>(), w.data_ptr<float>(),
                                           at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(ok, "moe_route: E <= 512 and k <= E");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {probs, idx, w};
}

// sigmoid(h . g) per row: h [M, H] fp16, g [H] (or [1, H]) fp16 or fp32 -> [M] f32
torch::Tensor gate_sigmoid(torch::Tensor h, torch::Tensor g) {
    CHECK_CUDA_CONTIG(h, torch::kHalf);
    const bool g32 = weight_is_f32(g);
    CHECK_CUDA_CONTIG(g, g32 ? torch::kFloat32 : torch::kHalf);
    // V7: h must be 2-D with a positive width (h = [1, 0] reached the kernel; M == 0 a zero-block grid)
    TORCH_CHECK(h.dim() == 2 && h.size(0) > 0 && h.size(1) > 0, "gate_sigmoid: h must be [M, H] with M, H > 0, got ",
                h.sizes());
    check_int(h.size(0), "M");
    check_int(h.size(1), "H");
    TORCH_CHECK(g.numel() == h.size(1), "gate shape");
    TORCH_CHECK(g.device() == h.device(), "all tensors must be on the same device");  // V7
    const at::cuda::CUDAGuard guard(h.device());
    auto out = torch::empty({h.size(0)}, h.options().dtype(torch::kFloat32));
    if (g32) launch_gate_sigmoid(HP(h), g.data_ptr<float>(), (int)h.size(0), (int)h.size(1), out.data_ptr<float>(),
                                 at::cuda::getCurrentCUDAStream());
    else launch_gate_sigmoid(HP(h), HP(g), (int)h.size(0), (int)h.size(1), out.data_ptr<float>(),
                             at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void launch_attn_gate(__half* att, const __half* g, size_t n, cudaStream_t st);

// att * sigmoid(g) elementwise (qwen3_5_moe's attention output gate): att, g fp16 of one shape -> fp16
torch::Tensor attn_gate(torch::Tensor att, torch::Tensor g) {
    CHECK_CUDA_CONTIG(att, torch::kHalf);
    CHECK_CUDA_CONTIG(g, torch::kHalf);
    TORCH_CHECK(att.sizes() == g.sizes() && att.numel() > 0, "attn_gate: att and g must have one non-empty shape, got ",
                att.sizes(), " and ", g.sizes());
    TORCH_CHECK(g.device() == att.device(), "all tensors must be on the same device");
    const at::cuda::CUDAGuard guard(att.device());
    auto out = att.clone();
    launch_attn_gate(reinterpret_cast<__half*>(out.data_ptr<at::Half>()), HP(g), (size_t)out.numel(),
                     at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ---- Gated DeltaNet mixer (kernels/carthage_deltanet.cu, qwen3_5_moe): the kernels the native runtime launches, for
// the kernel-backed reference (tests/test_q35_deltanet_in.py, tests/test_q35_deltanet.py)
void launch_dn_gates(const __half* h, const float* a, const float* b, const float* A_log, const float* dt_bias, int M,
                     int VH, int H, float* beta, float* decay, cudaStream_t st);
bool launch_dn_conv(const __half* pre, const float* w, float* win, const int64_t* slot, float* out, int M, int KH,
                    int DK, int VH, int DV, int CK, cudaStream_t st);
bool launch_dn_step(const float* c, const float* beta, const float* decay, float* S, const int64_t* slot,
                    const int64_t* pos, float* out, int M, int KH, int DK, int VH, int DV, cudaStream_t st);
bool launch_dn_step_chunked(const float* c, const float* beta, const float* decay, float* S, const int64_t* slot,
                            const int64_t* pos, float* out, int M, int KH, int DK, int VH, int DV, int CH,
                            cudaStream_t st);
int dn_step_tile(int KH, int DK, int VH, int DV);
int dn_chunk_rows(int KH, int DK, int VH, int DV);
void launch_dn_gated_norm(const float* x, const __half* z, const float* gain, __half* o, int M, int VH, int DV,
                          float eps, cudaStream_t st);

// h [M, H] fp16; a, b [VH, H], A_log, dt_bias [VH] fp32 -> (beta [M, VH], decay [M, VH]) fp32
std::vector<torch::Tensor> dn_gates(torch::Tensor h, torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
                                    torch::Tensor dt_bias) {
    CHECK_CUDA_CONTIG(h, torch::kHalf);
    CHECK_CUDA_CONTIG(a, torch::kFloat32);
    CHECK_CUDA_CONTIG(b, torch::kFloat32);
    CHECK_CUDA_CONTIG(A_log, torch::kFloat32);
    CHECK_CUDA_CONTIG(dt_bias, torch::kFloat32);
    TORCH_CHECK(h.dim() == 2 && h.size(0) > 0 && h.size(1) > 0 && a.dim() == 2 && a.size(0) > 0,
                "dn_gates: h must be [M, H] and a [VH, H], all positive");
    const int64_t M = h.size(0), H = h.size(1), VH = a.size(0);
    TORCH_CHECK(a.size(1) == H && b.dim() == 2 && b.size(0) == VH && b.size(1) == H && A_log.numel() == VH &&
                    dt_bias.numel() == VH,
                "dn_gates: a, b must be [VH, H] and A_log, dt_bias [VH]");
    for (const torch::Tensor* t : {&a, &b, &A_log, &dt_bias})
        TORCH_CHECK(t->device() == h.device(), "all tensors must be on the same device");
    check_int(M, "M");
    TORCH_CHECK(M <= 65535, "M out of range: one launch grid row per token row, at most 65535, got ", M);
    check_int(H, "H");
    check_int(2 * VH, "2 VH");
    const at::cuda::CUDAGuard guard(h.device());
    auto f = h.options().dtype(torch::kFloat32);
    auto beta = torch::empty({M, VH}, f), decay = torch::empty({M, VH}, f);
    launch_dn_gates(HP(h), a.data_ptr<float>(), b.data_ptr<float>(), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
                    (int)M, (int)VH, (int)H, beta.data_ptr<float>(), decay.data_ptr<float>(),
                    at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {beta, decay};
}

// The rows' slots [M] int64 against a per-slot buffer [NS, ...]. The buffer is written in place at the slot, so the
// range is always checked here (a reference op: the copy and the sync cost nothing that matters).
static void dn_check_slot(const torch::Tensor& slot, int64_t M, const torch::Tensor& per_slot) {
    CHECK_CUDA_CONTIG(slot, torch::kInt64);
    TORCH_CHECK(slot.dim() == 1 && slot.size(0) == M, "slot must be [M]");
    TORCH_CHECK(slot.device() == per_slot.device(), "all tensors must be on the same device");
    const int64_t mn = slot.min().item<int64_t>(), mx = slot.max().item<int64_t>();
    TORCH_CHECK(mn >= 0 && mx < per_slot.size(0), "slot values [", mn, ", ", mx, "] outside [0, ", per_slot.size(0), ")");
}

// pre [M, C] fp16 (the qkv projection, C = 2 KH DK + VH DV); w [C, CK] fp32; win [NS, C, CK - 1] fp32, updated in
// place; slot [M] int64 -> [M, C] fp32: SiLU(conv), q and k L2-normalised per key head, q also / sqrt(DK)
torch::Tensor dn_conv(torch::Tensor pre, torch::Tensor w, torch::Tensor win, torch::Tensor slot, int64_t key_heads,
                      int64_t key_dim, int64_t value_heads, int64_t value_dim) {
    CHECK_CUDA_CONTIG(pre, torch::kHalf);
    CHECK_CUDA_CONTIG(w, torch::kFloat32);
    CHECK_CUDA_CONTIG(win, torch::kFloat32);
    TORCH_CHECK(pre.dim() == 2 && pre.size(0) > 0 && w.dim() == 2 && win.dim() == 3 && win.size(0) > 0,
                "dn_conv: pre [M, C], w [C, CK], win [NS, C, CK - 1]");
    TORCH_CHECK(key_heads > 0 && key_dim > 0 && value_heads > 0 && value_dim > 0, "dn_conv: heads and widths > 0");
    const int64_t M = pre.size(0), C = pre.size(1), CK = w.size(1);
    check_int(M, "M");
    TORCH_CHECK(M <= 65535, "M out of range: one launch grid row per token row, at most 65535, got ", M);
    check_int(C, "C");
    check_int(key_heads, "KH");
    check_int(key_dim, "DK");
    check_int(value_heads, "VH");
    check_int(value_dim, "DV");
    TORCH_CHECK(C == 2 * key_heads * key_dim + value_heads * value_dim, "dn_conv: C must be 2 KH DK + VH DV");
    TORCH_CHECK(w.size(0) == C && win.size(1) == C && win.size(2) == CK - 1, "dn_conv: w / win shape");
    TORCH_CHECK(w.device() == pre.device() && win.device() == pre.device(), "all tensors must be on the same device");
    dn_check_slot(slot, M, win);
    const at::cuda::CUDAGuard guard(pre.device());
    auto out = torch::empty({M, C}, pre.options().dtype(torch::kFloat32));
    const bool ok = launch_dn_conv(HP(pre), w.data_ptr<float>(), win.data_ptr<float>(), slot.data_ptr<int64_t>(),
                                   out.data_ptr<float>(), (int)M, (int)key_heads, (int)key_dim, (int)value_heads,
                                   (int)value_dim, (int)CK, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(ok, "dn_conv: the conv kernel must have 2 to 8 taps, got ", CK);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// c [M, C] fp32 (dn_conv's output); beta, decay [M, VH] fp32; S [NS, VH, DK, DV] fp32, updated in place; slot [M]
// int64 -> [M, VH DV] fp32: the state read with q after each token's decay and rank-1 write. pos0 >= 0: the rows are
// one slot at positions pos0, pos0 + 1, .. (the engine's rows_contiguous_ pass) and the launcher's selection runs, as
// the engine's (a pass of at least dn_chunk_rows rows takes the chunked kernel); pos0 < 0: the serial kernel. chunk
// > 0 forces the chunked kernel at that chunk length (16 or 32; pos0 >= 0), the tests' and the A/B's handle.
torch::Tensor dn_step(torch::Tensor c, torch::Tensor beta, torch::Tensor decay, torch::Tensor S, torch::Tensor slot,
                      int64_t key_heads, int64_t pos0, int64_t chunk) {
    CHECK_CUDA_CONTIG(c, torch::kFloat32);
    CHECK_CUDA_CONTIG(beta, torch::kFloat32);
    CHECK_CUDA_CONTIG(decay, torch::kFloat32);
    CHECK_CUDA_CONTIG(S, torch::kFloat32);
    TORCH_CHECK(c.dim() == 2 && c.size(0) > 0 && S.dim() == 4 && S.numel() > 0 && key_heads > 0,
                "dn_step: c [M, C], S [NS, VH, DK, DV], key_heads > 0");
    const int64_t M = c.size(0), VH = S.size(1), DK = S.size(2), DV = S.size(3);
    check_int(M, "M");
    TORCH_CHECK(M <= 65535, "M out of range: one launch grid row per token row, at most 65535, got ", M);
    check_int(c.size(1), "C");
    check_int(VH, "VH");
    check_int(DK, "DK");
    check_int(DV, "DV");
    check_int(key_heads, "KH");
    TORCH_CHECK(c.size(1) == 2 * key_heads * DK + VH * DV, "dn_step: C must be 2 KH DK + VH DV");
    TORCH_CHECK(beta.dim() == 2 && beta.size(0) == M && beta.size(1) == VH && decay.sizes() == beta.sizes(),
                "dn_step: beta and decay must be [M, VH]");
    for (const torch::Tensor* t : {&beta, &decay, &S})
        TORCH_CHECK(t->device() == c.device(), "all tensors must be on the same device");
    dn_check_slot(slot, M, S);
    // on the 64-bit values, before the (int) casts below: 2^32 + 16 must not narrow to 16
    TORCH_CHECK(chunk == 0 || chunk == 16 || chunk == 32, "dn_step: chunk must be 0, 16 or 32, got ", chunk);
    TORCH_CHECK(chunk == 0 || pos0 >= 0, "dn_step: a forced chunk length needs the rows' positions (pos0 >= 0)");
    if (pos0 >= 0)
        TORCH_CHECK(slot.min().item<int64_t>() == slot.max().item<int64_t>(),
                    "dn_step: pos0 >= 0 needs every row on one slot");
    const at::cuda::CUDAGuard guard(c.device());
    auto out = torch::empty({M, VH * DV}, c.options());
    torch::Tensor pos;
    // the kernel reads pos[0] only (the rows are consecutive by contract): one element, so no pos0 + M to overflow
    if (pos0 >= 0) pos = torch::full({1}, pos0, slot.options());
    const int64_t* pp = pos0 >= 0 ? pos.data_ptr<int64_t>() : nullptr;
    const bool ok = chunk > 0
        ? launch_dn_step_chunked(c.data_ptr<float>(), beta.data_ptr<float>(), decay.data_ptr<float>(),
                                 S.data_ptr<float>(), slot.data_ptr<int64_t>(), pp, out.data_ptr<float>(), (int)M,
                                 (int)key_heads, (int)DK, (int)VH, (int)DV, (int)chunk,
                                 at::cuda::getCurrentCUDAStream())
        : launch_dn_step(c.data_ptr<float>(), beta.data_ptr<float>(), decay.data_ptr<float>(), S.data_ptr<float>(),
                         slot.data_ptr<int64_t>(), pp, out.data_ptr<float>(), (int)M, (int)key_heads, (int)DK,
                         (int)VH, (int)DV, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(ok, chunk > 0 ? "dn_step: the chunked kernel refused the geometry or the chunk length"
                              : "dn_step: VH must be a multiple of KH and one warp of columns must fit the block's "
                                "shared memory");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// The chunk length of dn_step's chunked path on the current device (0: no chunked path for the geometry)
int64_t dn_chunk_rows_op(int64_t key_heads, int64_t key_dim, int64_t value_heads, int64_t value_dim) {
    for (const int64_t v : {key_heads, key_dim, value_heads, value_dim}) check_int(v, "dn_chunk_rows");
    return dn_chunk_rows((int)key_heads, (int)key_dim, (int)value_heads, (int)value_dim);
}

// The state columns one dn_step block holds on the current device (0: dn_step refuses the geometry); DV / this,
// rounded up, is the tile count per value head (tests/test_q35_deltanet.py: more than one tile).
int64_t dn_step_tile_op(int64_t key_heads, int64_t key_dim, int64_t value_heads, int64_t value_dim) {
    for (const int64_t v : {key_heads, key_dim, value_heads, value_dim}) check_int(v, "dn_step_tile");
    return dn_step_tile((int)key_heads, (int)key_dim, (int)value_heads, (int)value_dim);
}

// x [M, VH DV] fp32 (dn_step's output), z [M, VH DV] fp16, gain [DV] fp32 -> fp16 [M, VH DV]: RMSNorm per value head
// times the gain, times SiLU(z)
torch::Tensor dn_gated_norm(torch::Tensor x, torch::Tensor z, torch::Tensor gain, double eps) {
    CHECK_CUDA_CONTIG(x, torch::kFloat32);
    CHECK_CUDA_CONTIG(z, torch::kHalf);
    CHECK_CUDA_CONTIG(gain, torch::kFloat32);
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && gain.dim() == 1 && gain.size(0) > 0,
                "dn_gated_norm: x [M, VH DV], gain [DV]");
    const int64_t M = x.size(0), DV = gain.size(0), VH = x.size(1) / DV;
    TORCH_CHECK(VH > 0 && VH * DV == x.size(1) && z.sizes() == x.sizes(), "dn_gated_norm: x and z must be [M, VH DV]");
    TORCH_CHECK(z.device() == x.device() && gain.device() == x.device(), "all tensors must be on the same device");
    check_int(M, "M");
    TORCH_CHECK(M <= 65535, "M out of range: one launch grid row per token row, at most 65535, got ", M);
    check_int(x.size(1), "VH DV");
    const at::cuda::CUDAGuard guard(x.device());
    auto o = torch::empty_like(z);
    launch_dn_gated_norm(x.data_ptr<float>(), HP(z), gain.data_ptr<float>(),
                         reinterpret_cast<__half*>(o.data_ptr<at::Half>()), (int)M, (int)VH, (int)DV, (float)eps,
                         at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attn_gate", &attn_gate, "att * sigmoid(g) elementwise, fp16 (qwen3_5_moe attention output gate)");
    m.def("dn_gates", &dn_gates, "Gated DeltaNet: beta = sigmoid(h . b), decay = exp(-exp(A_log) softplus(h . a + dt_bias))",
          py::arg("h"), py::arg("a"), py::arg("b"), py::arg("A_log"), py::arg("dt_bias"));
    m.def("dn_conv", &dn_conv, "Gated DeltaNet: causal conv on the slot's window + SiLU, q / k L2 norm (window in place)",
          py::arg("pre"), py::arg("w"), py::arg("win"), py::arg("slot"), py::arg("key_heads"), py::arg("key_dim"),
          py::arg("value_heads"), py::arg("value_dim"));
    m.def("dn_step", &dn_step, "Gated DeltaNet: decay, rank-1 write and read of the slot's state, row by row (in place)",
          py::arg("c"), py::arg("beta"), py::arg("decay"), py::arg("S"), py::arg("slot"), py::arg("key_heads"),
          py::arg("pos0") = -1, py::arg("chunk") = 0);
    m.def("dn_chunk_rows", &dn_chunk_rows_op, "Gated DeltaNet: the chunk length of dn_step's chunked path (0: none)",
          py::arg("key_heads"), py::arg("key_dim"), py::arg("value_heads"), py::arg("value_dim"));
    m.def("dn_step_tile", &dn_step_tile_op, "Gated DeltaNet: state columns per dn_step block on the current device (0: refused)",
          py::arg("key_heads"), py::arg("key_dim"), py::arg("value_heads"), py::arg("value_dim"));
    m.def("dn_gated_norm", &dn_gated_norm, "Gated DeltaNet: RMSNorm per value head (fp32 gain) times SiLU(z), fp16",
          py::arg("x"), py::arg("z"), py::arg("gain"), py::arg("eps"));
    m.def("moe_route", &moe_route, "MoE routing: fp32 logits, softmax, top-k (ties -> lowest index), optional renorm");
    m.def("gate_sigmoid", &gate_sigmoid, "sigmoid(h . g) per row (shared-expert gate)");
    m.def("mla_cache_write", &mla_cache_write, "MLA: write normed latent + rotated rope key at (slot, pos)");
    m.def("mla_attention", &mla_attention, "MLA attention over the latent cache, absorbed kv_b (graph-safe)");
    m.def("layer_norm", &layer_norm, "LayerNorm with bias (fp16), one block per row: batch-invariant", py::arg("x"),
          py::arg("w"), py::arg("b"), py::arg("eps"));
    m.def("gelu_erf", &gelu_erf, "exact (erf) GELU, fp16", py::arg("x"));
    m.def("rms_norm", &rms_norm, "RMSNorm (fp16), one block per row: batch-invariant", py::arg("x"), py::arg("w"),
          py::arg("eps"));
    m.def("moe_gate_up", &moe_gate_up, "Grouped W4 expert gate/up GEMV with SiLU*up (decode / verify)");
    m.def("moe_down", &moe_down, "Grouped W4 expert down GEMV (decode / verify)");
    m.def("moe_combine", &moe_combine, "Deterministic weighted combine of expert outputs per row (fp32, in place)");
    m.def("decode_attention", &decode_attention, "Per-row (slot, position) GQA attention over an FP16 KV cache (graph-safe)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("slot"), py::arg("pos"), py::arg("scale"),
          py::arg("window") = 0, py::arg("softcap") = 0.0);
    m.def("prefill_attention_pa2", &prefill_attention_pa2,
          "PA2 tiled causal prefill attention of one slot's consecutive rows (the engine's launcher; refusals raise)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("slot"), py::arg("start"), py::arg("scale"),
          py::arg("window") = 0, py::arg("softcap") = 0.0);
    m.def("quantize_per_token", &quantize_per_token, "Dynamic INT8 quantization, one scale per 64-wide chunk", py::arg("x"),
          py::arg("rotate") = false);
    m.def("qlinear_q", &qlinear_q, "Group-quantized DP4A linear on pre-quantized activations",
          py::arg("a"), py::arg("xs"), py::arg("asum"), py::arg("qweight"), py::arg("scales"),
          py::arg("offsets") = py::none(), py::arg("bias") = py::none(), py::arg("bits") = 4, py::arg("group") = 128);
    m.def("qlinear", &qlinear, "Group-quantized DP4A linear (fp16 in / fp16 out)",
          py::arg("x"), py::arg("qweight"), py::arg("scales"), py::arg("offsets") = py::none(),
          py::arg("bias") = py::none(), py::arg("bits") = 4, py::arg("group") = 128, py::arg("rotate") = false);
}
