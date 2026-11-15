// CPU W4A8 linear (AVX2 + OpenMP) for layers / MoE experts that do not fit in VRAM: computing them where the weights
// live (DDR4) beats copying them over PCIe 3.0 x8 (~6 GB/s) every step. The kernels themselves are in cpu_moe.cpp,
// shared with the native runtime (bit-identical results in both builds); this file is the PyTorch binding.
//
// Weight layout (per output row n, per 32-k block): 16 bytes, byte j = q[k0+j] | q[k0+16+j] << 4, so
// (bytes & 0x0F) gives k0..k15 and (bytes >> 4) gives k16..k31 -> one 32-byte vector in k order for vpmaddubsw
// (unsigned weights x signed activations; max |pair sum| = 2*15*127, no int16 saturation).
#include <torch/extension.h>
#include <omp.h>

#include "cpu_moe.h"

#define CHECK_CPU_CONTIG(t, dt) \
    TORCH_CHECK(!(t).is_cuda(), #t " must be a CPU tensor"); \
    TORCH_CHECK((t).is_contiguous(), #t " must be contiguous"); \
    TORCH_CHECK((t).scalar_type() == (dt), #t " has wrong dtype")

// x [M, K] float32 -> (a [M, K] int8, xs [M, K/64] float32): one scale per 64-wide chunk, q = rn(x * 127 / amax)
std::vector<torch::Tensor> cpu_quantize_per_token(torch::Tensor x) {
    CHECK_CPU_CONTIG(x, torch::kFloat32);
    TORCH_CHECK(x.dim() == 2 && x.size(1) % 64 == 0, "x must be [M, K] with K % 64 == 0");
    const int64_t M = x.size(0), K = x.size(1);
    auto a = torch::empty({M, K}, x.options().dtype(torch::kInt8));
    auto xs = torch::empty({M, K / 64}, x.options());
    cm_quantize(x.data_ptr<float>(), M, K, a.data_ptr<int8_t>(), xs.data_ptr<float>());
    return {a, xs};
}

// scales / offsets fp16 [N, K/group]; an empty offsets tensor means symmetric (offset = -8 * scale)
static W4Cpu w4(torch::Tensor w, torch::Tensor scales, torch::Tensor offsets, int64_t group) {
    CHECK_CPU_CONTIG(w, torch::kUInt8);
    CHECK_CPU_CONTIG(scales, torch::kFloat16);
    CHECK_CPU_CONTIG(offsets, torch::kFloat16);
    const int64_t N = w.size(0), K = w.size(1) * 2;
    TORCH_CHECK(group > 0 && K % 64 == 0 && group % 64 == 0 && K % group == 0 && group <= 256,
                "K and group must be multiples of 64, group <= 256 (int16 accumulation bound)");
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == N && scales.size(1) == K / group &&
                (offsets.numel() == 0 || offsets.sizes() == scales.sizes()), "scales/offsets must be [N, K/group]");
    return W4Cpu{w.data_ptr<uint8_t>(), (const uint16_t*)scales.data_ptr<at::Half>(),
                 offsets.numel() ? (const uint16_t*)offsets.data_ptr<at::Half>() : nullptr, N, K, group};
}

// a [M, K] int8, xs [M, K/64] f32, w [N, K/2] u8, scales/offsets [N, K/group] f32, bias [N] f32 (optional) -> y [M, N] f32
torch::Tensor cpu_qlinear(torch::Tensor a, torch::Tensor xs, torch::Tensor w, torch::Tensor scales,
                          torch::Tensor offsets, c10::optional<torch::Tensor> bias, int64_t group) {
    CHECK_CPU_CONTIG(a, torch::kInt8);
    CHECK_CPU_CONTIG(xs, torch::kFloat32);
    const W4Cpu L = w4(w, scales, offsets, group);
    const int64_t M = a.size(0);
    TORCH_CHECK(M >= 1 && M <= 64, "M must be in 1..64");
    TORCH_CHECK(a.size(1) == L.K && xs.dim() == 2 && xs.size(0) == M && xs.size(1) == L.K / 64, "a / xs shape");
    const float* bias_p = nullptr;
    if (bias.has_value()) {
        CHECK_CPU_CONTIG(*bias, torch::kFloat32);
        TORCH_CHECK(bias->numel() == L.N, "bias must have N entries");
        bias_p = bias->data_ptr<float>();
    }
    auto y = torch::empty({M, L.N}, xs.options());
    cm_qlinear(a.data_ptr<int8_t>(), xs.data_ptr<float>(), M, L, bias_p, y.data_ptr<float>());
    return y;
}

// One MoE expert on rows of h [M, H] f32, accumulated into out [M, H] f32 with per-row weights (see cpu_moe.h)
void cpu_moe_expert(torch::Tensor h, torch::Tensor rows, torch::Tensor wts, torch::Tensor gw, torch::Tensor gs,
                    torch::Tensor go, torch::Tensor uw, torch::Tensor us, torch::Tensor uo, torch::Tensor dw,
                    torch::Tensor ds, torch::Tensor dof, int64_t group, torch::Tensor out) {
    CHECK_CPU_CONTIG(h, torch::kFloat32);
    CHECK_CPU_CONTIG(out, torch::kFloat32);
    CHECK_CPU_CONTIG(rows, torch::kInt64);
    CHECK_CPU_CONTIG(wts, torch::kFloat32);
    TORCH_CHECK(h.sizes() == out.sizes() && rows.numel() == wts.numel(), "shapes");
    const int64_t* rp = rows.data_ptr<int64_t>();
    for (int64_t i = 0; i < rows.numel(); ++i) TORCH_CHECK(rp[i] >= 0 && rp[i] < h.size(0), "row index out of range");
    const W4Cpu G = w4(gw, gs, go, group), U = w4(uw, us, uo, group), D = w4(dw, ds, dof, group);
    TORCH_CHECK(G.K == h.size(1) && D.N == h.size(1) && U.N == G.N && D.K == G.N, "expert shapes");
    cm_expert_accumulate(h.data_ptr<float>(), h.size(1), rows.data_ptr<int64_t>(), rows.numel(),
                         wts.data_ptr<float>(), G, U, D, out.data_ptr<float>());
}

// experts[e] = the 9 tensors of moe_expert (gate, up, down: w, scales, offsets); rows[e] / wts[e] as moe_expert's.
// The experts in one parallel region, combined in list order: the bytes of moe_expert per expert in that order.
bool cpu_moe_experts_rows(torch::Tensor h, std::vector<std::vector<torch::Tensor>> experts,
                          std::vector<torch::Tensor> rows, std::vector<torch::Tensor> wts, int64_t group,
                          torch::Tensor out) {
    CHECK_CPU_CONTIG(h, torch::kFloat32);
    CHECK_CPU_CONTIG(out, torch::kFloat32);
    TORCH_CHECK(h.dim() == 2 && h.sizes() == out.sizes() && rows.size() == experts.size() &&
                wts.size() == experts.size(), "shapes");
    // every expert reads the h of the call: an out that overlaps h would differ from sequential moe_expert calls
    const float *h0 = h.data_ptr<float>(), *o0 = out.data_ptr<float>();
    TORCH_CHECK(h0 + h.numel() <= o0 || o0 + out.numel() <= h0, "h and out must not overlap");
    std::vector<W4Cpu> lin;
    std::vector<int64_t> r, off{0};
    std::vector<float> w;
    for (size_t e = 0; e < experts.size(); ++e) {
        const auto& P = experts[e];
        TORCH_CHECK(P.size() == 9, "an expert is 9 tensors");
        CHECK_CPU_CONTIG(rows[e], torch::kInt64);
        CHECK_CPU_CONTIG(wts[e], torch::kFloat32);
        TORCH_CHECK(rows[e].numel() == wts[e].numel(), "rows / wts");
        for (int i = 0; i < 3; ++i) lin.push_back(w4(P[3 * i], P[3 * i + 1], P[3 * i + 2], group));
        const W4Cpu *G = &lin[3 * e], *U = G + 1, *D = G + 2;
        TORCH_CHECK(G->K == h.size(1) && D->N == h.size(1) && U->N == G->N && U->K == G->K && D->K == G->N,
                    "expert shapes");
        for (int64_t i = 0; i < rows[e].numel(); ++i) {
            const int64_t v = rows[e].data_ptr<int64_t>()[i];
            TORCH_CHECK(v >= 0 && v < h.size(0), "row index out of range");
            r.push_back(v);
            w.push_back(wts[e].data_ptr<float>()[i]);
        }
        off.push_back((int64_t)r.size());
    }
    std::vector<const W4Cpu*> ex;
    for (const auto& L : lin) ex.push_back(&L);
    return cm_experts_accumulate_rows(h.data_ptr<float>(), h.size(1), (int)experts.size(), ex.data(), r.data(),
                                      w.data(), off.data(), out.data_ptr<float>());
}

// GPU W4 layout -> CPU layout (same as runtime/qlinear.py to_cpu_layout, done in C++ by both runtimes).
// symmetric=true: offsets must equal -8 * scale everywhere (checked) and are returned empty (not stored)
std::vector<torch::Tensor> cpu_to_cpu_layout(torch::Tensor qweight, torch::Tensor scales, torch::Tensor offsets,
                                             int64_t group, bool symmetric) {
    CHECK_CPU_CONTIG(qweight, torch::kInt32);
    CHECK_CPU_CONTIG(scales, torch::kFloat16);
    CHECK_CPU_CONTIG(offsets, torch::kFloat16);
    TORCH_CHECK(qweight.dim() == 2 && group > 0 && (qweight.size(0) * 8) % group == 0,
                "qweight must be [K/8, N] and group must be positive and divide K");
    const int64_t K = qweight.size(0) * 8, N = qweight.size(1), G = K / group;
    // both are read as G * N fp16 values (red-team 15.1: an undersized tensor was read past its end)
    TORCH_CHECK(scales.dim() == 2 && scales.size(0) == G && scales.size(1) == N && offsets.sizes() == scales.sizes(),
                "scales/offsets must be [K/group, N]");
    const uint16_t* of = (const uint16_t*)offsets.data_ptr<at::Half>();
    TORCH_CHECK(!symmetric || cm_offsets_symmetric((const uint16_t*)scales.data_ptr<at::Half>(), of, G * N),
                "offsets are not -8 * scale");
    auto w = torch::empty({N, K / 2}, qweight.options().dtype(torch::kUInt8));
    auto s = torch::empty({N, G}, qweight.options().dtype(torch::kFloat16));
    auto o = torch::empty({symmetric ? 0 : N, symmetric ? 0 : G}, qweight.options().dtype(torch::kFloat16));
    cm_to_cpu_layout(qweight.data_ptr<int32_t>(), (const uint16_t*)scales.data_ptr<at::Half>(), of, K, N, group,
                     w.data_ptr<uint8_t>(), (uint16_t*)s.data_ptr<at::Half>(),
                     symmetric ? nullptr : (uint16_t*)o.data_ptr<at::Half>());
    return {w, s, o};
}

bool cpu_offsets_symmetric(torch::Tensor scales, torch::Tensor offsets) {
    CHECK_CPU_CONTIG(scales, torch::kFloat16);
    CHECK_CPU_CONTIG(offsets, torch::kFloat16);
    TORCH_CHECK(scales.sizes() == offsets.sizes(), "shapes");
    return cm_offsets_symmetric((const uint16_t*)scales.data_ptr<at::Half>(),
                                (const uint16_t*)offsets.data_ptr<at::Half>(), scales.numel());
}

int64_t cpu_num_threads() { return omp_get_max_threads(); }
void cpu_set_threads(int64_t n) { omp_set_num_threads((int)n); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_per_token", &cpu_quantize_per_token, "Per-token INT8 quantization (CPU)");
    m.def("qlinear", &cpu_qlinear, "W4A8 linear on the CPU (AVX2 + OpenMP)", py::arg("a"), py::arg("xs"),
          py::arg("w"), py::arg("scales"), py::arg("offsets"), py::arg("bias") = py::none(), py::arg("group") = 128);
    m.def("moe_expert", &cpu_moe_expert, "One MoE expert on rows of h, accumulated into out (CPU W4A8)");
    m.def("moe_experts_rows", &cpu_moe_experts_rows, "MoE experts of one layer call, in parallel, combined in order");
    m.def("to_cpu_layout", &cpu_to_cpu_layout, "GPU W4 packing -> CPU kernel layout", py::arg("qweight"),
          py::arg("scales"), py::arg("offsets"), py::arg("group"), py::arg("symmetric") = false);
    m.def("offsets_symmetric", &cpu_offsets_symmetric, "every offset == -8 * scale (fp16 [G, N] tensors)");
    m.def("num_threads", &cpu_num_threads);
    m.def("set_threads", &cpu_set_threads);
}
