// N5 P5 (f32 weight rows, the .cbin feature f32_norms): the native build's kernels on a case file, for
// tests/test_q35_f32_weights.py. The test writes the inputs, this driver launches every kernel once on the fp16 rows
// and once on the fp32 rows and writes the outputs back; the test compares them with the torch extension's (the same
// .cu, another nvcc command line) and with its own fp64 / torch references. No judgement here: bytes in, bytes out.
//   make build/test_q35_f32 && build/test_q35_f32 IN OUT
// IN:  int32 M K E k S NH KVH D R L NS | float eps | x [M, K] f16 | gain [K] f16, f32 | router [E, K] f16, f32 |
//      gate [K] f16, f32 | q [S, NH, D] k [S, KVH, D] v [S, KVH, D] f16 | cos, sin [L, D] f16, f32 |
//      cos, sin [L, R] f16, f32 | qn, kn [D] f16, f32 | slot, pos [S] int64
// OUT: for rows in (f16, f32): norm [M, K] f16 | probs [M, E] f32, idx [M, k] i32, w [M, k] f32 | gate [M] f32 |
//      for kv1 in (0, 1): for kind in (full, partial, norm): qo [S, NH, D] kc [NS, KVH, L, D] vc [NS, KVH, L, D] f16
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "engine_internal.h"

#undef CK  // engine_internal.h's throws; this standalone driver prints and exits
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

static std::vector<char> g_in;
static size_t g_at = 0;
static FILE* g_out = nullptr;

template <class T> static T* take(size_t n) {  // the next n values of the case file, on the device
    if (g_at + n * sizeof(T) > g_in.size()) { printf("case file too short\n"); exit(1); }
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T) + 16));
    CK(cudaMemcpy(p, g_in.data() + g_at, n * sizeof(T), cudaMemcpyHostToDevice));
    g_at += n * sizeof(T);
    return p;
}
template <class T> static T* zeros(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T) + 16));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T> static T* copy(const T* src, size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T) + 16));
    CK(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyDeviceToDevice));
    return p;
}
template <class T> static void put(T* d, size_t n) {  // device -> the output file, then freed
    std::vector<T> h(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    if (fwrite(h.data(), sizeof(T), n, g_out) != n) { printf("write failed\n"); exit(1); }
    CK(cudaFree(d));
}

int main(int argc, char** argv) {
    if (argc != 3) { printf("usage: test_q35_f32 IN OUT\n"); return 2; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { printf("cannot read %s\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    g_in.resize((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    if (fread(g_in.data(), 1, g_in.size(), f) != g_in.size()) { printf("short read\n"); return 1; }
    fclose(f);
    g_out = fopen(argv[2], "wb");
    if (!g_out) { printf("cannot write %s\n", argv[2]); return 1; }
    int dims[11];
    float eps;
    if (g_in.size() < sizeof(dims) + sizeof(eps)) { printf("case file too short\n"); return 1; }
    memcpy(dims, g_in.data(), sizeof(dims));
    memcpy(&eps, g_in.data() + sizeof(dims), sizeof(eps));
    g_at = sizeof(dims) + sizeof(eps);
    const int M = dims[0], K = dims[1], E = dims[2], k = dims[3], S = dims[4], NH = dims[5], KVH = dims[6], D = dims[7],
              R = dims[8], L = dims[9], NS = dims[10];
    const __half* x = take<__half>((size_t)M * K);
    const __half* gain16 = take<__half>(K);
    const float* gain32 = take<float>(K);
    const __half* router16 = take<__half>((size_t)E * K);
    const float* router32 = take<float>((size_t)E * K);
    const __half* gate16 = take<__half>(K);
    const float* gate32 = take<float>(K);
    const size_t qn_ = (size_t)S * NH * D, kn_ = (size_t)S * KVH * D, cn = (size_t)NS * KVH * L * D;
    const __half* q = take<__half>(qn_);
    const __half* kk = take<__half>(kn_);
    const __half* v = take<__half>(kn_);
    const __half* cos16 = take<__half>((size_t)L * D);
    const __half* sin16 = take<__half>((size_t)L * D);
    const float* cos32 = take<float>((size_t)L * D);
    const float* sin32 = take<float>((size_t)L * D);
    const __half* pcos16 = take<__half>((size_t)L * R);
    const __half* psin16 = take<__half>((size_t)L * R);
    const float* pcos32 = take<float>((size_t)L * R);
    const float* psin32 = take<float>((size_t)L * R);
    const __half* qn16 = take<__half>(D);
    const __half* kn16 = take<__half>(D);
    const float* qn32 = take<float>(D);
    const float* kn32 = take<float>(D);
    const int64_t* slot = take<int64_t>(S);
    const int64_t* pos = take<int64_t>(S);
    if (g_at != g_in.size()) { printf("case file has %zu trailing bytes\n", g_in.size() - g_at); return 1; }
    for (int f32 = 0; f32 < 2; ++f32) {
        __half* y = zeros<__half>((size_t)M * K);
        if (f32) launch_rms_norm(x, gain32, y, M, K, eps, 0);
        else launch_rms_norm(x, gain16, y, M, K, eps, 0);
        put(y, (size_t)M * K);
        float* probs = zeros<float>((size_t)M * E);
        int* idx = zeros<int>((size_t)M * k);
        float* w = zeros<float>((size_t)M * k);
        const bool ok = f32 ? launch_moe_route(x, router32, M, E, K, k, false, 1.f, probs, idx, w, 0)
                            : launch_moe_route(x, router16, M, E, K, k, false, 1.f, probs, idx, w, 0);
        if (!ok) { printf("launch_moe_route refused E = %d, k = %d\n", E, k); return 1; }
        put(probs, (size_t)M * E);
        put(idx, (size_t)M * k);
        put(w, (size_t)M * k);
        float* sg = zeros<float>(M);
        if (f32) launch_gate_sigmoid(x, gate32, M, K, sg, 0);
        else launch_gate_sigmoid(x, gate16, M, K, sg, 0);
        put(sg, M);
        for (int kv1 = 0; kv1 < 2; ++kv1)
            for (int kind = 0; kind < 3; ++kind) {  // full width; partial (R of D: fp16 as GPT-NeoX, fp32 with the head norm); head norm + full width
                __half* qo = zeros<__half>(qn_);
                __half* kc = zeros<__half>(cn);
                __half* vc = zeros<__half>(cn);
                __half* qw = copy(q, qn_);  // the norm writer normalises its inputs in place (the partial one only reads them)
                __half* kw = copy(kk, kn_);
                if (kind == 0 && f32) launch_rope_kv_f32(q, kk, v, cos32, sin32, slot, pos, qo, kc, vc, S, NH, KVH, D, L, kv1, 0);
                else if (kind == 0) (kv1 ? launch_rope_kv_kv1 : launch_rope_kv)(q, kk, v, cos16, sin16, slot, pos, qo, kc, vc, S, NH, KVH, D, L, 0);
                else if (kind == 1 && f32) launch_rope_kv_norm_f32(qw, kw, v, qn32, kn32, eps, pcos32, psin32, slot, pos, qo, kc, vc, S, NH, KVH, D, R, L, kv1, 0);
                else if (kind == 1) launch_rope_kv_partial(qw, kw, v, pcos16, psin16, slot, pos, qo, kc, vc, S, NH, KVH, D, R, L, kv1, 0);
                else if (f32) launch_rope_kv_norm_f32(qw, kw, v, qn32, kn32, eps, cos32, sin32, slot, pos, qo, kc, vc, S, NH, KVH, D, D, L, kv1, 0);
                else (kv1 ? launch_rope_kv_norm_kv1 : launch_rope_kv_norm)(qw, kw, v, qn16, kn16, eps, cos16, sin16, slot, pos, qo, kc, vc, S, NH, KVH, D, L, 0);
                CK(cudaGetLastError());
                put(qo, qn_);
                put(kc, cn);
                put(vc, cn);
                CK(cudaFree(qw));
                CK(cudaFree(kw));
            }
    }
    if (fclose(g_out) != 0) { printf("write failed\n"); return 1; }
    printf("test_q35_f32: ok\n");
    return 0;
}
