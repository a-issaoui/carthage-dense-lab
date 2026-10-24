// LH1b prototype (2026-10-11): EXACT pruned-argmax LM head for one greedy row, on the REAL Qwen3-0.6B head (W4, group
// 64, K = 1024, [K/8][N] layout) and REAL final hidden states (results/step5/lh1: carthage-native dump, WikiText-2).
// Reference path = the engine's: launch_qlinear (qgemv2, NC = 2) -> fp16 logits -> launch_argmax (lowest index on ties).
// Pruned path:
//   K1 lh_prefix:  qgemv2_body's per-column math over the first GP groups only; stores per row the in-order sum of the
//                  complete slices (S_pre) and the accumulators of the slices that still own a tail group, plus the
//                  prefix value P; completes its block's best-P row with the IDENTICAL arithmetic -> one real logit.
//   K2 lh_thresh:  threshold c16 = the best of those real fp16 logits; activation tail norm and the rounding margin.
//   K3 lh_select:  per row, B = P + ||w_tail|| * ||a~_tail|| + margin >= every value the engine could compute for that
//                  row (Cauchy-Schwarz on the tail + a rounding-error bound); fp16 rounding is monotone, so
//                  fp16(B) < c16 proves the row is not the argmax. Survivors are completed exactly (same fma chain as
//                  qgemv2) and an atomic 64-bit max (value, lowest index) picks the argmax.
// Checks argmax == reference at every position, and times both paths (cold L2). Rule (docs/BACKLOG.md LH1b, written
// before the run): identical argmax at all positions AND median pruned path >= 30 us faster -> continue; else drop.
//   make build/lh1b_proto ; build/lh1b_proto <cbin> <dump dir with w0.bin w1.bin w2.bin> [GP=13]
#include "../../kernels/carthage_qlinear.cu"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

void launch_argmax(const __half* logits, int R, int V, int32_t* out, float* pv, int* pi, cudaStream_t st);
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

constexpr int LH_K = 1024, LH_G = 64, LH_NG = 16;  // the 0.6B head: 16 groups of 64; slice ty owns groups ty, ty + 8
constexpr int LH_MAXTAIL = 8;

// K1: grid N / 64 blocks of (32, GEMV_KS); NC = 2 (columns base + 32 i)
template <int GP>
__global__ void __launch_bounds__(32 * GEMV_KS) lh_prefix_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    float* __restrict__ part, float* __restrict__ P, float* __restrict__ cand_v, int* __restrict__ cand_i, int N) {
    constexpr int NC = 2, NT = LH_NG - GP;  // NT tail slices: GP - 8 .. 7
    const int base = blockIdx.x * 64 + threadIdx.x, ty = threadIdx.y;
    float acc[NC] = {0.f, 0.f};
    auto group = [&](int g, int i, float& ac) {  // qgemv2_body's per-group math for column base + 32 i (W4, MM = 1)
        const int col = base + 32 * i;
        const float sc = col < N ? __half2float(scales[(size_t)g * N + col]) : 0.f;
        const float of = col < N ? __half2float(offsets[(size_t)g * N + col]) : 0.f;
        const int w0 = g * 8, ch = g;
        int32_t wq[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t x = col < N ? qw[(size_t)(w0 + j) * N + col] : 0u;
            w4_unpack(x, wq[2 * j], wq[2 * j + 1]);
        }
        const int4* ap = reinterpret_cast<const int4*>(a + (size_t)ch * 16);
        const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[j], isum);
        ac = __fmaf_rn(xs[ch], __fmaf_rn(sc, (float)isum, __fmul_rn(of, (float)asum[ch])), ac);
    };
    for (int g = ty; g < GP; g += GEMV_KS)
#pragma unroll
        for (int i = 0; i < NC; ++i) group(g, i, acc[i]);
    __shared__ float red[GEMV_KS][64];
    __shared__ float sP[64];
    __shared__ int s_best;
    __shared__ float s_tail[GEMV_KS];
#pragma unroll
    for (int i = 0; i < NC; ++i) red[ty][threadIdx.x + 32 * i] = acc[i];
    __syncthreads();
    if (ty == 0) {
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int c = threadIdx.x + 32 * i, col = base + 32 * i;
            float v = 0.f;
            for (int t = 0; t < GP - 8; ++t) v += red[t][c];  // complete slices, in order (as qgemv2's final sum)
            float p = v;
            for (int t = GP - 8; t < GEMV_KS; ++t) p += red[t][c];
            sP[c] = col < N ? p : -INFINITY;
            if (col < N) {
                part[(size_t)col * (NT + 1)] = v;
                for (int t = 0; t < NT; ++t) part[(size_t)col * (NT + 1) + 1 + t] = red[GP - 8 + t][c];
                P[col] = p;
            }
        }
    }
    __syncthreads();
    if (ty == 0 && threadIdx.x == 0) {  // block best by P (lowest index on ties)
        int b = 0;
        for (int c = 1; c < 64; ++c) if (sP[c] > sP[b]) b = c;
        s_best = b;
    }
    __syncthreads();
    const int b = s_best, bl = b & 31, bi = b >> 5;
    if (ty >= GP - 8 && threadIdx.x == bl) {  // tail slices finish the best column's chain with their own group
        float ac = acc[bi];
        group(ty + 8, bi, ac);
        s_tail[ty] = ac;
    }
    __syncthreads();
    if (ty == 0 && threadIdx.x == 0) {
        const int col = blockIdx.x * 64 + b;
        float v = 0.f;
        for (int t = 0; t < GP - 8; ++t) v += red[t][b];
        for (int t = GP - 8; t < GEMV_KS; ++t) v += s_tail[t];
        cand_v[blockIdx.x] = col < N ? __half2float(__float2half(v)) : -INFINITY;
        cand_i[blockIdx.x] = col;
    }
}

// K2: one block of 1024 threads: threshold (best real candidate logit, lowest index on ties), ||a~_tail||, margin E
template <int GP>
__global__ void __launch_bounds__(1024) lh_thresh_kernel(const float* __restrict__ cand_v, const int* __restrict__ cand_i,
                                                         int nb, const int32_t* __restrict__ a,
                                                         const float* __restrict__ xs, float* __restrict__ thr,
                                                         unsigned long long* __restrict__ best_key) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ float s_a2[LH_NG], s_a1[LH_NG];
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < nb; i += 1024) {
        const float v = cand_v[i]; const int c = cand_i[i];
        if (v > bv || (v == bv && c < bi)) { bv = v; bi = c; }
    }
    sv[threadIdx.x] = bv; si[threadIdx.x] = bi;
    if (threadIdx.x < LH_NG) {  // per chunk: sum of |a| and sum of (xs a)^2 (64 int8 values per chunk)
        const int8_t* ab = reinterpret_cast<const int8_t*>(a) + threadIdx.x * 64;
        double s1 = 0, s2 = 0;
        for (int k = 0; k < 64; ++k) { s1 += abs((int)ab[k]); s2 += (double)ab[k] * ab[k]; }
        const double x = xs[threadIdx.x];
        s_a1[threadIdx.x] = (float)(x * s1);
        s_a2[threadIdx.x] = (float)(x * x * s2);
    }
    __syncthreads();
    for (int o = 512; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float v = sv[threadIdx.x + o]; const int c = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && c < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = c; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double ha2 = 0, e1 = 0;
        for (int c = GP; c < LH_NG; ++c) ha2 += s_a2[c];
        for (int c = 0; c < LH_NG; ++c) e1 += s_a1[c];
        thr[0] = sv[0];
        thr[1] = (float)(sqrt(ha2) * (1.0 + 1e-6));
        thr[2] = (float)(64.0 * 5.9604645e-8 * e1 * (1.0 + 1e-6));  // 2 x 32 u x sum_c xs_c sum |a| (see K3)
        best_key[0] = 0ull;
    }
}

__device__ __forceinline__ unsigned long long lh_key(float v, int n) {  // order: value, then LOWER index
    if (v == 0.f) v = 0.f;  // -0 == +0 as argmax's float compare
    uint32_t b = __float_as_uint(v);
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((unsigned long long)b << 32) | (0xffffffffu - (uint32_t)n);
}

// K3: one thread per row; tn = ||w_n[GP*64:]|| (precomputed), mx = max_g (15 |s_g| + |o_g|) (precomputed).
// Bound: |v_fp - v_real| <= 32 u sum_c xs_c (|s| |isum| + |o| |asum|) <= 32 u mx sum_c xs_c sum|a|, for P and v alike.
template <int GP>
__global__ void __launch_bounds__(256) lh_select_kernel(
    const int32_t* __restrict__ a, const float* __restrict__ xs, const int32_t* __restrict__ asum,
    const uint32_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ offsets,
    const float* __restrict__ part, const float* __restrict__ P, const float2* __restrict__ tnmx,
    const float* __restrict__ thr, unsigned long long* __restrict__ best_key, int* __restrict__ n_surv, int N) {
    constexpr int NT = LH_NG - GP;
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    const float c16 = thr[0];
    const float2 tm = tnmx[n];
    float B = P[n] + tm.x * thr[1] + tm.y * thr[2];
    B += fabsf(B) * 1e-6f + 1e-30f;
    if (__half2float(__float2half(B)) < c16) return;  // proven: fp16(v) <= fp16(B) < c16 <= max
    atomicAdd(n_surv, 1);
    float v = part[(size_t)n * (NT + 1)];
    for (int t = 0; t < NT; ++t) {  // slice GP - 8 + t finishes with its group GP + t, then joins the in-order sum
        const int g = GP + t;
        float ac = part[(size_t)n * (NT + 1) + 1 + t];
        const float sc = __half2float(scales[(size_t)g * N + n]), of = __half2float(offsets[(size_t)g * N + n]);
        int32_t wq[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) w4_unpack(qw[(size_t)(g * 8 + j) * N + n], wq[2 * j], wq[2 * j + 1]);
        const int4* ap = reinterpret_cast<const int4*>(a + (size_t)g * 16);
        const int4 a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
        const int32_t av[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) isum = __dp4a(av[j], wq[j], isum);
        ac = __fmaf_rn(xs[g], __fmaf_rn(sc, (float)isum, __fmul_rn(of, (float)asum[g])), ac);
        v += ac;
    }
    atomicMax(best_key, lh_key(__half2float(__float2half(v)), n));
}

// precompute per row: tail norm of the dequantised weights (fp64, rounded up) and the margin coefficient
template <int GP>
__global__ void lh_precompute_kernel(const uint32_t* qw, const __half* scales, const __half* offsets, float2* tnmx, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    double t2 = 0, mx = 0;
    for (int g = 0; g < LH_NG; ++g) {
        const double s = __half2float(scales[(size_t)g * N + n]), o = __half2float(offsets[(size_t)g * N + n]);
        mx = fmax(mx, 15.0 * fabs(s) + fabs(o));
        if (g < GP) continue;
        for (int j = 0; j < 8; ++j) {
            const uint32_t x = qw[(size_t)(g * 8 + j) * N + n];
            for (int b = 0; b < 8; ++b) { const double w = s * ((x >> (4 * b)) & 0xF) + o; t2 += w * w; }
        }
    }
    tnmx[n] = make_float2((float)(sqrt(t2) * (1.0 + 1e-6)), (float)(mx * (1.0 + 1e-6)));
}

__global__ void read_flush(const int4* p, size_t n, int* sink) {
    int4 acc = make_int4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int4 x = p[i]; acc.x ^= x.x; acc.y ^= x.y;
    }
    if (acc.x == 0x12345678 && acc.y == 1) *sink = 1;
}

static std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), {}); }
static size_t jnum(const std::string& h, size_t at, const char* key) { size_t i = h.find(key, at); return std::stoull(h.substr(h.find(':', i) + 1)); }

template <int GP>
static int run(const std::string& cbin, const std::string& dir) {
    const std::string f = slurp(cbin);
    uint64_t hl; memcpy(&hl, f.data() + 8, 8);
    const std::string h = f.substr(16, hl);
    size_t blob = 16 + hl; blob += (256 - blob % 256) % 256;
    auto tensor = [&](const char* name) { size_t i = h.find(std::string("\"") + name + "\""); return std::make_pair(blob + jnum(h, i, "\"offset\""), jnum(h, i, "\"nbytes\"")); };
    const int N = 151936, K = LH_K;
    auto [qo, qn] = tensor("lm_head.qweight"); auto [so, sn] = tensor("lm_head.scales"); auto [oo, on] = tensor("lm_head.offsets"); auto [no, nn] = tensor("final_norm");
    uint32_t* qw; __half *sc, *of, *nw;
    CK(cudaMalloc(&qw, qn)); CK(cudaMemcpy(qw, f.data() + qo, qn, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&sc, sn)); CK(cudaMemcpy(sc, f.data() + so, sn, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&of, on)); CK(cudaMemcpy(of, f.data() + oo, on, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&nw, nn)); CK(cudaMemcpy(nw, f.data() + no, nn, cudaMemcpyHostToDevice));
    const float eps = 1e-6f;
    constexpr int NT = LH_NG - GP;
    const int nb = N / 64 + (N % 64 != 0);
    float *part, *P, *cv, *thr, *pv; int *ci, *pi, *nsurv, *am; float2* tnmx; unsigned long long* key; __half *hx, *hy, *logits;
    int32_t *a, *asum; float* xs;
    CK(cudaMalloc(&part, (size_t)N * (NT + 1) * 4)); CK(cudaMalloc(&P, N * 4)); CK(cudaMalloc(&cv, nb * 4)); CK(cudaMalloc(&ci, nb * 4));
    CK(cudaMalloc(&thr, 16)); CK(cudaMalloc(&key, 8)); CK(cudaMalloc(&nsurv, 4)); CK(cudaMalloc(&tnmx, N * 8));
    CK(cudaMalloc(&pv, 64 * 64 * 4)); CK(cudaMalloc(&pi, 64 * 64 * 4)); CK(cudaMalloc(&am, 4)); CK(cudaMalloc(&logits, N * 2));
    CK(cudaMalloc(&hx, K * 2)); CK(cudaMalloc(&hy, K * 2)); CK(cudaMalloc(&a, K)); CK(cudaMalloc(&xs, 64)); CK(cudaMalloc(&asum, 64));
    lh_precompute_kernel<GP><<<(N + 255) / 256, 256>>>(qw, sc, of, tnmx, N);
    const size_t FL = (size_t)64 << 20; char* fl; CK(cudaMalloc(&fl, FL));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1, e2; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));
    std::vector<float> tref, tlh; std::vector<int> surv;
    int positions = 0, mism = 0;
    for (int w = 0; w < 3; ++w) {
        const std::string d = slurp(dir + "/w" + std::to_string(w) + ".bin");
        const size_t nh = (d.size() - (size_t)N * 4) / 2, S = 256, blocks = nh / (S * K);
        const __half* xh = reinterpret_cast<const __half*>(d.data());
        for (int s = 0; s < (int)S; ++s) {
            const size_t chunk = s / 16, r = s % 16;  // dump: per 16-row chunk, `blocks` dump_x blocks; final = last
            const __half* row = xh + ((chunk * blocks + blocks - 1) * 16 + r) * K;
            CK(cudaMemcpy(hx, row, K * 2, cudaMemcpyHostToDevice));
            launch_rms_norm_quant(hx, nw, hy, a, xs, asum, 1, K, eps, false, st);
            int ref = -1, got = -2, ns = 0;
            for (int rep = 0; rep < 3; ++rep) {
                read_flush<<<56, 256, 0, st>>>((const int4*)fl, FL / 16, (int*)fl);
                CK(cudaEventRecord(e0, st));
                launch_qlinear(4, a, xs, asum, qw, sc, of, nullptr, logits, 1, N, K, LH_G, st);
                launch_argmax(logits, 1, N, am, pv, pi, st);
                CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (rep) tref.push_back(ms * 1000.f);
                CK(cudaMemcpy(&ref, am, 4, cudaMemcpyDeviceToHost));
                read_flush<<<56, 256, 0, st>>>((const int4*)fl, FL / 16, (int*)fl);
                CK(cudaMemsetAsync(nsurv, 0, 4, st));
                CK(cudaEventRecord(e0, st));
                lh_prefix_kernel<GP><<<nb, dim3(32, GEMV_KS), 0, st>>>(a, xs, asum, qw, sc, of, part, P, cv, ci, N);
                lh_thresh_kernel<GP><<<1, 1024, 0, st>>>(cv, ci, nb, a, xs, thr, key);
                lh_select_kernel<GP><<<(N + 255) / 256, 256, 0, st>>>(a, xs, asum, qw, sc, of, part, P, tnmx, thr, key, nsurv, N);
                CK(cudaEventRecord(e2, st)); CK(cudaEventSynchronize(e2));
                CK(cudaEventElapsedTime(&ms, e0, e2)); if (rep) tlh.push_back(ms * 1000.f);
                unsigned long long k; CK(cudaMemcpy(&k, key, 8, cudaMemcpyDeviceToHost));
                got = (int)(0xffffffffu - (uint32_t)(k & 0xffffffffu));
                CK(cudaMemcpy(&ns, nsurv, 4, cudaMemcpyDeviceToHost));
            }
            ++positions; mism += ref != got; surv.push_back(ns);
            if (ref != got && mism <= 5) printf("MISMATCH window %d pos %d: ref %d pruned %d\n", w, s, ref, got);
        }
    }
    std::sort(tref.begin(), tref.end()); std::sort(tlh.begin(), tlh.end()); std::sort(surv.begin(), surv.end());
    auto q = [](std::vector<float>& v, double f) { return v[(size_t)(f * (v.size() - 1))]; };
    const float mref = q(tref, 0.5), mlh = q(tlh, 0.5);
    printf("GP %d (prefix %d of %d inputs): positions %d, argmax mismatches %d | head+argmax median %.1f us (p90 %.1f) | pruned median %.1f us (p10 %.1f, p90 %.1f) | saved median %.1f us | survivors median %d p90 %d max %d\n",
           GP, GP * 64, K, positions, mism, mref, q(tref, 0.9), mlh, q(tlh, 0.1), q(tlh, 0.9), mref - mlh,
           surv[surv.size() / 2], surv[surv.size() * 9 / 10], surv.back());
    printf("rule: identical at all positions AND saved median >= 30 us -> %s\n", (mism == 0 && mref - mlh >= 30.f) ? "CONTINUE" : "DROP");
    return mism ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc < 3) { printf("usage: lh1b_proto model.cbin dumpdir [GP]\n"); return 1; }
    const int gp = argc > 3 ? atoi(argv[3]) : 13;
    switch (gp) {
        case 12: return run<12>(argv[1], argv[2]);
        case 13: return run<13>(argv[1], argv[2]);
        case 14: return run<14>(argv[1], argv[2]);
        default: printf("GP 12..14\n"); return 1;
    }
}
