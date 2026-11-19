// Internal header of the Engine translation units (MOD1 pure-move split of native/engine.cu, 2026-10-12)
#pragma once
#include "engine.h"
#include "json.h"
#include "../kernels/carthage_kv8.cuh"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

// kernels (kernels/*.cu and native/ops.cu)
void launch_quantize_per_token(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, cudaStream_t st);
void launch_quantize_per_token_rot(const __half* x, int32_t* a, float* xs, int32_t* asum, int M, int K, bool rot,
                                   cudaStream_t st);
#include "gemv_tune.h"  // G191 step 2b: the load-time GEMV choice
void launch_qlinear(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                    const __half* scales, const __half* offsets, const __half* bias, __half* y, int M, int N, int K,
                    int group, cudaStream_t st);
bool launch_qlinear_head_argmax(int bits, const int32_t* a, const float* xs, const int32_t* asum,
                                const uint32_t* qw, const __half* scales, const __half* offsets,
                                const __half* bias, __half* y, int N, int K, int group, float* pv, int* pi,
                                int32_t* out, int* ticket, cudaStream_t st);
bool launch_qlinear_resnorm_quant(int bits, const int32_t* a, const float* xs, const int32_t* asum,
                                  const uint32_t* qw, const __half* scales, const __half* offsets,
                                  const __half* bias, __half* y, int M, int N, int K, int group, __half* x,
                                  const __half* nw, __half* h, int32_t* ao, float* xso, int32_t* aso,
                                  float eps, bool rot, int* ticket, cudaStream_t st);
bool launch_qlinear_tri_rope(int bits1, int bits2, int bits3, const int32_t* a, const float* xs, const int32_t* asum,
                             const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1,
                             int N1, const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2,
                             __half* y2, int N2, const uint32_t* qw3, const __half* sc3, const __half* of3,
                             const __half* b3, __half* y3, int N3, int M, int K1, int K2, int K3, int g1, int g2, int g3,
                             const __half* qn, const __half* kn, float eps, const __half* cosT, const __half* sinT,
                             const int64_t* slot, const int64_t* pos, __half* qo, void* kc, void* vc, __half* ksc,
                             __half* vsc, int H, int KVH, int D, int L, int kmode, int* cnt, cudaStream_t st);
bool launch_qlinear_tri(int bits1, int bits2, int bits3, const int32_t* a, const float* xs, const int32_t* asum,
                        const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1, int N1,
                        const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2, __half* y2, int N2,
                        const uint32_t* qw3, const __half* sc3, const __half* of3, const __half* b3, __half* y3, int N3,
                        int M, int K1, int K2, int K3, int g1, int g2, int g3, cudaStream_t st);
bool launch_qlinear_pair(int bits1, int bits2, const int32_t* a, const float* xs, const int32_t* asum,
                         const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1, __half* y1, int N1,
                         const uint32_t* qw2, const __half* sc2, const __half* of2, const __half* b2, __half* y2, int N2,
                         int M, int K1, int K2, int group1, int group2, cudaStream_t st);
// U06d-3 (PREREG_U06E): gate + up pair (M == 1) + silu_mul_quant into a2 / xs2 / asum2 in one launch (cnt: I / 64 zeroed
// ints, self-resetting); false = not launched
bool launch_qlinear_pair_silu_quant(int bits1, int bits2, const int32_t* a, const float* xs, const int32_t* asum,
                                    const uint32_t* qw1, const __half* sc1, const __half* of1, const __half* b1,
                                    __half* y1, int N1, const uint32_t* qw2, const __half* sc2, const __half* of2,
                                    const __half* b2, __half* y2, int N2, int M, int K1, int K2, int group1, int group2,
                                    __half* m, int32_t* a2, float* xs2, int32_t* asum2, int* cnt, bool rot,
                                    cudaStream_t st);
// PA2 (kernels/carthage_prefill_flash.cu): tiled causal prefill attention, tier 2; false = not launched
bool launch_prefill_attention_pa2(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  int window, float softcap, bool kv1, bool contiguous, cudaStream_t st);
// AS1 (kernels/carthage_attention.cu): split long-context decode attention + o-proj quantiser, byte-identical
int as1_scratch_floats(int H, int D = 128);
bool launch_decode_attention_as1_quant(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                       const int64_t* pos, __half* out, int32_t* a, float* xs, int32_t* asum, int M,
                                       int H, int KVH, int Tmax, int D, float scale, int window, float softcap,
                                       bool rot, int parts, float* scr, int* cnt, cudaStream_t st);
// N5 G613: the same split without the quantiser (gated attention), byte-identical to launch_decode_attention_kv1 at
// M = 1; D in {64, 128, 256}, scratch as1_scratch_floats(H, D); false = not launched
bool launch_decode_attention_as1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                 int window, float softcap, int parts, float* scr, int* cnt, cudaStream_t st);
// DT1 (kernels/carthage_decode_tiled.cu): tiled GQA long-context decode attention + o-proj quantiser, tier 2;
// fp16, KV8 (k8 = v8 = true) or KV8V (v8 only) cache, scales ksc / vsc; scratch dt1_scratch_floats(H, P) floats + KVH x G / GB
// ints (tickets); GB: query heads per block (N5 A14; 0 = the whole group G = H / KVH, byte-identical for every GB); false = not launched
int dt1_scratch_floats(int H, int P);
int dt1_blocks_per_sm(int H, int KVH, bool rot, bool k8, bool v8);
bool launch_decode_attention_dt1_quant(const __half* q, const void* k, const void* v, const __half* ksc,
                                       const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out,
                                       int32_t* a, float* xs, int32_t* asum, int M, int H, int KVH, int Tmax, int D,
                                       float scale, int window, float softcap, bool rot, bool k8, bool v8, int P,
                                       float* scr, int* cnt, cudaStream_t st, int GB = 0, int TPP = 0);
// TPP > 0 (N5 A14): the parts follow the position, ceil(tiles / TPP) clamped to [1, P]; 0 = P parts.
// DT1R: 2 .. DT1R_MAX_ROWS decode rows, each bit-identical to the one-row DT1 at its position (PL parts from MINPOS, else
// PS, or with TPPS > 0 the one-row TPP rule capped at PS); attention output only. Scratch and tickets per row (DT1R_MAX_ROWS, carthage_kv8.cuh, x the one-row amounts)
bool launch_decode_attention_dt1_rows(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, int window, float softcap, bool rot,
                                      bool k8, bool v8, int PS, int PL, int MINPOS, float* scr, int* cnt,
                                      cudaStream_t st, int TPPS = 0);
// KV8 (kernels/carthage_kv8.cu, carthage_attention.cu, carthage_prefill_flash.cu): INT8 KV cache, tier 2. k8 = false:
// KV8V - INT8 V, fp16 K rows (KV1 layout, no K scales)
void launch_rope_kv8(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                     const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                     void* kc, void* vc, __half* ksc, __half* vsc, int S, int H, int KVH, int D, int L, bool k8,
                     cudaStream_t st);
void launch_kv8_sim(__half* kc, __half* vc, const int64_t* slot, const int64_t* pos, int S, int KVH, int D, int L,
                    int mode, cudaStream_t st);
bool launch_decode_attention_kv8(const __half* q, const void* k, const void* v, const __half* ksc, const __half* vsc,
                                 const int64_t* slot, const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax,
                                 int D, float scale, int window, float softcap, bool k8, cudaStream_t st);
// kv8-rows (N5 G208 C.4): the O18b rows kernel on a KV8 / KV8V cache, byte-identical to launch_decode_attention_kv8's M > 1
// path; M <= 4 rows of one slot, D 64 / 128; false = not launched
bool launch_decode_attention_rows_kv8(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, bool k8, cudaStream_t st);
bool launch_decode_attention_kv8_quant(const __half* q, const void* k, const void* v, const __half* ksc,
                                       const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out,
                                       int32_t* a, float* xs, int32_t* asum, int M, int H, int KVH, int Tmax, int D,
                                       float scale, int window, float softcap, bool rot, bool k8, cudaStream_t st);
bool launch_prefill_attention_pa2_kv8(const __half* q, const void* k, const void* v, const __half* ksc,
                                      const __half* vsc, const int64_t* slot, const int64_t* pos, __half* out, int M,
                                      int H, int KVH, int Tmax, int D, float scale, int window, float softcap,
                                      bool contiguous, bool k8, cudaStream_t st);
bool launch_decode_attention(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                             const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                             cudaStream_t st);
void launch_rms_norm(const __half* x, const __half* w, __half* y, int M, int K, float eps, cudaStream_t st);
void launch_add_rms_norm_quant(__half* x, const __half* r, const __half* w, __half* y, int32_t* a, float* xs,
                               int32_t* asum, int M, int K, float eps, bool rot, cudaStream_t st);
void launch_silu_mul_quant(const __half* g, const __half* u, __half* m, int32_t* a, float* xs, int32_t* asum, int M,
                           int K, bool rot, cudaStream_t st);
void launch_rope_kv_norm(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                         const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                         __half* kc, __half* vc, int S, int H, int KVH, int D, int L, cudaStream_t st);
bool launch_add_rms_norm_quant_nq1(__half* x, const __half* r, const __half* w, __half* y, int32_t* a, float* xs,
                                   int32_t* asum, int M, int K, float eps, bool rot, cudaStream_t st);
bool launch_add_rms_norm_quant_ilv(__half* x, const __half* r, const __half* w, __half* y, int32_t* a, float* xs,
                                   int32_t* asum, int M, int K, float eps, bool rot, cudaStream_t st);  // U06d-5
void launch_rms_norm_quant(const __half* x, const __half* w, __half* y, int32_t* a, float* xs, int32_t* asum, int M,
                           int K, float eps, bool rot, cudaStream_t st);
void launch_embed_w8(const int32_t* qw, const __half* sc, const int32_t* ids, __half* out, int S, int K, int V,
                     int group, cudaStream_t st);
void launch_qlinear_hb(int bits, const int32_t* a, const float* xs, const int32_t* asum, const uint32_t* qw,
                       const uint32_t* qh, const __half* scales, const __half* offsets, const __half* bias, __half* y,
                       int M, int N, int K, int group, cudaStream_t st);
void launch_embed_hb(int bits, const uint32_t* qw, const uint32_t* qh, const __half* sc, const __half* of,
                     const int32_t* ids, __half* out, int S, int K, int V, int group, cudaStream_t st);
void launch_rope_kv(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                    const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                    int KVH, int D, int L, cudaStream_t st);
void launch_silu_mul(const __half* g, const __half* u, __half* out, size_t n, cudaStream_t st);
void launch_add(__half* x, const __half* y, size_t n, cudaStream_t st);
void launch_gelu_mul(const __half* g, const __half* u, __half* out, size_t n, cudaStream_t st);
// GPT-NeoX (kernels/carthage_norm.cu, shared with the Python oracle; native/ops.cu for the partial RoPE writer)
void launch_layer_norm(const __half* x, const __half* w, const __half* b, __half* y, int M, int K, float eps,
                       cudaStream_t st);
void launch_gelu_erf(const __half* x, __half* y, size_t n, cudaStream_t st);
void launch_rope_kv_partial(__half* qp, __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                            const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                            int KVH, int D, int R, int L, bool kv1, cudaStream_t st);
void launch_scale(__half* x, float s, size_t n, cudaStream_t st);
void launch_xdet_hash(const __half* x, size_t n, unsigned long long* out, cudaStream_t st);  // N5 E52: debug only
void launch_final_logits(const __half* in, float* out, size_t n, float div, float cap, cudaStream_t st);
bool launch_decode_attention_ext(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                 int window, float softcap, cudaStream_t st);
bool launch_prefill_attention(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                              const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                              int window, float softcap, cudaStream_t st);
// KV1: permuted KV cache rows (writers + readers must agree; kernels/carthage_attention.cu kv_load)
void launch_rope_kv_kv1(const __half* qp, const __half* kp, const __half* vp, const __half* cosT, const __half* sinT,
                        const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                        int KVH, int D, int L, cudaStream_t st);
void launch_rope_kv_norm_kv1(__half* qp, __half* kp, const __half* vp, const __half* qn, const __half* kn, float eps,
                             const __half* cosT, const __half* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                             __half* kc, __half* vc, int S, int H, int KVH, int D, int L, cudaStream_t st);
bool launch_decode_attention_split_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                       const int64_t* pos, float* part, __half* out, int M, int H, int KVH, int Tmax,
                                       int D, float scale, int window, float softcap, cudaStream_t st);  // O19
int o19_part_floats(int H, int Tmax, int D);
bool launch_decode_attention_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                 int window, float softcap, cudaStream_t st);
// X5 VATT (research, opt-in CARTHAGE_X5_VATT=1): 2 - 16 rows, byte-identical to launch_decode_attention_kv1's M > 1 path
int verify_attention_part_floats(int H, int D);
bool launch_verify_attention_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                 const int64_t* pos, float* part, __half* out, int M, int H, int KVH, int Tmax, int D,
                                 float scale, int window, float softcap, cudaStream_t st);
bool launch_decode_attention_kv1_quant(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                       const int64_t* pos, __half* out, int32_t* a, float* xs, int32_t* asum, int M,
                                       int H, int KVH, int Tmax, int D, float scale, int window, float softcap, bool rot,
                                       cudaStream_t st);  // U06d-1: attention + the o_proj quantiser, M == 1, D == 128
bool launch_prefill_attention_kv1(const __half* q, const __half* k, const __half* v, const int64_t* slot,
                                  const int64_t* pos, __half* out, int M, int H, int KVH, int Tmax, int D, float scale,
                                  int window, float softcap, cudaStream_t st);
void launch_argmax(const __half* logits, int R, int V, int32_t* out, float* pv, int* pi, cudaStream_t st);
bool launch_moe_route(const __half* h, const __half* router, int M, int E, int H, int k, bool norm, float scale,
                      float* probs,
                      int* idx, float* w, cudaStream_t st);
void launch_gate_sigmoid(const __half* h, const __half* g, int M, int H, float* out, cudaStream_t st);
// f32 weight rows (N5 P5, the .cbin feature f32_norms; kernels/carthage_wrow.cuh): the same kernels instantiated on an
// fp32 gain / router row / gate row / RoPE table. The *_w forms below are the engine's selection (research/n5/
// dispatch.json norm.f32_gain, route.f32_rows, gate.f32_row, rope.f32_tables): `f32` is a property of the file.
void launch_rms_norm(const __half* x, const float* w, __half* y, int M, int K, float eps, cudaStream_t st);
bool launch_moe_route(const __half* h, const float* router, int M, int E, int H, int k, bool norm, float scale,
                      float* probs, int* idx, float* w, cudaStream_t st);
void launch_gate_sigmoid(const __half* h, const float* g, int M, int H, float* out, cudaStream_t st);
void launch_attn_gate(__half* att, const __half* g, size_t n, cudaStream_t st);  // kernels/carthage_attention.cu
void launch_rope_kv_f32(const __half* qp, const __half* kp, const __half* vp, const float* cosT, const float* sinT,
                        const int64_t* slot, const int64_t* pos, __half* qo, __half* kc, __half* vc, int S, int H,
                        int KVH, int D, int L, bool kv1, cudaStream_t st);
void launch_rope_kv_norm_f32(__half* qp, __half* kp, const __half* vp, const float* qn, const float* kn, float eps,
                             const float* cosT, const float* sinT, const int64_t* slot, const int64_t* pos, __half* qo,
                             __half* kc, __half* vc, int S, int H, int KVH, int D, int R, int L, bool kv1,
                             cudaStream_t st);
// Gated DeltaNet mixer (kernels/carthage_deltanet.cu; dispatch.json dn.gates, dn.conv, dn.step, dn.gated_norm). The
// bool launchers return false without launching: a tap count or a tile the kernel does not take.
void launch_dn_gates(const __half* h, const float* a, const float* b, const float* A_log, const float* dt_bias, int M,
                     int VH, int H, float* beta, float* decay, cudaStream_t st);
bool launch_dn_conv(const __half* pre, const float* w, float* win, const int64_t* slot, float* out, int M, int KH,
                    int DK, int VH, int DV, int CK, cudaStream_t st);
// pos: nullptr (the serial step), or the device positions of a pass of one slot at consecutive positions: from
// dn_chunk_rows rows on, the chunk-parallel kernel (N5 G614 b; dispatch.json mixer.deltanet.chunked)
bool launch_dn_step(const float* c, const float* beta, const float* decay, float* S, const int64_t* slot,
                    const int64_t* pos, float* out, int M, int KH, int DK, int VH, int DV, cudaStream_t st);
int dn_chunk_rows(int KH, int DK, int VH, int DV);  // the chunked path's chunk length, 0 = none for the geometry
int dn_step_tile(int KH, int DK, int VH, int DV);  // state columns per block on this device, 0 = no launch
const char* dn_refusal(int KH, int DK, int VH, int DV, int CK);  // why the conv or the step would not launch, or nullptr
void launch_dn_gated_norm(const float* x, const __half* z, const float* gain, __half* o, int M, int VH, int DV,
                          float eps, cudaStream_t st);
inline void launch_rms_norm_w(bool f32, const __half* x, const __half* w, __half* y, int M, int K, float eps,
                              cudaStream_t st) {
    if (f32) launch_rms_norm(x, reinterpret_cast<const float*>(w), y, M, K, eps, st);
    else launch_rms_norm(x, w, y, M, K, eps, st);
}
inline bool launch_moe_route_w(bool f32, const __half* h, const __half* router, int M, int E, int H, int k, bool norm,
                               float scale, float* probs, int* idx, float* w, cudaStream_t st) {
    return f32 ? launch_moe_route(h, reinterpret_cast<const float*>(router), M, E, H, k, norm, scale, probs, idx, w, st)
               : launch_moe_route(h, router, M, E, H, k, norm, scale, probs, idx, w, st);
}
inline void launch_gate_sigmoid_w(bool f32, const __half* h, const __half* g, int M, int H, float* out,
                                  cudaStream_t st) {
    if (f32) launch_gate_sigmoid(h, reinterpret_cast<const float*>(g), M, H, out, st);
    else launch_gate_sigmoid(h, g, M, H, out, st);
}
void launch_moe_gate_up(const int32_t* a, const float* xs, const int32_t* asum, const uint8_t* buf, long long stride,
                        const long long* offs, const int* meta, int n_exp, int max_rows, __half* H, int N, int K,
                        int group, cudaStream_t st);
void launch_moe_down(const int32_t* a, const float* xs, const int32_t* asum, const uint8_t* buf, long long stride,
                     const long long* offs, const int* meta, int n_exp, int max_rows, float* Y, int N, int K,
                     int group, cudaStream_t st);
void launch_moe_combine(const float* Y, const float* w, const int* meta, int n_exp, int P, float* out, int M, int N,
                        cudaStream_t st);
void launch_f32_to_f16(const float* x, __half* y, size_t n, cudaStream_t st);
void launch_wait_flag(const unsigned* f, unsigned v, unsigned* err, cudaStream_t st);
bool launch_ne1_experts(const __half* h, int M, int H, int I, int group, int k, const uint8_t* cache,
                        long long block_bytes, const long long* off, const int* tab, const int32_t* ridx, int8_t* a,
                        float* xs, float* asum, float* g, float* u, float* y, cudaStream_t st);
void launch_ne1_tab_set(int* tab, int old_id, int new_id, int block, cudaStream_t st);
void launch_add_gated(__half* y, const __half* s, const float* g, int M, int N, cudaStream_t st);
void launch_cpu_to_gpu_w4(const uint8_t* w, const __half* s, const __half* o, int N, int K, int G, int32_t* qw,
                          __half* sc, __half* of, cudaStream_t st);
void launch_gather_rows(const __half* x, const int* rows, int n, int H, __half* y, cudaStream_t st);
void launch_scatter_add_weighted(float* out, const __half* y, const int* rows, const float* w, int n, int H,
                                 cudaStream_t st);
void launch_mla_cache_write(const __half* c, const __half* kv, const __half* cosT, const __half* sinT,
                            const int64_t* slot, const int64_t* pos, __half* cache, int M, int R, int DR, int Tmax,
                            bool interleave, cudaStream_t st);
bool launch_mla_attention_o20(const __half* q, const __half* cosT, const __half* sinT, const __half* cache,
                              const __half* w_uk, const __half* w_uv, const int64_t* slot, const int64_t* pos, __half* out,
                              float* scratch, int M, int H, int DN, int DR, int DV, int R, int Tmax, float scale,
                              bool interleave, cudaStream_t st);  // O20
int o20_scratch_floats(int Tmax);
bool launch_mla_attention(const __half* q, const __half* cosT, const __half* sinT, const __half* cache,
                          const __half* w_uk, const __half* w_uv, const int64_t* slot, const int64_t* pos, __half* out,
                          int M, int H, int DN, int DR, int DV, int R, int Tmax, float scale, bool interleave,
                          cudaStream_t st);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)
// F7 (cloud review): -DCARTHAGE_DEBUG_LAUNCH surfaces a failed kernel launch at the next forward (off by default)
#ifdef CARTHAGE_DEBUG_LAUNCH
#define LAUNCH_CHECK() CK(cudaPeekAtLastError())
#else
#define LAUNCH_CHECK() do {} while (0)
#endif

namespace carthage {

static const int GRAPH_MAX_ROWS = 8;
static const int MOE_ROWS = 16;  // MoE blocks run in <= 16-row sub-chunks (the Python engine's grouped-kernel path)
static const float MLA_NORM_EPS = 1e-6f;  // q_a / kv_a norms: the modeling code's class default (runtime/engine.py)
// TEST ONLY: a CARTHAGE_TEST_FAULT value by name (engine_forward.cu): the text after "name:", "" bare, nullptr absent
const char* state_fault(const char* name);
}  // namespace carthage
