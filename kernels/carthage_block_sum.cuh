// The 256-thread block reduction of the one-block-per-row kernels (LayerNorm: kernels/carthage_norm.cu; the Gated
// DeltaNet's gated norm: kernels/carthage_deltanet.cu). Each thread brings the sum over its strided lanes; a shuffle
// tree per warp, then the 8 warp sums in order, so a row's result never depends on the row count. Every thread gets
// the total. Additions only: nothing here can be contracted into an FMA, so every build gives the same bits.
#pragma once

// part: 8 floats of the block's shared memory
__device__ __forceinline__ float block_sum_256(float s, float* part) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    __syncthreads();  // part is reused by the next reduction
    return tot;
}
