// X5 VRAM model v2: device cost of N cudaMallocs of S bytes, pairs in one process (state carries over).
// nvcc -o alloc_probe alloc_probe.cu; ./alloc_probe N1 S1 [N2 S2 ...] (results/alloc_probe_2026-11-02.txt)
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
static double used() { size_t f, t; cudaMemGetInfo(&f, &t); return (double)(t - f) / (1 << 20); }
int main(int argc, char** argv) {
    cudaFree(0);
    for (int a = 1; a + 1 < argc; a += 2) {
        const long n = atol(argv[a]), s = atol(argv[a + 1]);
        const double u0 = used();
        void* p;
        for (long i = 0; i < n; ++i) cudaMalloc(&p, s);
        printf("%ld x %ld B (%.1f KiB): +%.1f MiB device (sum %.2f MiB)\n", n, s, s / 1024.0, used() - u0, n * s / 1048576.0);
    }
}
