// X5 VRAM model v2: replay an allocation sequence ("group bytes" lines, tools/vram_model_bpts.py allocations order)
// and print the device growth per group (results/alloc_probe_2026-11-02.txt)
#include <cstring>
#include <cstdio>
#include <cuda_runtime.h>
static double used() { size_t f, t; cudaMemGetInfo(&f, &t); return (double)(t - f) / (1 << 20); }
int main(int argc, char** argv) {
    cudaFree(0);
    const double u0 = used();
    FILE* f = fopen(argv[1], "r");
    char g[64]; long s; double last = u0; char cur[64] = "";
    while (fscanf(f, "%63s %ld", g, &s) == 2) {
        if (strcmp(g, cur)) { if (*cur) printf("  %-12s +%.1f\n", cur, used() - last); last = used(); strcpy(cur, g); }
        void* p; if (cudaMalloc(&p, s) != cudaSuccess) { printf("fail\n"); return 1; }
    }
    printf("  %-12s +%.1f\ntotal +%.1f MiB\n", cur, used() - last, used() - u0);
}
