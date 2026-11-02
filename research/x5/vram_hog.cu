// X5 VRAM pressure: take the device's free memory in 2 MiB cudaMallocs (leaving LEAVE MiB), print what it holds, hold
// it until stdin closes (research/x5/vram_pressure.py). nvcc -o build/vram_hog research/x5/vram_hog.cu
// vram_hog LEAVE wait: start (and create the context) now, take the memory when a line arrives on stdin (a caller that
// must spawn it from a long-lived thread - setpriv --pdeathsig follows the spawning thread - and trigger it later)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
int main(int argc, char** argv) {
    const double leave = argc > 1 ? atof(argv[1]) : 0;
    if (argc > 2 && !strcmp(argv[2], "wait")) {
        cudaFree(0);
        printf("READY\n");
        fflush(stdout);
        if (getchar() == EOF) return 0;
    }
    size_t f = 0, t = 0;
    if (cudaFree(0) != cudaSuccess || cudaMemGetInfo(&f, &t) != cudaSuccess) { fprintf(stderr, "vram_hog: no device\n"); return 1; }
    long n = 0;
    for (;;) {
        if (cudaMemGetInfo(&f, &t) != cudaSuccess) { fprintf(stderr, "vram_hog: cudaMemGetInfo failed\n"); return 1; }
        if ((double)f / (1 << 20) < leave + 2) break;
        void* p;
        if (cudaMalloc(&p, 2 << 20) != cudaSuccess) { cudaGetLastError(); break; }
        ++n;
    }
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { fprintf(stderr, "vram_hog: cudaMemGetInfo failed\n"); return 1; }
    if ((double)f / (1 << 20) > leave + 8) {  // the 2 MiB granule leaves a few MiB a cudaMalloc cannot take
        fprintf(stderr, "vram_hog: %.1f MiB still free (wanted <= %.1f)\n", (double)f / (1 << 20), leave + 8);
        return 1;
    }
    printf("HELD %ld MiB free %.1f MiB\n", 2 * n, (double)f / (1 << 20));
    fflush(stdout);
    while (getchar() != EOF) {}
    return 0;
}
