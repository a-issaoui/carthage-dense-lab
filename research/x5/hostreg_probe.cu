// X5 VRAM model v2: device cost of cudaHostRegister (MiB args), streams, events, cudaMallocHost (pinBYTES)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
static double used() { size_t f, t; cudaMemGetInfo(&f, &t); return (double)(t - f) / (1 << 20); }
int main(int argc, char** argv) {
    cudaFree(0);
    double u = used();
    for (int a = 1; a < argc; ++a) {
        if (!strcmp(argv[a], "stream")) { cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); printf("stream +%.1f\n", used() - u); u = used(); continue; }
        if (!strcmp(argv[a], "event")) { cudaEvent_t e; cudaEventCreateWithFlags(&e, cudaEventDisableTiming); printf("event +%.1f\n", used() - u); u = used(); continue; }
        if (!strncmp(argv[a], "pin", 3)) { void* p; cudaMallocHost(&p, atol(argv[a] + 3)); printf("mallochost %s +%.1f\n", argv[a] + 3, used() - u); u = used(); continue; }
        const size_t n = (size_t)atol(argv[a]) << 20;
        char* p = (char*)malloc(n);
        memset(p, 1, n);
        cudaError_t e = cudaHostRegister(p, n, cudaHostRegisterDefault);
        printf("register %s MiB: %s +%.1f MiB device\n", argv[a], cudaGetErrorString(e), used() - u);
        u = used();
    }
}
