// cudaprops: static CUDA device facts as JSON (Phase 4 P4-1a detector; no kernels launched, no allocations).
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) { fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(e)); return 1; }  // never "0 GPUs"
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    printf("{\"cuda_runtime\": %d, \"cuda_driver_api\": %d, \"devices\": [", rt, drv);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp p;
        int clk = 0, mclk = 0, busw = 0;
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess || cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, d) != cudaSuccess) {
            fprintf(stderr, "device %d: property query failed\n", d);
            return 1;
        }
        char uuid[64];
        const unsigned char* u = (const unsigned char*)p.uuid.bytes;
        snprintf(uuid, sizeof uuid, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1], u[2],
                 u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        printf("%s{\"index\": %d, \"name\": \"%s\", \"uuid\": \"%s\", \"cc\": [%d, %d], \"sms\": %d, \"warp\": %d, "
               "\"max_threads_per_sm\": %d, \"regs_per_sm\": %d, \"smem_per_sm_bytes\": %zu, \"smem_per_block_optin_bytes\": %zu, "
               "\"l2_bytes\": %d, \"vram_bytes\": %zu, \"sm_clock_khz\": %d, \"mem_clock_khz\": %d, \"bus_width_bits\": %d, "
               "\"pci\": \"%04x:%02x:%02x\", \"integrated\": %d, \"managed_memory\": %d}",
               d ? ", " : "", d, p.name, uuid, p.major, p.minor, p.multiProcessorCount, p.warpSize,
               p.maxThreadsPerMultiProcessor, p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor,
               p.sharedMemPerBlockOptin, p.l2CacheSize, p.totalGlobalMem, clk, mclk, busw, p.pciDomainID, p.pciBusID,
               p.pciDeviceID, p.integrated, p.managedMemory);
    }
    printf("]}\n");
    return 0;
}
