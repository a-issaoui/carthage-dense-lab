#include <cuda.h>
#include <cstdio>
int main() {
    cuInit(0); CUdevice d; cuDeviceGet(&d, 0); int drv; cuDriverGetVersion(&drv);
    struct { CUdevice_attribute a; const char* n; } as[] = {
        {CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, "CAN_USE_STREAM_MEM_OPS_V1"},
        {CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1, "CAN_USE_64_BIT_STREAM_MEM_OPS_V1"},
        {CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1, "CAN_USE_STREAM_WAIT_VALUE_NOR_V1"},
        {CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, "CAN_FLUSH_REMOTE_WRITES"},
        {CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, "CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM"},
        {CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, "CAN_MAP_HOST_MEMORY"},
        {CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, "UNIFIED_ADDRESSING"},
    };
    printf("driver %d\n", drv);
    for (auto& x : as) { int v = -1; CUresult r = cuDeviceGetAttribute(&v, x.a, d); printf("%s = %d (rc %d)\n", x.n, v, (int)r); }
    return 0;
}
