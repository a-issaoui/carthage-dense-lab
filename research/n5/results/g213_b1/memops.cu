#include <cuda.h>
#include <cstdio>
int main() {
    cuInit(0); CUdevice d; cuDeviceGet(&d, 0); int a = -1, b = -1, c = -1, e = -1;
    cuDeviceGetAttribute(&a, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, d);
    cuDeviceGetAttribute(&b, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1, d);
    cuDeviceGetAttribute(&c, CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, d);
    cuDeviceGetAttribute(&e, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, d);
    int drv; cuDriverGetVersion(&drv);
    printf("driver %d mem_ops %d wait_nor %d host_ptr_registered %d flush_remote %d\n", drv, a, b, c, e);
}
