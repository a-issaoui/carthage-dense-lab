# X5 research binaries, built with the main Makefile's engine sources and flags (not part of `make native`).
include Makefile

build/x5_verify_cost: research/x5/verify_cost.cpp $(ENGINE_SRCS) $(MODEL_KERNELS) $(NE1_KERNELS) build/cpu_moe_pic.o \
	$(ENGINE_DEPS) | check-arch
	$(NATIVE_NVCC) -Inative -Xcompiler -fopenmp -o $@ research/x5/verify_cost.cpp $(ENGINE_SRCS) \
		$(MODEL_KERNELS) $(NE1_KERNELS) build/cpu_moe_pic.o -lgomp $(DRIVER_API)

build/x5_test_vatt: research/x5/test_vatt.cu kernels/carthage_attention.cu $(KERNEL_CUH) native/engine_internal.h | check-arch
	$(NATIVE_NVCC) -Inative -Ikernels -o $@ research/x5/test_vatt.cu kernels/carthage_attention.cu
