# Builds into ./build only. Every source is resolved from this standalone tree.
PROJECT_ROOT := ../..
NVCC     ?= nvcc
ARCH     := -arch=sm_75
NVFLAGS  := -O3 $(ARCH) -std=c++17 -lineinfo

all: build/bench_w3c build/bench_w3a_real

build/carthage_qlinear.o: $(PROJECT_ROOT)/kernels/carthage_qlinear.cu | build
	$(NVCC) $(NVFLAGS) -c $< -o $@

build/w3c_gemv.o: kernels/w3c_gemv.cu kernels/w3c_gemv.h | build
	$(NVCC) $(NVFLAGS) -Xptxas -v -c $< -o $@

build/bench_w3c: bench/bench_w3c.cu build/w3c_gemv.o build/carthage_qlinear.o
	$(NVCC) $(NVFLAGS) $^ -o $@

build/bench_w3a_real: bench/bench_w3a_real.cu build/w3c_gemv.o build/carthage_qlinear.o
	$(NVCC) $(NVFLAGS) $^ -o $@

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all clean
