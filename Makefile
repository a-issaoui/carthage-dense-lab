# Standalone Carthage dense W4A8 runtime.
# The CUDA architecture is detected from the one installed GPU; override with
# `make CUDA_ARCH=sm_75` for cross-builds.
CUDA_PATH ?= $(patsubst %/bin/nvcc,%,$(realpath $(shell command -v nvcc)))
GPU_CCS := $(sort $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null))
CUDA_ARCH ?= $(if $(filter 1,$(words $(GPU_CCS))),sm_$(subst .,,$(GPU_CCS)),)
NVCC := $(CUDA_PATH)/bin/nvcc
CXX ?= g++
# Warnings are errors for every host compile and every nvcc compile (`make lint` adds clang-tidy and cppcheck).
# -Wshadow=local: a local hiding another local or a parameter (one hid lookup()'s K).
HOST_WARN := -Wall -Wextra -Wshadow=local -Werror
NVCC_WARN := -Xcompiler -Wall,-Wextra,-Wshadow=local,-Werror --Werror all-warnings

NATIVE_NVCC := $(NVCC) -O3 -lineinfo -std=c++17 $(NVCC_WARN) -gencode arch=compute_$(subst sm_,,$(CUDA_ARCH)),code=$(CUDA_ARCH)
W3_NVCC := $(NVCC) -O3 -lineinfo -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH)
MODEL_KERNELS := kernels/carthage_qlinear.cu kernels/carthage_qlinear_hb.cu \
	kernels/carthage_attention.cu kernels/carthage_prefill_flash.cu kernels/carthage_kv8.cu kernels/carthage_norm.cu \
	kernels/carthage_decode_tiled.cu \
	kernels/carthage_moe.cu \
	kernels/carthage_mla.cu \
	kernels/carthage_deltanet.cu
NE1_KERNELS := kernels/carthage_ne1.cu
ENGINE_SRCS := native/engine_load.cu native/engine_forward.cu native/engine_moe.cu native/ops.cu
# The driver API (cuModuleGetLoadingMode, engine_load.cu, N5 G539): linked against the toolkit's stub, resolved at run
# time by the driver's libcuda.so.1 (the library libcudart loads).
DRIVER_API := -L$(CUDA_PATH)/lib64/stubs -lcuda
ENGINE_HDRS := $(sort $(shell find native kernels -name '*.h' -o -name '*.cuh'))
ENGINE_HDR_LIST := $(shell mkdir -p build && echo '$(ENGINE_HDRS)' > build/.engine_hdrs.new && \
	(cmp -s build/.engine_hdrs.new build/.engine_hdrs || mv build/.engine_hdrs.new build/.engine_hdrs); \
	rm -f build/.engine_hdrs.new; echo build/.engine_hdrs)
ENGINE_DEPS := $(ENGINE_HDRS) $(ENGINE_HDR_LIST) Makefile
# headers the kernel .cu files include (qlinear / attention / prefill_flash / kv8 / decode_tiled / norm): every target
# compiling one of them lists these, or an edited header leaves a stale test binary
KERNEL_CUH := kernels/carthage_kv8.cuh kernels/carthage_quant_chunk.cuh kernels/carthage_carveout.cuh kernels/carthage_gemv_body.cuh \
	kernels/carthage_wrow.cuh kernels/carthage_block_sum.cuh

.PHONY: all native debug format-benchmarks head-pruning tests test check-arch clean python-ext sanitize bandwidth-bench \
	lint lint-py lint-cpp lint-syntax asan

all: native

native: build/cudaprops build/carthage-native build/libcarthage_dense.so build/carthage-server \
	build/libcarthage_bpts.so build/carthage-bpts

debug: build/carthage-native-debug

check-arch:
	@test -n "$(CUDA_ARCH)" || { echo "CUDA_ARCH unknown: installed GPUs report '$(GPU_CCS)'; set CUDA_ARCH=sm_XY" >&2; exit 1; }
	@test -x "$(NVCC)" || { echo "nvcc not found; set CUDA_PATH" >&2; exit 1; }

build/cpu_moe_pic.o: kernels/cpu_moe.cpp kernels/cpu_moe.h Makefile
	mkdir -p build
	$(CXX) -O3 $(HOST_WARN) -mavx2 -mfma -mf16c -fopenmp -ffp-contract=off -fPIC -std=c++17 -c $< -o $@

# Used by the Python hardware-profile resolver before it loads the C ABI.
build/cudaprops: tools/hwprofile/cudaprops.cu | check-arch
	mkdir -p build
	$(NVCC) -O2 $(NVCC_WARN) -arch=$(CUDA_ARCH) -o $@ $<

# VRAM bandwidth, the denominator of tools/roofline.py.
build/membw: tools/hwprofile/membw.cu | check-arch
	mkdir -p build
	$(NVCC) -O2 $(NVCC_WARN) -arch=$(CUDA_ARCH) -o $@ $<

# N5 G326 / G328: the 7B's CPU residual kernel (the engine's own object) on 7B-shaped planes: DRAM-bound pass vs cache-resident.
build/residual_bench: tools/hwprofile/residual_bench.cpp build/cpu_residual_pic.o Makefile
	mkdir -p build
	$(CXX) -O3 $(HOST_WARN) -fopenmp -std=c++17 -o $@ $< build/cpu_residual_pic.o

build/carthage-native: native/carthage_native.cpp $(ENGINE_SRCS) $(MODEL_KERNELS) $(NE1_KERNELS) \
	build/cpu_moe_pic.o $(ENGINE_DEPS) | check-arch
	@python3 tools/measuring_lock.py check
	mkdir -p build
	STAMP_NVCC="$(NVCC)" STAMP_CXX="$(CXX)" python3 tools/src_stamp.py begin $@ $^
	$(NATIVE_NVCC) -Xcompiler -fopenmp -o $@ native/carthage_native.cpp $(ENGINE_SRCS) \
		$(MODEL_KERNELS) $(NE1_KERNELS) build/cpu_moe_pic.o -lgomp $(DRIVER_API)
	python3 tools/src_stamp.py commit $@

# Forensic build: checks the CUDA launch status at every logical forward-stage
# boundary. Run with CUDA_LAUNCH_BLOCKING=1 and CARTHAGE_STAGE_DEBUG=<jsonl> to
# attribute asynchronous faults and validate every FP16 and A8 DP4A boundary.
build/carthage-native-debug: native/carthage_native.cpp $(ENGINE_SRCS) $(MODEL_KERNELS) $(NE1_KERNELS) \
	build/cpu_moe_pic.o $(ENGINE_DEPS) | check-arch
	@python3 tools/measuring_lock.py check
	mkdir -p build
	$(NATIVE_NVCC) -DCARTHAGE_DEBUG_LAUNCH -Xcompiler -fopenmp -o $@ native/carthage_native.cpp $(ENGINE_SRCS) \
		$(MODEL_KERNELS) $(NE1_KERNELS) build/cpu_moe_pic.o -lgomp $(DRIVER_API)

# N5 D18d probe build: DT1 records a per-block phase timeline (kernels/carthage_decode_tiled.cu CARTHAGE_DT1_PROBE);
# decodeprof writes it to $$CARTHAGE_DT1_PROBE_OUT. Never shipped, never stamped: timings from it are probe timings.
build/carthage-native-probe: native/carthage_native.cpp $(ENGINE_SRCS) $(MODEL_KERNELS) $(NE1_KERNELS) \
	build/cpu_moe_pic.o $(ENGINE_DEPS) | check-arch
	@python3 tools/measuring_lock.py check
	mkdir -p build
	$(NATIVE_NVCC) -DCARTHAGE_DT1_PROBE -Xcompiler -fopenmp -o $@ native/carthage_native.cpp $(ENGINE_SRCS) \
		$(MODEL_KERNELS) $(NE1_KERNELS) build/cpu_moe_pic.o -lgomp $(DRIVER_API)

build/libcarthage_dense.so: native/capi_dense.cpp native/capi_tokenizer.cpp native/snapshot_store.cpp native/sampling.h native/tokenizer.h native/json.h \
	native/chat_template.h native/unicode_tables.h $(ENGINE_SRCS) $(MODEL_KERNELS) \
	$(NE1_KERNELS) build/cpu_moe_pic.o $(ENGINE_DEPS) | check-arch
	@python3 tools/measuring_lock.py check
	mkdir -p build
	STAMP_NVCC="$(NVCC)" STAMP_CXX="$(CXX)" python3 tools/src_stamp.py begin $@ $^
	$(NATIVE_NVCC) -shared -Xcompiler -fPIC,-fopenmp -o $@ native/capi_dense.cpp native/capi_tokenizer.cpp native/snapshot_store.cpp $(ENGINE_SRCS) \
		$(MODEL_KERNELS) $(NE1_KERNELS) build/cpu_moe_pic.o -lgomp $(DRIVER_API)
	python3 tools/src_stamp.py commit $@

# X5 L1: the 7B GPU + CPU engine (BPTS: high bit-planes in VRAM, the low plane's residual on the CPU), ported from the
# historical repository's native/*bpts* (read-only reference; this copy is standalone). The CPU residual needs AVX2.
BPTS_SRC := native/engine_bpts.cu native/bpts.cu native/ops.cu $(MODEL_KERNELS)

build/cpu_residual_pic.o: native/cpu_residual.cpp Makefile
	mkdir -p build
	$(CXX) -O3 $(HOST_WARN) -mavx2 -mfma -mf16c -ffp-contract=off -fopenmp -fPIC -std=c++17 -c $< -o $@

build/carthage-bpts: native/bpts_main.cpp native/engine_bpts.h native/bpts_layout.h $(BPTS_SRC) build/cpu_residual_pic.o \
	$(ENGINE_DEPS) | check-arch
	@python3 tools/measuring_lock.py check
	mkdir -p build
	STAMP_NVCC="$(NVCC)" STAMP_CXX="$(CXX)" python3 tools/src_stamp.py begin $@ $^
	$(NATIVE_NVCC) -Xcompiler -fopenmp -o $@ native/bpts_main.cpp $(BPTS_SRC) build/cpu_residual_pic.o -lgomp
	python3 tools/src_stamp.py commit $@

build/libcarthage_bpts.so: native/capi_bpts.cpp native/engine_bpts.h native/bpts_layout.h $(BPTS_SRC) \
	build/cpu_residual_pic.o $(ENGINE_DEPS) | check-arch
	@python3 tools/measuring_lock.py check
	mkdir -p build
	STAMP_NVCC="$(NVCC)" STAMP_CXX="$(CXX)" python3 tools/src_stamp.py begin $@ $^
	$(NATIVE_NVCC) -shared -Xcompiler -fPIC,-fopenmp -o $@ native/capi_bpts.cpp $(BPTS_SRC) build/cpu_residual_pic.o -lgomp
	python3 tools/src_stamp.py commit $@

build/test_sampling: native/test_sampling.cpp native/sampling.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -fopenmp -std=c++17 -o $@ native/test_sampling.cpp  # -fopenmp: the parallel exp path is the one tested

# N5 G640: the reply-repeat rule of native/textstream.h (host only; tests/test_reply_repeat.py)
build/test_reply_repeat: native/test_reply_repeat.cpp native/textstream.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/test_reply_repeat.cpp

# N5 G196: the DT1F schedule rule (host only; tests/test_dt1_rule.py checks it against tools/dt1_rule.py)
build/test_dt1_rule: native/test_dt1_rule.cpp native/dt1_rule.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/test_dt1_rule.cpp

build/test_json: native/test_json.cpp native/json.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/test_json.cpp

# N35 P4: the .cbin header read without a device (the engine's loader uses the same native/cbin_header.h);
# tests/test_cbin_header_native.py drives build/cbin_header
build/cbin_header: native/cbin_header_main.cpp native/cbin_header.h native/json.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/cbin_header_main.cpp

build/test_cbin_header: native/test_cbin_header.cpp native/cbin_header.h native/json.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/test_cbin_header.cpp

# N5 G621 b: the expert-cache fit's CPU tests (tests/test_expert_fit.py; the engine's Engine::expert_fit uses the header)
build/test_expert_fit: native/test_expert_fit.cpp native/expert_fit.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/test_expert_fit.cpp

# N35 stage 6 P3: the host snapshot store's CPU tests (tests/test_snapshot_store.py; also under ASan in `make lint`)
build/test_snapshot_store: native/test_snapshot_store.cpp native/snapshot_store.cpp native/snapshot_store.h native/digest.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/test_snapshot_store.cpp native/snapshot_store.cpp

# ROADMAP R1: the native tokenizer's host-only driver (tests/test_tokenizer_native.py compares it with HF tokenizers)
# ROADMAP R2a: the single-slot OpenAI-compatible server without Python (the C++ twin of serving/app.py)
build/carthage-server: native/server_main.cpp native/anthropic_map.h native/stagnation.h native/end_gate.h native/sha256.h native/textstream.h native/json.h native/capi_dense.cpp native/capi_tokenizer.cpp native/snapshot_store.cpp \
	native/sampling.h native/tokenizer.h native/chat_template.h native/unicode_tables.h $(ENGINE_SRCS) $(MODEL_KERNELS) \
	$(NE1_KERNELS) native/capi_bpts.cpp native/engine_bpts.cu native/bpts.cu build/cpu_moe_pic.o build/cpu_residual_pic.o \
	$(ENGINE_DEPS) | check-arch
	@python3 tools/measuring_lock.py check
	mkdir -p build
	STAMP_NVCC="$(NVCC)" STAMP_CXX="$(CXX)" python3 tools/src_stamp.py begin $@ $^
	$(NATIVE_NVCC) -Xcompiler -fopenmp -o $@ native/server_main.cpp native/capi_dense.cpp native/capi_tokenizer.cpp native/snapshot_store.cpp \
		$(ENGINE_SRCS) $(MODEL_KERNELS) $(NE1_KERNELS) native/capi_bpts.cpp native/engine_bpts.cu native/bpts.cu \
		build/cpu_moe_pic.o build/cpu_residual_pic.o -lgomp -lpthread $(DRIVER_API)
	python3 tools/src_stamp.py commit $@

build/tokenize: native/tokenize_main.cpp native/tokenizer.h native/unicode_tables.h native/json.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/tokenize_main.cpp

# the serving ABI of the tokenizer and the chat template without CUDA, for tests/test_q35_tokenizer.py (ctypes)
build/libctok_host.so: native/capi_tokenizer.cpp native/chat_template.h native/tokenizer.h native/unicode_tables.h native/json.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -shared -fPIC -o $@ native/capi_tokenizer.cpp

build/chat_template: native/chat_template_main.cpp native/chat_template.h native/tokenizer.h native/unicode_tables.h native/json.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/chat_template_main.cpp

# the host-only driver of native/anthropic_map.h (POST /v1/messages: mapping, tool-call family, output parser) for
# tests/test_server_messages.py
build/anthropic_map: native/anthropic_map_main.cpp native/anthropic_map.h native/stagnation.h native/end_gate.h native/sha256.h native/chat_template.h native/tokenizer.h \
	native/unicode_tables.h native/json.h native/textstream.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/anthropic_map_main.cpp

build/test_tokenizer: native/test_tokenizer.cpp native/tokenizer.h native/unicode_tables.h native/json.h
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -o $@ native/test_tokenizer.cpp

build/test_gemv_ref: native/test_gemv_ref.cu kernels/carthage_qlinear.cu kernels/carthage_norm.cu \
	kernels/carthage_moe.cu native/ops.cu $(KERNEL_CUH) $(ENGINE_DEPS) | check-arch
	mkdir -p build
	STAMP_NVCC="$(NVCC)" STAMP_CXX="$(CXX)" python3 tools/src_stamp.py begin $@ $^  # N5 E85: content-stamped (E82)
	$(NVCC) -O3 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Xcompiler -ffp-contract=off -o $@ $(filter %.cu,$^)
	python3 tools/src_stamp.py commit $@

build/test_nq1_ref: native/test_nq1_ref.cu kernels/carthage_qlinear.cu kernels/carthage_norm.cu \
	kernels/carthage_moe.cu $(KERNEL_CUH) native/ops.cu native/engine_internal.h | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_nq1_ref.cu \
		kernels/carthage_qlinear.cu kernels/carthage_norm.cu kernels/carthage_moe.cu native/ops.cu

# N5 P5: the f32 weight-row kernels of the native build on a case file (tests/test_q35_f32_weights.py); the engine's
# own nvcc command line, so "the extension equals the native build" is tested on what the engine links
build/test_q35_f32: native/test_q35_f32.cu native/ops.cu kernels/carthage_norm.cu kernels/carthage_moe.cu \
	$(KERNEL_CUH) native/engine_internal.h | check-arch
	mkdir -p build
	$(NATIVE_NVCC) -Inative -o $@ native/test_q35_f32.cu native/ops.cu kernels/carthage_norm.cu kernels/carthage_moe.cu

build/test_kv1_ref: native/test_kv1_ref.cu native/ops.cu kernels/carthage_attention.cu \
	$(KERNEL_CUH) native/engine_internal.h | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_kv1_ref.cu \
		native/ops.cu kernels/carthage_attention.cu

build/test_u06d_ref: native/test_u06d_ref.cu kernels/carthage_qlinear.cu kernels/carthage_norm.cu \
	kernels/carthage_attention.cu $(KERNEL_CUH) native/ops.cu native/engine_internal.h | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_u06d_ref.cu \
		kernels/carthage_qlinear.cu kernels/carthage_norm.cu kernels/carthage_attention.cu native/ops.cu

build/test_prefill_flash: native/test_prefill_flash.cu kernels/carthage_prefill_flash.cu kernels/carthage_attention.cu \
	$(KERNEL_CUH) | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -o $@ native/test_prefill_flash.cu kernels/carthage_prefill_flash.cu \
		kernels/carthage_attention.cu

build/test_prefill_attn: native/test_prefill_attn.cu kernels/carthage_attention.cu $(KERNEL_CUH) | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -o $@ native/test_prefill_attn.cu kernels/carthage_attention.cu

# X5 GER: the GPU residual vs the CPU residual, byte for byte
build/test_ger_ref: native/test_ger_ref.cu native/bpts.cu build/cpu_residual_pic.o | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Xcompiler -fopenmp -o $@ native/test_ger_ref.cu native/bpts.cu build/cpu_residual_pic.o -lgomp

# N5 G289: launch_rebuild_w4 vs the pre-G289 per-code oracle, both low-plane layouts, every 7B shape (tests/test_rebuild_w4.py)
build/test_rebuild_w4: native/test_rebuild_w4.cu native/bpts.cu build/cpu_residual_pic.o | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Xcompiler -fopenmp -o $@ native/test_rebuild_w4.cu native/bpts.cu build/cpu_residual_pic.o -lgomp

# N5 G221: the truncated draft head - config matrix, sidecar loader, gather byte identity, draft_advance's map
build/test_draftvocab: native/test_draftvocab.cu native/draft_vocab.h native/sha256.h native/bpts.cu \
	kernels/carthage_qlinear.cu build/cpu_residual_pic.o $(KERNEL_CUH) | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -Xcompiler -fopenmp -o $@ native/test_draftvocab.cu \
		native/bpts.cu kernels/carthage_qlinear.cu build/cpu_residual_pic.o -lgomp

build/test_kv8_ref: native/test_kv8_ref.cu native/ops.cu kernels/carthage_attention.cu kernels/carthage_kv8.cu \
	kernels/carthage_prefill_flash.cu $(KERNEL_CUH) native/engine_internal.h | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_kv8_ref.cu native/ops.cu \
		kernels/carthage_attention.cu kernels/carthage_kv8.cu kernels/carthage_prefill_flash.cu

build/test_trw1_ref: native/test_trw1_ref.cu kernels/carthage_qlinear.cu kernels/carthage_norm.cu kernels/carthage_kv8.cu \
	$(KERNEL_CUH) native/ops.cu native/engine_internal.h | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_trw1_ref.cu \
		kernels/carthage_qlinear.cu kernels/carthage_norm.cu kernels/carthage_kv8.cu native/ops.cu

build/test_as1_ref: native/test_as1_ref.cu kernels/carthage_attention.cu $(KERNEL_CUH) native/engine_internal.h | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_as1_ref.cu kernels/carthage_attention.cu

build/test_o18b_ref: native/test_o18b_ref.cu kernels/carthage_attention.cu $(KERNEL_CUH) native/engine_internal.h | check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_o18b_ref.cu kernels/carthage_attention.cu

build/test_qgemm_eq: native/test_qgemm_eq.cu kernels/carthage_qlinear.cu kernels/carthage_norm.cu native/ops.cu \
	$(KERNEL_CUH) native/engine_internal.h | check-arch
	mkdir -p build
	$(NVCC) -O3 -lineinfo -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_qgemm_eq.cu \
		kernels/carthage_qlinear.cu kernels/carthage_norm.cu native/ops.cu

build/test_dt1_ref: native/test_dt1_ref.cu kernels/carthage_decode_tiled.cu kernels/carthage_attention.cu kernels/carthage_qlinear.cu \
	kernels/carthage_norm.cu $(KERNEL_CUH) native/ops.cu \
	$(ENGINE_DEPS) | check-arch
	mkdir -p build
	STAMP_NVCC="$(NVCC)" STAMP_CXX="$(CXX)" python3 tools/src_stamp.py begin $@ $^  # N5 E82: a content stamp over
	#                                         every header, so make rebuilds on what the stamp covers ($(ENGINE_DEPS))
	$(NVCC) -O3 -lineinfo -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_dt1_ref.cu \
		kernels/carthage_decode_tiled.cu kernels/carthage_attention.cu kernels/carthage_qlinear.cu kernels/carthage_norm.cu native/ops.cu
	python3 tools/src_stamp.py commit $@

# N5 G208 stage 1, tests first (research/n5/results/g208/tests_first.md). test_kv_layout is host only and builds today
# (each section is guarded by __has_include of its new header) and test_dt1_g208 builds on today's launchers: both are
# in `tests`; test_bpts_kv8v_ref and test_kv8_rows_ref need the stage-1 kernels and are not, until stage 1 lands.
# tests/test_bpts_kv8v_*.py run them (pending sections first check that their code exists).
build/test_kv_layout: native/test_kv_layout.cpp $(wildcard native/kv_layout.h native/dt1_parts.h native/bpts_score.h)
	mkdir -p build
	$(CXX) -O2 $(HOST_WARN) -std=c++17 -Inative -o $@ native/test_kv_layout.cpp

build/test_dt1_g208: native/test_dt1_g208.cu kernels/carthage_decode_tiled.cu kernels/carthage_attention.cu \
	kernels/carthage_prefill_flash.cu kernels/carthage_qlinear.cu kernels/carthage_norm.cu $(KERNEL_CUH) native/ops.cu \
	$(ENGINE_DEPS) | check-arch
	mkdir -p build
	$(NVCC) -O3 -lineinfo -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_dt1_g208.cu \
		kernels/carthage_decode_tiled.cu kernels/carthage_attention.cu kernels/carthage_prefill_flash.cu \
		kernels/carthage_qlinear.cu kernels/carthage_norm.cu native/ops.cu

build/test_bpts_kv8v_ref: native/test_bpts_kv8v_ref.cu native/bpts.cu native/kv_layout.h kernels/carthage_kv8.cu \
	native/ops.cu build/cpu_residual_pic.o $(KERNEL_CUH) $(ENGINE_DEPS) | check-arch
	mkdir -p build
	$(NVCC) -O3 -lineinfo -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -Xcompiler -fopenmp -o $@ \
		native/test_bpts_kv8v_ref.cu native/bpts.cu kernels/carthage_kv8.cu native/ops.cu build/cpu_residual_pic.o -lgomp

build/test_kv8_rows_ref: native/test_kv8_rows_ref.cu kernels/carthage_attention.cu $(KERNEL_CUH) native/engine_internal.h \
	| check-arch
	mkdir -p build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN) -arch=$(CUDA_ARCH) -Inative -o $@ native/test_kv8_rows_ref.cu kernels/carthage_attention.cu

build/test_hb_ref: native/test_hb_ref.cu kernels/carthage_qlinear.cu kernels/carthage_qlinear_hb.cu $(KERNEL_CUH) \
	$(ENGINE_DEPS) | check-arch
	mkdir -p build
	STAMP_NVCC="$(NVCC)" STAMP_CXX="$(CXX)" python3 tools/src_stamp.py begin $@ $^  # N5 E85: content-stamped (E82)
	$(W3_NVCC) -Xcompiler -ffp-contract=off -Xptxas -v -o $@ $(filter %.cu,$^) 2> build/test_hb_ref.ptxas.txt || \
		(cat build/test_hb_ref.ptxas.txt; false)
	python3 tools/src_stamp.py commit $@

build/w3c_gemv.o: kernels/w3c_gemv.cu kernels/w3c_gemv.h | check-arch
	mkdir -p build
	$(W3_NVCC) -Xptxas -v -c $< -o $@ 2> build/w3c_gemv.ptxas.txt || \
		(cat build/w3c_gemv.ptxas.txt; false)

build/carthage_qlinear_bench.o: kernels/carthage_qlinear.cu $(KERNEL_CUH) | check-arch
	mkdir -p build
	$(W3_NVCC) -c $< -o $@

build/bench_w3c: bench/bench_w3c.cu build/w3c_gemv.o build/carthage_qlinear_bench.o
	$(W3_NVCC) $^ -o $@

build/bench_w3a_real: bench/bench_w3a_real.cu build/w3c_gemv.o build/carthage_qlinear_bench.o
	$(W3_NVCC) $^ -o $@

build/bench_dram_bw: bench/bench_dram_bw.cu | check-arch
	mkdir -p build
	$(W3_NVCC) -Xptxas -v -o $@ $< 2> build/bench_dram_bw.ptxas.txt || \
		(cat build/bench_dram_bw.ptxas.txt; false)

bandwidth-bench: build/bench_dram_bw
	python3 tools/measuring_lock.py run -- ./build/bench_dram_bw 256 100

# Exact vocabulary-head pruning falsifier and real-hidden-state prototype.
# These remain standalone experiments: they do not alter the production path.
build/lh1b_bench: research/head_pruning/lh1b_bench.cu kernels/carthage_qlinear.cu $(KERNEL_CUH) | check-arch
	mkdir -p build
	$(W3_NVCC) -Xptxas -v -o $@ $(filter %.cu,$^) 2> build/lh1b_bench.ptxas.txt || \
		(cat build/lh1b_bench.ptxas.txt; false)

build/lh1b_proto: research/head_pruning/lh1b_proto.cu native/ops.cu kernels/carthage_qlinear.cu $(KERNEL_CUH) | check-arch
	mkdir -p build
	$(W3_NVCC) -Xptxas -v -o $@ research/head_pruning/lh1b_proto.cu native/ops.cu 2> build/lh1b_proto.ptxas.txt || \
		(cat build/lh1b_proto.ptxas.txt; false)

head-pruning: build/lh1b_bench build/lh1b_proto

format-benchmarks: build/bench_w3c build/bench_w3a_real build/test_hb_ref

tests: build/test_sampling build/test_json build/test_cbin_header build/test_snapshot_store build/test_expert_fit build/cbin_header build/test_dt1_rule build/test_reply_repeat build/test_kv_layout build/test_dt1_g208 build/test_tokenizer build/tokenize build/chat_template build/test_gemv_ref build/test_nq1_ref build/test_kv1_ref build/test_u06d_ref build/test_q35_f32 \
	build/test_prefill_flash build/test_prefill_attn build/test_ger_ref build/test_draftvocab build/test_kv8_ref build/test_as1_ref build/test_o18b_ref build/test_dt1_ref build/test_trw1_ref build/test_hb_ref build/bench_w3c build/bench_w3a_real \
	build/test_qgemm_eq build/test_rebuild_w4

test: lint tests
	./build/test_sampling
	./build/test_json
	./build/test_cbin_header
	./build/test_snapshot_store
	./build/test_expert_fit
	./build/test_tokenizer
	python3 tools/measuring_lock.py run -- ./build/test_gemv_ref
	python3 tools/measuring_lock.py run -- ./build/test_nq1_ref
	python3 tools/measuring_lock.py run -- ./build/test_kv1_ref
	python3 tools/measuring_lock.py run -- ./build/test_u06d_ref
	python3 tools/measuring_lock.py run -- ./build/test_prefill_flash
	python3 tools/measuring_lock.py run -- ./build/test_prefill_attn
	python3 tools/measuring_lock.py run -- ./build/test_ger_ref
	python3 tools/measuring_lock.py run -- ./build/test_draftvocab
	python3 tools/measuring_lock.py run -- ./build/test_kv8_ref
	python3 tools/measuring_lock.py run -- ./build/test_as1_ref
	python3 tools/measuring_lock.py run -- ./build/test_o18b_ref
	python3 tools/measuring_lock.py run -- ./build/test_dt1_ref
	python3 tools/measuring_lock.py run -- ./build/test_trw1_ref
	python3 tools/measuring_lock.py run -- ./build/test_hb_ref
	python3 tools/measuring_lock.py run -- ./build/bench_w3c 1 1
	@# the real-layer dump is a local, git-ignored artifact (research/w3/.gitignore): skipped, not failed, without it
	if [ -d research/w3/artifacts/phaseB/real_l14 ]; then \
		python3 tools/measuring_lock.py run -- ./build/bench_w3a_real research/w3/artifacts/phaseB/real_l14 1 1; \
	else echo "SKIP bench_w3a_real: research/w3/artifacts/phaseB/real_l14 not present"; fi
	python3 -m pytest -q tests/test_standalone.py
	python3 -m pytest -q tests/test_asym_format.py tests/test_phaseb_stages.py
	python3 tools/measuring_lock.py run -- python3 -m pytest -q tests/test_spec_prompt_schema.py
	@# GPU test files under the measuring lock (no concurrent GPU job can perturb them)
	python3 -m pytest -q tests/test_redteam_tools.py tests/test_release_gate.py tests/test_run_suite.py tests/test_lint_rules.py tests/test_cbin_sim.py
	@# importing bench/baselines/run.py runs build/cudaprops (a CUDA context)
	python3 tools/measuring_lock.py run -- python3 -m pytest -q tests/test_baselines_harness.py
	python3 tools/measuring_lock.py run -- python3 -m pytest -q tests/test_dt1r_rows.py tests/test_loader_fuzz.py tests/test_format_golden.py tests/test_determinism_join.py \
		tests/test_gemv_nc_exact.py tests/test_native_dense_tiny.py tests/test_dense_lookup.py
	python3 -m pytest -q tests/test_speculation_gate.py tests/test_make_greedy_feature_dumps.py \
		tests/test_eagle3_chain_screen.py

# Compute Sanitizer (memcheck, initcheck, racecheck, synccheck) on build/carthage-native: golden model + production
# prefill (ROADMAP V7; also part of `release_gate.py check --sanitize`). Hours under racecheck: not in `make test`.
sanitize: native
	python3 tools/measuring_lock.py run -- python3 tools/release_gate.py sanitize

# Static analysis (also run by scripts/pre-commit), all at zero: ruff + pyright (errors and warnings) for the Python
# tooling; clang-tidy + cppcheck on the host C++ (compile_commands.json is recorded by Bear from host-only syntax
# checks: nvcc's flags are not clang's); the CPU-only C++ tests under ASan + UBSan.
# every tracked host .cpp outside research/: a new file cannot be skipped; the PyTorch bindings also get torch's headers
LINT_CXX := $(shell git ls-files '*.cpp' ':!:research/*')
# installed headers outside the repo that cppcheck must not report (torch, the Python headers); computed, not a pattern
LINT_EXT_ROOTS = $(shell python3 -c "import os, sysconfig, torch; print(os.path.dirname(torch.__file__), sysconfig.get_paths()['include'], '/usr/include')" 2>/dev/null)
TORCH_EXT_CXX := kernels/carthage_cpu.cpp kernels/carthage_dp4a_ops.cpp kernels/carthage_qlinear_ops.cpp
LINT_FLAGS := -std=c++17 -fsyntax-only $(HOST_WARN) -fopenmp -mavx2 -mfma -mf16c -ffp-contract=off -fPIC \
	-isystem $(CUDA_PATH)/include -Inative
CPPCHECK := cppcheck --project=compile_commands.json --enable=warning,portability --inline-suppr -j4 --quiet \
	--error-exitcode=1 -D__GNUC__=14 -D__x86_64__ --suppress=missingIncludeSystem '--suppress=*:$(CUDA_PATH)/*' \
	$(foreach d,$(LINT_EXT_ROOTS),'--suppress=*:$(d)/*') \
	--suppress=normalCheckLevelMaxBranches --suppress=dangerousTypeCast --suppress=invalidPointerCast
ASAN_FLAGS := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all $(HOST_WARN) -std=c++17
ASAN_TESTS := build/asan/test_sampling build/asan/test_json build/asan/test_tokenizer build/asan/test_cbin_header \
	build/asan/test_snapshot_store

lint: lint-py lint-cpp asan

lint-py:
	ruff check
	pyright --warnings

# the compile commands Bear records: each LINT_CXX file with the host warnings as errors (so a warning the nvcc
# build would reject fails here too); regenerated on every run (a CUDA_PATH or torch change must not reuse old paths)
lint-syntax:
	@torch_inc="$$(python3 -c "from torch.utils.cpp_extension import include_paths; import sysconfig; \
		print(' '.join('-isystem ' + p for p in include_paths() + [sysconfig.get_paths()['include']]))")" || exit 1; \
	for f in $(LINT_CXX); do \
		case " $(TORCH_EXT_CXX) " in *" $$f "*) extra="-DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=lint $$torch_inc";; \
			*) extra="";; esac; \
		$(CXX) $(LINT_FLAGS) $$extra $$f || exit 1; done

lint-cpp:
	@bad="$$(git ls-files -z '*.cpp' ':!:research/*' | tr '\0' '\n' | LC_ALL=C grep -v '^[A-Za-z0-9_./-]*$$')"; \
		[ -z "$$bad" ] || { echo "lint-cpp: file names outside [A-Za-z0-9_./-] are refused: $$bad" >&2; exit 1; }
	rm -f compile_commands.json
	bear --output compile_commands.json -- $(MAKE) -s lint-syntax
	@test "$$(python3 -c "import json; print(len(json.load(open('compile_commands.json'))))")" = "$(words $(LINT_CXX))" || \
		{ echo "compile_commands.json does not hold all $(words $(LINT_CXX)) files" >&2; exit 1; }
	printf '%s\n' $(LINT_CXX) | xargs -P 4 -n 1 clang-tidy -p . --quiet --extra-arg=-Wno-unknown-warning-option
	$(CPPCHECK)

build/asan/%: native/%.cpp native/sampling.h native/json.h native/tokenizer.h native/unicode_tables.h native/cbin_header.h Makefile
	mkdir -p build/asan
	$(CXX) $(ASAN_FLAGS) -fopenmp -o $@ $<  # -fopenmp: sampling.h parallelises its exp terms

build/asan/test_snapshot_store: native/test_snapshot_store.cpp native/snapshot_store.cpp native/snapshot_store.h \
	native/digest.h Makefile
	mkdir -p build/asan
	$(CXX) $(ASAN_FLAGS) -o $@ native/test_snapshot_store.cpp native/snapshot_store.cpp

asan: $(ASAN_TESTS)
	for t in $(ASAN_TESTS); do ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 $$t > $$t.log 2>&1 \
		|| { cat $$t.log; echo "FAIL $$t under ASan/UBSan"; exit 1; }; echo "ok $$t under ASan/UBSan"; done

python-ext:
	python3 setup.py build_ext --inplace

clean:
	[ ! -d build ] || find build -mindepth 1 -maxdepth 1 -type f -delete
