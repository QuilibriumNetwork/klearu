# ============================================================================
# Klearu GPU Kernels — Offline Compilation Makefile (CUDA & AMD HIP)
#   Builds BOTH `exotic_kernels` (27 kernels) and `nn_kernels` (29 kernels).
# ============================================================================
# Usage:
#   make cuda-ptx                      # NVIDIA PTX (default: sm_80)
#   make cuda-cubin CUDA_ARCH=sm_90    # NVIDIA CUBIN for Hopper
#   make hip-cdna                      # AMD CDNA3 HSACO (gfx942, Wave64)
#   make hip-rdna                      # AMD RDNA3 HSACO (gfx1100, Wave32)
#   make hip-fat                       # AMD multi-arch fat HSACO bundle
#   make clean
# ============================================================================

NVCC      ?= nvcc
HIPCC     ?= hipcc
CUDA_ARCH ?= sm_80
OUT_DIR   ?= build

CUDA_DIR        := cuda
HIP_DIR         := hip
CUDA_EXOTIC_SRC := $(CUDA_DIR)/exotic_kernels.cu
CUDA_NN_SRC     := $(CUDA_DIR)/nn_kernels.cu
CUDA_HDR        := $(CUDA_DIR)/exotic_common.cuh
HIP_EXOTIC_SRC  := $(HIP_DIR)/exotic_kernels.hip
HIP_NN_SRC      := $(HIP_DIR)/nn_kernels.hip
HIP_HDR         := $(HIP_DIR)/exotic_common.hpp

HIP_FAT_ARCHS := --offload-arch=gfx90a \
                 --offload-arch=gfx942 \
                 --offload-arch=gfx1100 \
                 --offload-arch=gfx1201

.PHONY: all cuda cuda-ptx cuda-cubin hip hip-cdna hip-rdna hip-fat clean

all: cuda-ptx cuda-cubin hip-fat

cuda: cuda-ptx cuda-cubin

hip: hip-cdna hip-rdna hip-fat

$(OUT_DIR):
	mkdir -p $(OUT_DIR)

# ---- NVIDIA CUDA (PTX & CUBIN) ---------------------------------------------

cuda-ptx: $(OUT_DIR)/exotic_kernels.ptx $(OUT_DIR)/nn_kernels.ptx

$(OUT_DIR)/exotic_kernels.ptx: $(CUDA_EXOTIC_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -ptx -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels.ptx: $(CUDA_NN_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -ptx -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_NN_SRC) -o $@

cuda-cubin: $(OUT_DIR)/exotic_kernels.cubin $(OUT_DIR)/nn_kernels.cubin

$(OUT_DIR)/exotic_kernels.cubin: $(CUDA_EXOTIC_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -cubin -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels.cubin: $(CUDA_NN_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -cubin -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_NN_SRC) -o $@

# ---- AMD ROCm HIP (CDNA Wave64, RDNA Wave32, Multi-Arch Fat HSACO) ---------

hip-cdna: $(OUT_DIR)/exotic_kernels_cdna.hsaco $(OUT_DIR)/nn_kernels_cdna.hsaco

$(OUT_DIR)/exotic_kernels_cdna.hsaco: $(HIP_EXOTIC_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx942 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels_cdna.hsaco: $(HIP_NN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx942 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_NN_SRC) -o $@

hip-rdna: $(OUT_DIR)/exotic_kernels_rdna.hsaco $(OUT_DIR)/nn_kernels_rdna.hsaco

$(OUT_DIR)/exotic_kernels_rdna.hsaco: $(HIP_EXOTIC_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx1100 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels_rdna.hsaco: $(HIP_NN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx1100 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_NN_SRC) -o $@

hip-fat: $(OUT_DIR)/exotic_kernels.hsaco $(OUT_DIR)/nn_kernels.hsaco

$(OUT_DIR)/exotic_kernels.hsaco: $(HIP_EXOTIC_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco $(HIP_FAT_ARCHS) -O3 -std=c++17 -I$(HIP_DIR) $(HIP_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels.hsaco: $(HIP_NN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco $(HIP_FAT_ARCHS) -O3 -std=c++17 -I$(HIP_DIR) $(HIP_NN_SRC) -o $@

clean:
	rm -rf $(OUT_DIR)
