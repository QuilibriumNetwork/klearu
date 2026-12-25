# ============================================================================
# Klearu GPU Kernels — Offline Compilation Makefile (CUDA & AMD HIP)
#   Builds `exotic_kernels` (27 kernels), `nn_kernels` (29 kernels), `al_kernels` (6 kernels), `mv_kernels` (6 kernels), `waf_kernels` (6 kernels), and `train_kernels` (24 kernels) — 98 kernels total.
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
CUDA_AL_SRC     := $(CUDA_DIR)/al_kernels.cu
CUDA_MV_SRC     := $(CUDA_DIR)/mv_kernels.cu
CUDA_WAF_SRC    := $(CUDA_DIR)/waf_kernels.cu
CUDA_TRAIN_SRC  := $(CUDA_DIR)/train_kernels.cu
CUDA_HDR        := $(CUDA_DIR)/exotic_common.cuh
HIP_EXOTIC_SRC  := $(HIP_DIR)/exotic_kernels.hip
HIP_NN_SRC      := $(HIP_DIR)/nn_kernels.hip
HIP_AL_SRC      := $(HIP_DIR)/al_kernels.hip
HIP_MV_SRC      := $(HIP_DIR)/mv_kernels.hip
HIP_WAF_SRC     := $(HIP_DIR)/waf_kernels.hip
HIP_TRAIN_SRC   := $(HIP_DIR)/train_kernels.hip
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

cuda-ptx: $(OUT_DIR)/exotic_kernels.ptx $(OUT_DIR)/nn_kernels.ptx $(OUT_DIR)/al_kernels.ptx $(OUT_DIR)/mv_kernels.ptx $(OUT_DIR)/waf_kernels.ptx $(OUT_DIR)/train_kernels.ptx

$(OUT_DIR)/exotic_kernels.ptx: $(CUDA_EXOTIC_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -ptx -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels.ptx: $(CUDA_NN_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -ptx -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_NN_SRC) -o $@

$(OUT_DIR)/al_kernels.ptx: $(CUDA_AL_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -ptx -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_AL_SRC) -o $@

$(OUT_DIR)/mv_kernels.ptx: $(CUDA_MV_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -ptx -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_MV_SRC) -o $@

$(OUT_DIR)/waf_kernels.ptx: $(CUDA_WAF_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -ptx -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_WAF_SRC) -o $@

$(OUT_DIR)/train_kernels.ptx: $(CUDA_TRAIN_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -ptx -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_TRAIN_SRC) -o $@

cuda-cubin: $(OUT_DIR)/exotic_kernels.cubin $(OUT_DIR)/nn_kernels.cubin $(OUT_DIR)/al_kernels.cubin $(OUT_DIR)/mv_kernels.cubin $(OUT_DIR)/waf_kernels.cubin $(OUT_DIR)/train_kernels.cubin

$(OUT_DIR)/exotic_kernels.cubin: $(CUDA_EXOTIC_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -cubin -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels.cubin: $(CUDA_NN_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -cubin -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_NN_SRC) -o $@

$(OUT_DIR)/al_kernels.cubin: $(CUDA_AL_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -cubin -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_AL_SRC) -o $@

$(OUT_DIR)/mv_kernels.cubin: $(CUDA_MV_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -cubin -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_MV_SRC) -o $@

$(OUT_DIR)/waf_kernels.cubin: $(CUDA_WAF_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -cubin -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_WAF_SRC) -o $@

$(OUT_DIR)/train_kernels.cubin: $(CUDA_TRAIN_SRC) $(CUDA_HDR) | $(OUT_DIR)
	$(NVCC) -cubin -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(CUDA_DIR) $(CUDA_TRAIN_SRC) -o $@

# ---- AMD ROCm HIP (CDNA Wave64, RDNA Wave32, Multi-Arch Fat HSACO) ---------

hip-cdna: $(OUT_DIR)/exotic_kernels_cdna.hsaco $(OUT_DIR)/nn_kernels_cdna.hsaco $(OUT_DIR)/al_kernels_cdna.hsaco $(OUT_DIR)/mv_kernels_cdna.hsaco $(OUT_DIR)/waf_kernels_cdna.hsaco $(OUT_DIR)/train_kernels_cdna.hsaco

$(OUT_DIR)/exotic_kernels_cdna.hsaco: $(HIP_EXOTIC_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx942 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels_cdna.hsaco: $(HIP_NN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx942 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_NN_SRC) -o $@

$(OUT_DIR)/al_kernels_cdna.hsaco: $(HIP_AL_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx942 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_AL_SRC) -o $@

$(OUT_DIR)/mv_kernels_cdna.hsaco: $(HIP_MV_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx942 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_MV_SRC) -o $@

$(OUT_DIR)/waf_kernels_cdna.hsaco: $(HIP_WAF_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx942 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_WAF_SRC) -o $@

$(OUT_DIR)/train_kernels_cdna.hsaco: $(HIP_TRAIN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx942 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_TRAIN_SRC) -o $@

hip-rdna: $(OUT_DIR)/exotic_kernels_rdna.hsaco $(OUT_DIR)/nn_kernels_rdna.hsaco $(OUT_DIR)/al_kernels_rdna.hsaco $(OUT_DIR)/mv_kernels_rdna.hsaco $(OUT_DIR)/waf_kernels_rdna.hsaco $(OUT_DIR)/train_kernels_rdna.hsaco

$(OUT_DIR)/exotic_kernels_rdna.hsaco: $(HIP_EXOTIC_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx1100 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels_rdna.hsaco: $(HIP_NN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx1100 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_NN_SRC) -o $@

$(OUT_DIR)/al_kernels_rdna.hsaco: $(HIP_AL_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx1100 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_AL_SRC) -o $@

$(OUT_DIR)/mv_kernels_rdna.hsaco: $(HIP_MV_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx1100 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_MV_SRC) -o $@

$(OUT_DIR)/waf_kernels_rdna.hsaco: $(HIP_WAF_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx1100 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_WAF_SRC) -o $@

$(OUT_DIR)/train_kernels_rdna.hsaco: $(HIP_TRAIN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco --offload-arch=gfx1100 -O3 -std=c++17 -I$(HIP_DIR) $(HIP_TRAIN_SRC) -o $@

hip-fat: $(OUT_DIR)/exotic_kernels.hsaco $(OUT_DIR)/nn_kernels.hsaco $(OUT_DIR)/al_kernels.hsaco $(OUT_DIR)/mv_kernels.hsaco $(OUT_DIR)/waf_kernels.hsaco $(OUT_DIR)/train_kernels.hsaco

$(OUT_DIR)/exotic_kernels.hsaco: $(HIP_EXOTIC_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco $(HIP_FAT_ARCHS) -O3 -std=c++17 -I$(HIP_DIR) $(HIP_EXOTIC_SRC) -o $@

$(OUT_DIR)/nn_kernels.hsaco: $(HIP_NN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco $(HIP_FAT_ARCHS) -O3 -std=c++17 -I$(HIP_DIR) $(HIP_NN_SRC) -o $@

$(OUT_DIR)/al_kernels.hsaco: $(HIP_AL_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco $(HIP_FAT_ARCHS) -O3 -std=c++17 -I$(HIP_DIR) $(HIP_AL_SRC) -o $@

$(OUT_DIR)/mv_kernels.hsaco: $(HIP_MV_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco $(HIP_FAT_ARCHS) -O3 -std=c++17 -I$(HIP_DIR) $(HIP_MV_SRC) -o $@

$(OUT_DIR)/waf_kernels.hsaco: $(HIP_WAF_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco $(HIP_FAT_ARCHS) -O3 -std=c++17 -I$(HIP_DIR) $(HIP_WAF_SRC) -o $@

$(OUT_DIR)/train_kernels.hsaco: $(HIP_TRAIN_SRC) $(HIP_HDR) | $(OUT_DIR)
	$(HIPCC) --genco $(HIP_FAT_ARCHS) -O3 -std=c++17 -I$(HIP_DIR) $(HIP_TRAIN_SRC) -o $@

clean:
	rm -rf $(OUT_DIR)
