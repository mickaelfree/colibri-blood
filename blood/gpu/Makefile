# GPU programs only. The Blood executables bind the drivers on demand.
OUT ?= ..
NVCC ?= nvcc
GLSLC ?= glslc
CUDA_ARCH ?= sm_75
CUDA_FLAGS ?= -O3
VK := $(OUT)/colibri-vulkan
KINDS := 0 1 2 3 4 5 6 7 8 9 10 12 13 14 15 16 17
SHADERS := $(addprefix $(VK)/,$(addsuffix .spv,$(KINDS))) $(VK)/11.spv

.PHONY: all cuda vulkan clean
all: cuda vulkan
cuda: $(OUT)/colibri-cuda.fatbin
vulkan: $(SHADERS)

$(OUT)/colibri-cuda.fatbin: cuda.cu kernels.inc
	mkdir -p "$(OUT)"
	$(NVCC) $(CUDA_FLAGS) -arch=$(CUDA_ARCH) --fatbin -o "$@" $<

$(VK)/11.spv: kernel.comp
	mkdir -p "$(VK)"
	$(GLSLC) --target-env=vulkan1.0 -O -o "$@" $<

$(VK)/%.spv: graph.comp kernels.inc
	mkdir -p "$(VK)"
	$(GLSLC) --target-env=vulkan1.1 -I. -O -DK=$* -o "$@" $<

clean:
	rm -f "$(OUT)/colibri-cuda.fatbin" $(SHADERS)
