# Optional Linux backends. Run make -C gpu [cuda|vulkan] OUT=/path/to/bin
OUT ?= ..
NVCC ?= nvcc
GLSLC ?= glslc
CUDA_ARCH ?= sm_75
CUDA_FLAGS ?= -O3
CFLAGS ?= -O3 -Wall -Wextra
BUILD := .build

.PHONY: all cuda vulkan clean
all: cuda vulkan
cuda: $(OUT)/libcolibri_cuda.so
vulkan: $(OUT)/libcolibri_vulkan.so

$(OUT)/libcolibri_cuda.so: cuda.cu api.h
	mkdir -p "$(OUT)"
	$(NVCC) $(CUDA_FLAGS) -arch=$(CUDA_ARCH) -Xcompiler=-fPIC -shared --cudart static -o "$@" $<

$(BUILD)/kernel.inc: kernel.comp
	mkdir -p $(BUILD)
	$(GLSLC) --target-env=vulkan1.0 -O -mfmt=c -o "$@" $<

$(OUT)/libcolibri_vulkan.so: vulkan.c api.h $(BUILD)/kernel.inc
	mkdir -p "$(OUT)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -I$(BUILD) -fPIC -shared $(LDFLAGS) -o "$@" $< -lvulkan

clean:
	rm -f "$(OUT)/libcolibri_cuda.so" "$(OUT)/libcolibri_vulkan.so" $(BUILD)/kernel.inc
