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

$(OUT)/libcolibri_cuda.so: cuda.cu api.h graph.h kernels.inc cuda_graph.inc
	mkdir -p "$(OUT)"
	$(NVCC) $(CUDA_FLAGS) -arch=$(CUDA_ARCH) -Xcompiler=-fPIC -shared --cudart static -o "$@" $<

$(BUILD)/kernel.inc: kernel.comp
	mkdir -p $(BUILD)
	$(GLSLC) --target-env=vulkan1.0 -O -mfmt=c -o "$@" $<

$(OUT)/libcolibri_vulkan.so: vulkan.c api.h graph.h kernels.inc vulkan_graph.inc $(BUILD)/graph.inc $(BUILD)/kernel.inc
	mkdir -p "$(OUT)"
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -I$(BUILD) -fPIC -shared $(LDFLAGS) -o "$@" $< -lvulkan

clean:
	rm -f "$(OUT)/libcolibri_cuda.so" "$(OUT)/libcolibri_vulkan.so" $(BUILD)/kernel.inc $(BUILD)/graph.inc

$(BUILD)/graph.inc: graph.comp kernels.inc
	mkdir -p $(BUILD)
	@set -e; for i in 0 1 2 3 4 5 6 7 8 9 10 12 13 14 15 16 17; do \
		echo "static const uint32_t code$$i[] ="; \
		$(GLSLC) --target-env=vulkan1.1 -I. -O -DK=$$i -mfmt=c graph.comp -o -; \
		echo ';'; \
	done > "$@.tmp"; mv "$@.tmp" "$@"
