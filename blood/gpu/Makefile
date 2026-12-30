# GPU sources and the compiler backend are a separate Blood package.
# The vendor tools only see the intermediate files in .build/.
OUT ?= ..
NVCC ?= nvcc
GLSLC ?= glslc
CUDA_ARCH ?= sm_75
CUDA_FLAGS ?= -O3
SRC := ../../blood-gpu
BUILD := .build
COMPILER := $(BUILD)/kernelc
BLOOD := $(wildcard $(SRC)/*.blood)
VK := $(OUT)/colibri-vulkan
KINDS := 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17
SHADERS := $(addprefix $(VK)/v2-,$(addsuffix .spv,$(KINDS)))

.PHONY: all cuda vulkan clean
.DELETE_ON_ERROR:
all: cuda vulkan
cuda: $(OUT)/colibri-cuda.fatbin
vulkan: $(SHADERS)

$(COMPILER): $(BLOOD) Makefile
	mkdir -p "$(BUILD)"
	set -eu; db=$$(mktemp -d); trap 'rm -rf "$$db"' EXIT; \
	  cd "$(SRC)"; export BLOOD_DB="$$db"; blood load .; blood check; blood build kernels.main -o "$(abspath $@)"

$(BUILD)/kernels.cu: $(COMPILER)
	cd "$(SRC)" && "$(abspath $<)" cuda > "$(abspath $@)"

$(BUILD)/%.comp: $(COMPILER)
	cd "$(SRC)" && "$(abspath $<)" $* > "$(abspath $@)"

$(OUT)/colibri-cuda.fatbin: $(BUILD)/kernels.cu
	mkdir -p "$(OUT)"
	$(NVCC) $(CUDA_FLAGS) -arch=$(CUDA_ARCH) --fatbin -o "$@" "$<"

$(VK)/v2-%.spv: $(BUILD)/%.comp
	mkdir -p "$(VK)"
	$(GLSLC) --target-env=$(if $(filter 11,$*),vulkan1.0,vulkan1.1) -O -o "$@" "$<"

clean:
	rm -f "$(OUT)/colibri-cuda.fatbin" $(SHADERS) "$(COMPILER)" "$(BUILD)/kernels.cu" $(BUILD)/*.comp
