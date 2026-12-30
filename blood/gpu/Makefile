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
COOP := 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78
KINDS += $(COOP)
SHADERS := $(addprefix $(VK)/v3-,$(addsuffix .spv,$(KINDS)))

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
	$(NVCC) $(CUDA_FLAGS) -use_fast_math -arch=$(CUDA_ARCH) --fatbin -o "$@" "$<"

$(VK)/v3-%.spv: $(BUILD)/%.comp
	mkdir -p "$(VK)"
	$(GLSLC) --target-env=$(if $(filter 11,$*),vulkan1.0,$(if $(filter 72,$*),vulkan1.3,$(if $(filter $(COOP),$*),vulkan1.2,vulkan1.1))) -O -o "$@" "$<"

clean:
	rm -f "$(OUT)/colibri-cuda.fatbin" $(SHADERS) "$(COMPILER)" "$(BUILD)/kernels.cu" $(BUILD)/*.comp
