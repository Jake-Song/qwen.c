CXX := $(shell command -v g++-12 2>/dev/null || command -v g++)
NVCC ?= nvcc
ARCH ?= 80
CPPFLAGS := -Isrc -Ithird_party
CXXFLAGS := -std=c++17 -pthread -O3 -Wall -Wextra -MMD -MP
NVFLAGS := -std=c++17 -O3 -lineinfo -ccbin $(CXX) -gencode arch=compute_$(ARCH),code=sm_$(ARCH) -MMD -MP
# FlashAttention 2's split-KV forward kernels (--flash-attention) with CUTLASS from the submodule
# and stand-ins for the PyTorch headers they include, built with FlashAttention's own nvcc flags
# and without the features the engine never uses.
FLASH := third_party/flash-attention
FLASH_CPPFLAGS := -I$(FLASH) -Ithird_party/cutlass/include -Isrc/flash_shim \
	-DFLASHATTENTION_DISABLE_DROPOUT -DFLASHATTENTION_DISABLE_ALIBI \
	-DFLASHATTENTION_DISABLE_SOFTCAP -DFLASHATTENTION_DISABLE_UNEVEN_K \
	-DFLASHATTENTION_DISABLE_LOCAL
FLASH_NVFLAGS := --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
FLASH_OBJ := $(patsubst $(FLASH)/%.cu,build/flash/%.o,$(wildcard $(FLASH)/flash_fwd_split_*.cu))
OBJ := build/checkpoint.o build/main.o build/scheduler.o build/serving.o build/engine.o \
	build/flash_attention.o $(FLASH_OBJ)

qwen35: $(OBJ)
	$(NVCC) -ccbin $(CXX) -Xcompiler -pthread $^ -lcublas -o $@

build/%.o: src/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/flash_attention.o: src/flash_attention.cu | build
	$(NVCC) $(CPPFLAGS) $(FLASH_CPPFLAGS) $(NVFLAGS) -c $< -o $@

build/%.o: src/%.cu | build
	$(NVCC) $(CPPFLAGS) $(NVFLAGS) -c $< -o $@

build/flash/%.o: $(FLASH)/%.cu | build/flash
	$(NVCC) $(FLASH_CPPFLAGS) $(NVFLAGS) $(FLASH_NVFLAGS) -c $< -o $@

build build/flash:
	mkdir -p $@

-include $(OBJ:.o=.d)
