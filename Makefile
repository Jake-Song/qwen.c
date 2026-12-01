CXX := $(shell command -v g++-12 2>/dev/null || command -v g++)
NVCC ?= nvcc
ARCH ?= 80
CPPFLAGS := -Isrc -Ithird_party
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -MMD -MP
NVFLAGS := -std=c++17 -O3 -lineinfo -ccbin $(CXX) -gencode arch=compute_$(ARCH),code=sm_$(ARCH) -MMD -MP
OBJ := build/checkpoint.o build/main.o build/scheduler.o build/serving.o build/engine.o

qwen35: $(OBJ)
	$(NVCC) -ccbin $(CXX) $^ -lcublas -o $@

build/%.o: src/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/%.o: src/%.cu | build
	$(NVCC) $(CPPFLAGS) $(NVFLAGS) -c $< -o $@

build:
	mkdir -p $@

-include $(OBJ:.o=.d)
