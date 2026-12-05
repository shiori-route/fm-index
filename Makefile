CXX := g++
NVCC ?= nvcc
CPPFLAGS := -Iinclude
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wpedantic -fopenmp -MMD -MP
NVCCFLAGS ?= -std=c++17 -O2
LDFLAGS :=
LDLIBS :=

COMMON := main.cpp src/benchmark_options.cpp src/bit_vector.cpp src/wavelet_matrix.cpp src/bwt.cpp src/fm_index.cpp
OBJECTS := $(COMMON:%.cpp=build/%.o)
CPU_SORT := build/src/rotation_sort_stub.o
GPU_OBJECTS := build/src/rotation_sort_cuda.o build/src/cuda_queries.o

.PHONY: all cuda run clean
all: build/fm_bench
cuda: build/fm_bench_cuda

build/fm_bench: $(OBJECTS) $(CPU_SORT)
	$(CXX) -fopenmp $(LDFLAGS) $^ $(LDLIBS) -o $@

build/fm_bench_cuda: $(OBJECTS) $(GPU_OBJECTS)
	$(NVCC) -ccbin $(CXX) -Xcompiler -fopenmp $(LDFLAGS) $^ $(LDLIBS) -o $@

build/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) -ccbin $(CXX) $(CPPFLAGS) $(NVCCFLAGS) -MMD -MP -c $< -o $@

run: build/fm_bench
	./build/fm_bench $(ARGS)

clean:
	rm -rf build

-include $(OBJECTS:.o=.d) $(CPU_SORT:.o=.d) $(GPU_OBJECTS:.o=.d)
