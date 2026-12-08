# Figure 17: UPS uncoordinated vs cooperative IAA decompression over 1-32 threads.
# Same flags as the original multi_thread_search build; QPL from this checkout (make -C .. qpl).
REPO     := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
QPL_INC  := $(REPO)/qpl/include
QPL_LIB  := $(REPO)/build/qpl/sources/libqpl.a
CXX      ?= g++
# No SIMD: hnswlib's manual SSE/AVX/AVX-512 distance kernels are disabled and the compiler does not
# auto-vectorize, so distance is computed with scalar code as in the original measurement (with
# AVX-512 this host's Overlay-Only ran ~1.4x faster than the original and the ratios diverged).
CXXFLAGS := -Ofast -std=c++20 -march=native -fopenmp -fno-tree-vectorize -DNO_MANUAL_VECTORIZATION \
            -DNDEBUG -Wall -Wextra -pthread
CPPFLAGS := -Isrc -I$(QPL_INC)
LDLIBS   := $(QPL_LIB) -ldl -lpthread
SOURCES  := $(wildcard src/*.cpp src/*.hpp src/*.h src/*/*.h src/*/*.hpp)

.PHONY: all clean
all: build/ups_threads

build/ups_threads: src/predicate_scalability.cpp $(SOURCES) $(QPL_LIB) Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDLIBS)

$(QPL_LIB):
	$(MAKE) -C $(REPO) qpl

clean:
	rm -rf build
