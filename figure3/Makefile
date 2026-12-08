CXX ?= g++

REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)

CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wpedantic
# Figure 3 measures distance calculation with SCALAR code, matching the original
# COMPASS build (its hnswlib had USE_SSE commented out): disable hnswlib's
# SSE/AVX/AVX512 kernels and compiler auto-vectorization.
CXXFLAGS += -DNO_MANUAL_VECTORIZATION -fno-tree-vectorize
# -I figure3: hnswlib picks up mapped_file.hpp (read-only mmap loader for SIFT1B).
CPPFLAGS += -I$(REPO_ROOT)/hnswlib -I$(REPO_ROOT)/figure3

TARGET := profile_section3_decompression
OBJECTS := profile.o
LIBS := -llz4 -lz -pthread

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(LDFLAGS) -o $@ $(OBJECTS) $(LIBS) $(LDLIBS)

# Objects also depend on this Makefile so a flag change forces a rebuild.
%.o: %.cpp Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c -o $@ $<

-include $(OBJECTS:.o=.d)

clean:
	rm -f $(TARGET) $(OBJECTS) $(OBJECTS:.o=.d)
