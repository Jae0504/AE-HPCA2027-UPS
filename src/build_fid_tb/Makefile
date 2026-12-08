# FID/TB builder. Flags of the source experiment's build (h_m_sensitivity/scripts/build.sh).
# The bundled include/qpl/qpl.h is a type-only stub: the builder does not call QPL.
CXX      ?= g++
CXXFLAGS := -O3 -std=c++17 -pthread
HEADERS  := $(wildcard include/*.h include/*.hpp include/qpl/*.h)

build/build_fid_tb: build_FID_TB.cpp $(HEADERS) Makefile
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: clean
clean:
	rm -rf build
