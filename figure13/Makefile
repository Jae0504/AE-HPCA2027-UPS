CXX ?= g++
FIGURE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
REPO_ROOT := $(abspath $(FIGURE_DIR)/..)
QPL_BUILD_DIR ?= $(REPO_ROOT)/build/qpl
QPL_LIB := $(QPL_BUILD_DIR)/sources/libqpl.a
CPPFLAGS += -I$(REPO_ROOT)/qpl/include
# Preserve the original experiment's optimization/vectorization settings.
CXXFLAGS ?= -Ofast -std=c++17 -ftree-vectorize -DNDEBUG -Wall -Wextra -pthread -march=native

.PHONY: all clean plot
all: profile

profile: profile.o $(QPL_LIB)
	$(CXX) $(LDFLAGS) -o $@ $^ -llz4 -pthread -ldl $(LDLIBS)

profile.o: profile.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c -o $@ $<

$(QPL_LIB):
	$(MAKE) -C "$(REPO_ROOT)" qpl QPL_BUILD_DIR="$(QPL_BUILD_DIR)"

plot:
	python3 "$(FIGURE_DIR)/plot_figure.py"

-include profile.d

clean:
	rm -f profile profile.o profile.d
