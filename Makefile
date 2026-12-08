REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
QPL_BUILD_DIR ?= $(REPO_ROOT)/build/qpl
CMAKE ?= cmake
JOBS ?= 4
PYTHON ?= python3

.PHONY: all submodules check-submodules qpl profile plot clean figure13 plot-figure13 figure15 figure16 figure17 figure19 table4

all: profile figure13

submodules:
	git -C "$(REPO_ROOT)" submodule update --init --recursive

check-submodules:
	@test -f "$(REPO_ROOT)/hnswlib/hnswlib/hnswlib.h" -a -f "$(REPO_ROOT)/qpl/CMakeLists.txt" || \
		{ echo 'Initialize dependencies with: git submodule update --init --recursive' >&2; exit 1; }

qpl: check-submodules
	$(CMAKE) -S "$(REPO_ROOT)/qpl" -B "$(QPL_BUILD_DIR)" \
		-DCMAKE_BUILD_TYPE=Release -DQPL_LIBRARY_TYPE=STATIC \
		-DQPL_BUILD_TESTS=OFF -DQPL_BUILD_EXAMPLES=OFF \
		-DDYNAMIC_LOADING_LIBACCEL_CONFIG=ON
	$(CMAKE) --build "$(QPL_BUILD_DIR)" --target qpl --parallel $(JOBS)

profile: check-submodules
	$(MAKE) -C "$(REPO_ROOT)/figure3"

figure13: qpl
	$(MAKE) -C "$(REPO_ROOT)/figure13" QPL_BUILD_DIR="$(QPL_BUILD_DIR)"

plot-figure13:
	$(PYTHON) "$(REPO_ROOT)/figure13/plot_figure.py"

figure15: check-submodules
	$(PYTHON) "$(REPO_ROOT)/figure15/build.py" --jobs $(JOBS)

figure16: check-submodules
	$(PYTHON) "$(REPO_ROOT)/figure16/build.py" --jobs $(JOBS)

figure17: qpl
	$(MAKE) -C "$(REPO_ROOT)/figure17"

figure19: check-submodules
	$(PYTHON) "$(REPO_ROOT)/figure19/build.py" --jobs $(JOBS)

table4: qpl
	$(PYTHON) "$(REPO_ROOT)/table4/build.py"

plot:
	$(PYTHON) "$(REPO_ROOT)/figure3/plot_fig.py"

clean:
	$(MAKE) -C "$(REPO_ROOT)/figure3" clean
	$(MAKE) -C "$(REPO_ROOT)/figure13" clean
	$(MAKE) -C "$(REPO_ROOT)/figure17" clean
	rm -rf "$(REPO_ROOT)/figure15/build" "$(REPO_ROOT)/figure16/build" "$(REPO_ROOT)/figure19/build" "$(REPO_ROOT)/table4/build"
	@if [ -f "$(QPL_BUILD_DIR)/CMakeCache.txt" ]; then $(CMAKE) --build "$(QPL_BUILD_DIR)" --target clean; fi
