BUILD_DIR ?= build
CMAKE ?= cmake
CLANG_FORMAT ?= clang-format

FORMAT_PATHS := main.cpp include src tests benchmarks CUDA GPUCommon HIP OpenCL Metal
FORMAT_EXTENSIONS := \( -name '*.h' -o -name '*.hpp' -o -name '*.hh' -o -name '*.hxx' \
	-o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' \
	-o -name '*.mm' -o -name '*.cu' -o -name '*.hip' -o -name '*.cl' -o -name '*.metal' \)

.PHONY: all configure build format test

all: build

configure:
	$(CMAKE) -S . -B "$(BUILD_DIR)"

build: configure
	$(CMAKE) --build "$(BUILD_DIR)"

format:
	find $(FORMAT_PATHS) -type f $(FORMAT_EXTENSIONS) -print0 | xargs -0 $(CLANG_FORMAT) -i

test: build
	ctest --test-dir "$(BUILD_DIR)" --output-on-failure
