BUILD_DIR     := build
BUILD_TYPE    := Release
CONAN_CPPSTD  ?= 20
CONAN_EXTRA   ?=
CONAN_PROFILE ?=
CMAKE_EXTRA   ?=
NPROC         := $(shell sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)
UNAME_S       := $(shell uname -s)
# select_compiler.sh is written in bash, so recipes that source it need a bash
# recipe shell (POSIX /bin/sh has no `source`).
SHELL         := /bin/bash

# Optional compiler toolchain override for the whole build, e.g.
#   make WITH_COMPILER=gcc-15
#   make WITH_COMPILER=clang-19
# scripts/select_compiler.sh resolves WITH_COMPILER into CC/CXX/CONAN_EXTRA, so
# both the conan dependency graph and the C++ core compile with the requested
# compiler instead of the system default. It is a no-op when WITH_COMPILER is
# unset.
WITH_COMPILER ?=

# CMake 4.x removed compatibility with cmake_minimum_required versions below
# 3.5. Export this so Conan-built third-party packages (e.g. lz4, which is
# compiled from source when the requested compiler has no prebuilt binary)
# inherit it too.
export CMAKE_POLICY_VERSION_MINIMUM ?= 3.5

# GNU Make exports command-line variables to every recipe; do not leak these
# build flags into the environment of conan/cmake sub-processes. In
# particular, CONAN_EXTRA is a Makefile variable for user-supplied arguments,
# while select_compiler.sh sets a *shell* environment variable of the same
# name. Unexporting it stops Make's value from being duplicated into the
# recipe environment (which would double-pass it on the conan command line);
# $${CONAN_EXTRA} then reflects only the selector's value.
unexport WITH_COMPILER CONAN_EXTRA

# Pass one custom Conan profile for both host and build (e.g. a profile that
# pins a specific compiler, optionally with tools.build:compiler_executables
# in its [conf] section). Kept separate from CONAN_EXTRA so the two never
# clobber each other; command-line -s settings in CONAN_EXTRA still override
# profile settings per Conan semantics.
ifeq ($(strip $(CONAN_PROFILE)),)
    CONAN_PROFILE_ARGS :=
else
    CONAN_PROFILE_ARGS := -pr:h $(CONAN_PROFILE) -pr:b $(CONAN_PROFILE)
endif

.PHONY: all configure build clean test install conan deps

all: build

# Auto-install platform dependencies
deps:
ifeq ($(UNAME_S),Darwin)
	@command -v brew >/dev/null || (echo "Error: Homebrew not found. Install from https://brew.sh" && exit 1)
	@brew list libomp >/dev/null 2>&1 || (echo "Installing libomp via Homebrew..." && brew install libomp)
endif

# Resolve SDKROOT only on macOS; empty on Linux (harmless)
ifeq ($(UNAME_S),Darwin)
    SDKROOT_ENV := SDKROOT=$(shell xcrun --show-sdk-path)
else
    SDKROOT_ENV :=
endif

conan: deps
	@WITH_COMPILER="$(WITH_COMPILER)" source $(CURDIR)/scripts/select_compiler.sh && \
		mkdir -p $(BUILD_DIR) && \
		$(SDKROOT_ENV) \
		conan install . --build=missing \
			-s build_type=$(BUILD_TYPE) \
			-s compiler.cppstd=$(CONAN_CPPSTD) \
			-c tools.build:jobs=$(NPROC) \
			-of $(BUILD_DIR) \
			$(CONAN_PROFILE_ARGS) \
			$(CONAN_EXTRA) $${CONAN_EXTRA}

configure: conan
	cmake -S . -B $(BUILD_DIR) \
		-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DCMAKE_TOOLCHAIN_FILE=$(CURDIR)/$(BUILD_DIR)/conan_toolchain.cmake \
		-Wno-dev \
		$(CMAKE_EXTRA)

# Print the C++ compiler that actually built the code. Conan's toolchain pins
# the compiler as a plain variable (set(CMAKE_CXX_COMPILER "g++-15")), so check
# the generated toolchain first, then the CMake cache, then the environment.
PRINT_COMPILER_VERSION = \
	if [[ -f $(BUILD_DIR)/conan_toolchain.cmake ]]; then \
		compiler="$$(sed -n 's/^set(CMAKE_CXX_COMPILER "\(.*\)")/\1/p' $(BUILD_DIR)/conan_toolchain.cmake | head -n1)"; \
	fi; \
	if [[ -z "$$compiler" && -f $(BUILD_DIR)/CMakeCache.txt ]]; then \
		compiler="$$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' $(BUILD_DIR)/CMakeCache.txt | head -n1)"; \
	fi; \
	if [[ -z "$$compiler" ]]; then \
		compiler="$${CXX:-$$(command -v c++ 2>/dev/null || true)}"; \
	fi; \
	if [[ -n "$$compiler" ]] && command -v "$$compiler" >/dev/null 2>&1; then \
		echo "Build succeeded with compiler: $$compiler ($$("$$compiler" --version 2>&1 | head -n1))"; \
	else \
		echo "Build succeeded (could not determine compiler version)"; \
	fi

build: configure
	cmake --build $(BUILD_DIR) -j$(NPROC)
	@$(PRINT_COMPILER_VERSION)

test: override CONAN_EXTRA += -o \&:with_ut=True
test: override CMAKE_EXTRA += -DWITH_COMMON_UT=ON
test: configure
	cmake --build $(BUILD_DIR) -j$(NPROC)
	@$(PRINT_COMPILER_VERSION)
	. $(BUILD_DIR)/conanrun.sh && ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	rm -rf $(BUILD_DIR)

install: build
	cmake --install $(BUILD_DIR)
