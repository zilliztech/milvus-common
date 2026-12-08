BUILD_DIR     := build
BUILD_TYPE    := Release
CONAN_CPPSTD  ?= 20
CONAN_EXTRA   ?=
CONAN_PROFILE ?=
CMAKE_EXTRA   ?=
NPROC         := $(shell sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)
UNAME_S       := $(shell uname -s)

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
	@mkdir -p $(BUILD_DIR)
	$(SDKROOT_ENV) \
	conan install . --build=missing \
		-s build_type=$(BUILD_TYPE) \
		-s compiler.cppstd=$(CONAN_CPPSTD) \
		-c tools.build:jobs=$(NPROC) \
		-of $(BUILD_DIR) \
		$(CONAN_PROFILE_ARGS) \
		$(CONAN_EXTRA)

configure: conan
	cmake -S . -B $(BUILD_DIR) \
		-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DCMAKE_TOOLCHAIN_FILE=$(CURDIR)/$(BUILD_DIR)/conan_toolchain.cmake \
		-Wno-dev \
		$(CMAKE_EXTRA)

build: configure
	cmake --build $(BUILD_DIR) -j$(NPROC)

test: override CONAN_EXTRA += -o \&:with_ut=True
test: override CMAKE_EXTRA += -DWITH_COMMON_UT=ON
test: configure
	cmake --build $(BUILD_DIR) -j$(NPROC)
	. $(BUILD_DIR)/conanrun.sh && ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	rm -rf $(BUILD_DIR)

install: build
	cmake --install $(BUILD_DIR)
