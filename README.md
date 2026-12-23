# Milvus Common

## Overview

Milvus Common is a core component library that serves as a bridge between Milvus and Knowhere, designed to decouple these two major components and provide common functionality. This library contains essential utilities and interfaces that are shared between Milvus and Knowhere, making the codebase more modular and maintainable.

## Components

### Caching Layer

### Common Utilities
- `Monitor`: Metrics collection and monitoring

### Log Module


## Build from source

### Prepare

```
pip install conan==2.33.0
conan profile detect
conan remote add default-conan-local2 https://milvus01.jfrog.io/artifactory/api/conan/default-conan-local2
```

### Build
```
make
```

Useful Makefile variables:

- `BUILD_TYPE`: CMake/Conan build type, default `Release`.
- `CONAN_CPPSTD`: C++ standard passed to Conan, default `20`.
- `CONAN_EXTRA`: extra arguments passed to `conan install`.
- `CONAN_PROFILE`: path to a custom Conan profile used for both host and build (e.g. one that pins a specific compiler and, via `[conf] tools.build:compiler_executables`, the compiler binaries), default empty.
- `WITH_COMPILER`: optional compiler toolchain override for the whole build, e.g. `gcc-15` or `clang-19`, default empty (no-op).
- `CMAKE_EXTRA`: extra arguments passed to `cmake -S . -B build`, for example `-DCMAKE_VERBOSE_MAKEFILE=ON`.
- `NPROC`: parallel job count for Conan dependency builds and CMake builds.

Example:

```
make BUILD_TYPE=Release CONAN_CPPSTD=gnu20 NPROC=4
```

### Run test

Use `make test` to enable the Conan unit-test option that installs GTest.

```
make test
```

### Build with a different compiler

`make` uses whatever compiler `conan profile detect` finds by default. The
project is also verified to build with:

- gcc 12, 13, 14, 15, 16
- clang 17, 19, 21, 22, 23

To build with a specific compiler, install it and make both Conan and the
build tools use it.

**Option 1: `WITH_COMPILER` (one command).** Resolve the requested toolchain
in a single line; both the Conan dependency graph and the C++ core then build
with it:

```
make WITH_COMPILER=gcc-15
make WITH_COMPILER=clang-19
```

`WITH_COMPILER` accepts `gcc-<major>` (Linux) and `clang-<major>` (Linux, or
`llvm@<major>` via Homebrew on macOS). The compiler binaries must be installed
and reachable under their versioned names (`gcc-N`/`g++-N`,
`clang-N`/`clang++-N`; on macOS the keg-only `llvm@N` is resolved via `brew`).
It is a no-op when unset.

Note: `WITH_COMPILER=gcc` is not supported on macOS. On macOS, Conan detects
`apple-clang` by default, so `WITH_COMPILER=clang-N` matches no prebuilt
binaries and the whole dependency graph is compiled from source; the macOS
`llvm@N` path has not been validated on a real macOS host.

**Option 2: a custom Conan profile.** Generate it with
`conan profile detect`, pointing `CC/CXX` at the target compiler so detection
keys off it, then pin the exact compiler binaries via
`tools.build:compiler_executables`:

```
CC=gcc-15 CXX=g++-15 conan profile detect --name gcc15 --force
printf '\n[conf]\ntools.build:compiler_executables={"c":"gcc-15","cpp":"g++-15"}\n' >> "$(conan profile path gcc15)"
make CONAN_PROFILE=gcc15
```

**Option 3: environment + `CONAN_EXTRA`.** Point the build tools at the
compiler binaries and pass the matching Conan settings:

```
CC=gcc-15 CXX=g++-15 \
  make CONAN_EXTRA='-s compiler=gcc -s compiler.version=15 -s compiler.libcxx=libstdc++11'
```

Notes:

- **Clean the build directory when switching compilers.** CMake caches the
  compiler in `build/`, so a subsequent `make` with different `CC/CXX` keeps
  using the previously cached compiler. Run `make clean` first, or use a
  separate `BUILD_DIR` per toolchain.
- Conan settings (`-s` or a profile's `[settings]`) only describe the compiler;
  the binaries that CMake/dependencies actually invoke come from `CC/CXX`/`PATH`
  or `tools.build:compiler_executables`. On macOS, Homebrew `llvm@N`/`gcc@N` are
  keg-only, so put their `bin` directory on `PATH` (or set `CC/CXX`); `SDKROOT`
  is handled by the Makefile.
- gcc-16 is not packaged by Ubuntu apt or the toolchain PPA. Homebrew-on-Linux's
  `gcc@16` works on ubuntu-24.04 (its bundled glibc 2.39 matches), but not on
  ubuntu-22.04 (glibc 2.35).
- clang-17 support relies on the folly recipe requiring the patched
  `libsodium@milvus/dev` (upstream libsodium #1321), which lets libsodium build
  on Apple Silicon.
