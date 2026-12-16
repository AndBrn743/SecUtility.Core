# SecUtility.Core

[![CI](https://github.com/AndBrn743/SecUtility.Core/actions/workflows/linux.yml/badge.svg?branch=master)](https://github.com/AndBrn743/SecUtility.Core/actions)
[![CI](https://github.com/AndBrn743/SecUtility.Core/actions/workflows/windows.yml/badge.svg?branch=master)](https://github.com/AndBrn743/SecUtility.Core/actions)
[![CI](https://github.com/AndBrn743/SecUtility.Core/actions/workflows/macos.yml/badge.svg?branch=master)](https://github.com/AndBrn743/SecUtility.Core/actions)
[![codecov](https://codecov.io/gh/AndBrn743/SecUtility.Core/branch/master/graph/badge.svg)](https://codecov.io/gh/AndBrn743/SecUtility.Core)

SecUtility.Core provides C++ utilities for numerical computing, generic
programming, threading, and file access. It is header-only by default, with an
optional compiled build. The baseline is C++17, with some utilities require C++20.

## Quick start

Add SecUtility.Core with CMake's `FetchContent` and link to `SecUtility::Core`.

```cmake
include(FetchContent)
FetchContent_Declare(
    secutility_core
    GIT_REPOSITORY https://github.com/AndBrn743/SecUtility.Core.git
    GIT_TAG master
)
FetchContent_MakeAvailable(secutility_core)

target_link_libraries(my_target PRIVATE SecUtility::Core)
```

Pin `GIT_TAG` to a commit for reproducible builds. The project follows `master`
without versioned releases or API and ABI stability guarantees.

## Modules

| Module | Purpose |
| --- | --- |
| `Algorithm` | Numerical algorithms and reductions. |
| `Collection` | Containers, sequences, and iteration helpers. |
| `Diagnostic` | Error handling, timing, and type introspection. |
| `Functional` | Callable adapters, partial application, and caching. |
| `Hoppy` | Eigen extensions. |
| `IO` | Partially exported file utilities, including `RandomAccessFile`. |
| `Macro` | Macros for compiler hints and conditional compilation. |
| `Math` | Quadrature, interpolation, special functions, and eigensolvers. |
| `Meta` | Compile-time type and value utilities. |
| `Misc` | General-purpose helpers for enums, bit flags, and checksums. |
| `Raw` | Low-level types and wrappers. |
| `Text` | String comparison, conversion, parsing, and splitting. |
| `Threading` | Thread pools and synchronization utilities. |

Most APIs use the `SecUtility` namespace. The Eigen extensions use `Hoppy`.

## Build modes

The default `SECUTILITY_CORE_HEADER_ONLY=ON` provides a CMake `INTERFACE` target.
Set `SECUTILITY_CORE_HEADER_ONLY=OFF` to compile the `RandomAccessFile`
implementation into the library. In compiled mode, `BUILD_SHARED_LIBS=ON` selects
a shared library. With `FetchContent`, set these options before calling
`FetchContent_MakeAvailable`.

## Dependencies

| Dependency | Default fetched version | Purpose |
| --- | --- | --- |
| [Eigen](https://gitlab.com/libeigen/eigen) | 5.0.0 | Linear algebra |
| [range-v3](https://github.com/ericniebler/range-v3) | 0.12.0 | Ranges |
| [gcem](https://github.com/kthohr/gcem) | 1.18.0 | `constexpr` math |

CMake reuses dependency targets supplied by the parent project and can discover
installed Eigen 5 and gcem packages. It fetches the remaining dependencies and
applies the repository's [range-v3](patches/range-v3) and [gcem](patches/gcem)
patches to their fetched sources. If you supply your own range-v3 target, apply
the recommended patches to that copy.

## Installation

```bash
cmake -S . -B build-install -DSECUTILITY_CORE_ENABLE_TEST=OFF
cmake --build build-install
cmake --install build-install --prefix /path/to/prefix
```

The install includes the headers, a library artifact in compiled mode, and the
`SecUtilityCoreTargets.cmake` export under
`${CMAKE_INSTALL_DATADIR}/SecUtility.Core/cmake/`. To consume it, make the
`Eigen3::Eigen`, `range-v3::range-v3`, and `gcem::gcem` targets available in your
project, include the installed targets file directly, and link to
`SecUtility::SecUtility.Core`.

## Building the tests

Tests are gated by the `SECUTILITY_CORE_ENABLE_TEST` CMake option. It defaults
to **ON** when SecUtility.Core is the top-level project and **OFF** when
consumed via `add_subdirectory` or `FetchContent`.

```bash
cmake -S . -B build -DSECUTILITY_CORE_ENABLE_TEST=ON -DCMAKE_CXX_STANDARD=20
cmake --build build
ctest --test-dir build --output-on-failure
```

Some test targets require C++20 even when the project is configured for C++17.
With a multi-config generator, select the same configuration when building and
testing, for example `cmake --build build --config Debug` and
`ctest --test-dir build -C Debug --output-on-failure`.

Tests fetch Catch2 3.15.1 by default. Set `USE_SYSTEM_CATCH2=ON` to look for a
compatible installed package first.

## Tested platforms

CI runs Debug and Release builds configured for C++17 and C++20. Linux also runs
AddressSanitizer and UndefinedBehaviorSanitizer together, plus a separate
ThreadSanitizer job.

| OS      | Compiler       |
|---------|----------------|
| Linux   | GCC, Clang     |
| macOS   | Xcode Clang    |
| Windows | MSVC, Clang-CL |

## Contributing

Issues and pull requests are welcome. The project is maintained by a single
developer on a best-effort basis, so response times may vary.

## License

SecUtility.Core is primarily MIT-licensed. The Hoppy components, being Eigen extensions, are licensed under MPL-2.0.
See the [MIT license](LICENSE) and the license identifiers in individual files.
