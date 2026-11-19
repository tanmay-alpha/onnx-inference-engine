# =============================================================================
# Crucible — ONNX Inference Engine (C++17)
# =============================================================================
# Build the core inference library, Python bindings, tests, and benchmarks.
#
# Quick start (from the repo root):
#   cmake -S engine -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release \
#         -DCRUCIBLE_ENABLE_TESTS=ON -DCRUCIBLE_ENABLE_PYTHON_BINDINGS=ON
#   cmake --build build/release
#   ctest --test-dir build/release --output-on-failure
# =============================================================================

cmake_minimum_required(VERSION 3.25)
project(crucible
    VERSION 0.1.0
    DESCRIPTION "From-scratch ONNX inference engine (C++17, float32, CPU)"
    LANGUAGES CXX
)

# -----------------------------------------------------------------------------
# Global compile settings
# -----------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Crucible: no build type set, defaulting to Release")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Project-level options
option(CRUCIBLE_ENABLE_TESTS          "Build C++ unit tests (GoogleTest)"   OFF)
option(CRUCIBLE_ENABLE_BENCHMARKS     "Build C++ micro-benchmarks"          OFF)
option(CRUCIBLE_ENABLE_PYTHON_BINDINGS "Build pybind11 Python bindings"      OFF)
option(CRUCIBLE_WARNINGS_AS_ERRORS    "Treat compiler warnings as errors"   OFF)

# -----------------------------------------------------------------------------
# Third-party dependencies (git submodules)
# -----------------------------------------------------------------------------
set(CRUCIBLE_THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

# Sanity-check that the submodules this configuration needs are populated.
# add_subdirectory() would fail anyway, but a clear upfront message helps.
set(CRUCIBLE_REQUIRED_SUBMODULES eigen)
if(CRUCIBLE_ENABLE_TESTS)
    list(APPEND CRUCIBLE_REQUIRED_SUBMODULES googletest)
endif()
if(CRUCIBLE_ENABLE_BENCHMARKS)
    list(APPEND CRUCIBLE_REQUIRED_SUBMODULES google-benchmark)
endif()
if(CRUCIBLE_ENABLE_PYTHON_BINDINGS)
    list(APPEND CRUCIBLE_REQUIRED_SUBMODULES pybind11)
endif()
foreach(submod ${CRUCIBLE_REQUIRED_SUBMODULES})
    if(NOT EXISTS "${CRUCIBLE_THIRD_PARTY}/${submod}/CMakeLists.txt")
        message(WARNING
            "Crucible: third_party/${submod} appears empty.\n"
            "          Run: git submodule update --init --depth 1 engine/third_party/${submod}")
    endif()
endforeach()

# Eigen (header-only)
if(EXISTS "${CRUCIBLE_THIRD_PARTY}/eigen/CMakeLists.txt")
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_BLAS OFF CACHE BOOL "" FORCE)
    add_subdirectory(${CRUCIBLE_THIRD_PARTY}/eigen EXCLUDE_FROM_ALL)
endif()

# -----------------------------------------------------------------------------
# Core library: crucible_core
# -----------------------------------------------------------------------------
# The ONNX parser (src/onnx_parser.cpp) is a hermetic protobuf wire-format
# reader, so the core library depends only on Eigen (header-only).
#
# Every source compiles ONCE into the OBJECT library `crucible_objects`
# (position-independent, see CMAKE_POSITION_INDEPENDENT_CODE above). Those
# objects are archived into the static `crucible_core` (tests, benchmarks,
# Python bindings) and, with CRUCIBLE_BUILD_SHARED=ON, linked into the
# shared `crucible` library as well.
option(CRUCIBLE_BUILD_SHARED "Build shared library (libcrucible) for FFI" OFF)

add_library(crucible_objects OBJECT
    src/tensor.cpp
    src/onnx_parser.cpp
    src/executor.cpp
    src/ops/linear.cpp
    src/ops/activations.cpp
    src/ops/conv2d.cpp
    src/ops/pooling.cpp
    src/ops/norm.cpp
    # C ABI for the Rust CLI (exported by the shared library below).
    src/c_api.cpp
)

target_include_directories(crucible_objects
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

# Third-party deps are attached conditionally so that the scaffold
# configures even before submodules are initialised.
if(EXISTS "${CRUCIBLE_THIRD_PARTY}/eigen/CMakeLists.txt")
    target_link_libraries(crucible_objects PUBLIC Eigen3::Eigen)
endif()

# Compiler flags
target_compile_options(crucible_objects PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive->
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    # -march=native is intentionally OFF by default to keep binaries portable.
    # Enable per-build with -DCRUCIBLE_MARCH_NATIVE=ON.
    option(CRUCIBLE_MARCH_NATIVE "Enable -march=native for Release builds" OFF)
    if(CRUCIBLE_MARCH_NATIVE)
        target_compile_options(crucible_objects PRIVATE $<$<CONFIG:Release>:-march=native>)
    endif()
endif()

if(CRUCIBLE_WARNINGS_AS_ERRORS)
    target_compile_options(crucible_objects PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Werror>
        $<$<CXX_COMPILER_ID:MSVC>:/WX>
    )
endif()

if(CRUCIBLE_BUILD_SHARED)
    # The objects are shared with the DLL, so they must carry the C ABI's
    # dllexport (MSVC) marking; ELF/Mach-O export via visibility("default")
    # regardless. Static consumers are unaffected.
    target_compile_definitions(crucible_objects PRIVATE CRUCIBLE_BUILDING_DLL=1)
endif()

# Linking an OBJECT library adds its objects to the direct dependent only;
# transitive consumers get just its usage requirements (includes, Eigen).
add_library(crucible_core STATIC)
target_link_libraries(crucible_core PUBLIC crucible_objects)
add_library(crucible::core ALIAS crucible_core)

# -----------------------------------------------------------------------------
# Shared library: crucible (the artifact consumed by the Rust CLI)
# -----------------------------------------------------------------------------
# libcrucible.so / libcrucible.dylib / crucible.dll, built from the same
# objects as crucible_core (no second compile, no static core linked in).
# OFF by default to keep the static-core path the default for tests/bench.
if(CRUCIBLE_BUILD_SHARED)
    add_library(crucible SHARED)
    add_library(crucible::shared ALIAS crucible)
    target_link_libraries(crucible PUBLIC crucible_objects)
    set_target_properties(crucible PROPERTIES
        VERSION   ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
    )
endif()

# -----------------------------------------------------------------------------
# Optional sub-targets: tests / benchmarks / python bindings
# -----------------------------------------------------------------------------
if(CRUCIBLE_ENABLE_PYTHON_BINDINGS)
    add_subdirectory(bindings/python)
endif()

if(CRUCIBLE_ENABLE_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(CRUCIBLE_ENABLE_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# -----------------------------------------------------------------------------
# Status banner
# -----------------------------------------------------------------------------
message(STATUS "")
message(STATUS "============================================================")
message(STATUS "  Crucible ${PROJECT_VERSION}  (C++${CMAKE_CXX_STANDARD})")
message(STATUS "  Build type:        ${CMAKE_BUILD_TYPE}")
message(STATUS "  Compiler:          ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  Tests:             ${CRUCIBLE_ENABLE_TESTS}")
message(STATUS "  Benchmarks:        ${CRUCIBLE_ENABLE_BENCHMARKS}")
message(STATUS "  Python bindings:   ${CRUCIBLE_ENABLE_PYTHON_BINDINGS}")
message(STATUS "============================================================")
message(STATUS "")
