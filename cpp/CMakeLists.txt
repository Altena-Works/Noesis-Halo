cmake_minimum_required(VERSION 3.18)
project(noesis_halo_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NOESIS_BUILD_TESTS "Build C++ unit/benchmark/stress tests" ON)
set(NOESIS_NATIVE_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../o1_engram_retrofit/native/bin"
    CACHE PATH "Output directory for native shared libraries")

find_package(OpenMP)

# 1. Shared C-ABI library for Noesis-Halo v2 Strict Total-O(1) Host Core
add_library(noesis_halo_core SHARED
    src/llama-noesis-halo.cpp
)
target_include_directories(noesis_halo_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(noesis_halo_core PRIVATE LLAMA_SHARED LLAMA_BUILD)
if(MSVC)
    target_compile_options(noesis_halo_core PRIVATE /O2 /EHsc /utf-8)
else()
    target_compile_options(noesis_halo_core PRIVATE -O3 -fPIC)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(noesis_halo_core PRIVATE OpenMP::OpenMP_CXX)
endif()

set_target_properties(noesis_halo_core PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${NOESIS_NATIVE_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${NOESIS_NATIVE_OUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${NOESIS_NATIVE_OUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${NOESIS_NATIVE_OUT_DIR}"
)

# 2. Optional standalone C++ tests
if(NOESIS_BUILD_TESTS)
    add_executable(test-noesis-halo tests/test-noesis-halo.cpp src/llama-noesis-halo.cpp)
    target_include_directories(test-noesis-halo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(MSVC)
        target_compile_options(test-noesis-halo PRIVATE /O2 /EHsc /utf-8)
    else()
        target_compile_options(test-noesis-halo PRIVATE -O3)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(test-noesis-halo PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
