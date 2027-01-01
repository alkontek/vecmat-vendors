# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Weight-only block-scale int8 GEMM. Loaded as alkontek/int8-gemm.
# Scalar reference, plus a NEON body on AArch64, AVX2 / AVX-512BW bodies
# on x86-64, and a GA10x library when the CUDA toolkit is present. Does
# not register a backend, a width, or a device, and does not enter
# vm_gemm_ukernel. nvidia/ga10x stays TF32 WMMA.
# The GA10x archive is sm_86 and sm_87.

set(VECMAT_MODULE_KIND feature)

set(_i8 "${CMAKE_CURRENT_LIST_DIR}")

function(vecmat_module_alkontek_int8_gemm_sources name)
    target_sources(${name} PRIVATE ${_i8}/src/ref.c)
    target_include_directories(${name} PRIVATE ${_i8}/include ${_i8}/src)
    if(NOT MSVC)
        set_source_files_properties(${_i8}/src/ref.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    # NEON is mandatory on AArch64. The scalar file steps aside.
    if(VECMAT_ENABLE_NEON AND NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64")
        target_sources(${name} PRIVATE ${_i8}/src/neon.c)
        target_compile_definitions(${name} PRIVATE VECMAT_INT8_GEMM_NEON)
        set_source_files_properties(${_i8}/src/neon.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-march=armv8-a+simd;-ffp-contract=off")
    endif()
    # Same host guard as the other x86 vendor kernels: x86-64, not MSVC.
    if(VECMAT_ENABLE_AVX2 AND NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_sources(${name} PRIVATE ${_i8}/src/avx2.c)
        target_compile_definitions(${name} PRIVATE VECMAT_INT8_GEMM_AVX2)
        set_source_files_properties(${_i8}/src/avx2.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=off")
    endif()
    if(VECMAT_ENABLE_AVX512F AND NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_sources(${name} PRIVATE ${_i8}/src/avx512.c)
        target_compile_definitions(${name} PRIVATE VECMAT_INT8_GEMM_AVX512)
        set_source_files_properties(${_i8}/src/avx512.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mfma;-ffp-contract=off")
    endif()
endfunction()

function(vecmat_module_alkontek_int8_gemm_tests)
    foreach(_t vecmat_tests vecmat_benchmarks)
        if(TARGET ${_t})
            target_include_directories(${_t} PRIVATE
                    ${_i8}/include ${VECMAT_TEST_DIR})
        endif()
    endforeach()
    if(NOT MSVC AND TARGET vecmat_tests)
        set_source_files_properties(${_i8}/test/test_int8_gemm.c
                TARGET_DIRECTORY vecmat_tests
                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endfunction()

list(APPEND VECMAT_MODULE_HOOKS vecmat_module_alkontek_int8_gemm_sources)
list(APPEND VECMAT_MODULE_TEST_HOOKS vecmat_module_alkontek_int8_gemm_tests)
list(APPEND VECMAT_MODULE_TEST_SOURCES ${_i8}/test/test_int8_gemm.c)

# GA10x is a separate library of the same symbols. It is not linked into
# libvecmat. Without the toolkit this block adds nothing.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(_i8_ga10x_objs "")
    if(VECMAT_BUILD_ABI_32)
        add_library(vecmat_int8_gemm_ga10x_obj32 OBJECT ${_i8}/src/ga10x.cu)
        target_include_directories(vecmat_int8_gemm_ga10x_obj32 PRIVATE
                ${_i8}/include ${VECMAT_INCLUDE_DIR})
        target_compile_definitions(vecmat_int8_gemm_ga10x_obj32 PRIVATE
                VECMAT_ABI_BITS=32 VECMAT_BUILDING VECMAT_HAVE_ABI_32)
        if(VECMAT_BUILD_ABI_64)
            target_compile_definitions(vecmat_int8_gemm_ga10x_obj32 PRIVATE
                    VECMAT_HAVE_ABI_64)
        endif()
        set_target_properties(vecmat_int8_gemm_ga10x_obj32 PROPERTIES
                CUDA_ARCHITECTURES "86;87"
                CUDA_STANDARD 17
                CUDA_STANDARD_REQUIRED ON
                POSITION_INDEPENDENT_CODE ON)
        list(APPEND _i8_ga10x_objs vecmat_int8_gemm_ga10x_obj32)
    endif()
    if(VECMAT_BUILD_ABI_64)
        add_library(vecmat_int8_gemm_ga10x_obj64 OBJECT ${_i8}/src/ga10x.cu)
        target_include_directories(vecmat_int8_gemm_ga10x_obj64 PRIVATE
                ${_i8}/include ${VECMAT_INCLUDE_DIR})
        target_compile_definitions(vecmat_int8_gemm_ga10x_obj64 PRIVATE
                VECMAT_ABI_BITS=64 VECMAT_USE_F64 VECMAT_BUILDING VECMAT_HAVE_ABI_64)
        if(VECMAT_BUILD_ABI_32)
            target_compile_definitions(vecmat_int8_gemm_ga10x_obj64 PRIVATE
                    VECMAT_HAVE_ABI_32)
        endif()
        set_target_properties(vecmat_int8_gemm_ga10x_obj64 PROPERTIES
                CUDA_ARCHITECTURES "86;87"
                CUDA_STANDARD 17
                CUDA_STANDARD_REQUIRED ON
                POSITION_INDEPENDENT_CODE ON)
        list(APPEND _i8_ga10x_objs vecmat_int8_gemm_ga10x_obj64)
    endif()

    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vecmat_int8_gemm_ga10x_link.c"
            "typedef int vecmat_int8_gemm_ga10x_link;\n")
    add_library(vecmat_int8_gemm_ga10x STATIC
            "${CMAKE_CURRENT_BINARY_DIR}/vecmat_int8_gemm_ga10x_link.c")
    target_link_libraries(vecmat_int8_gemm_ga10x PUBLIC CUDA::cudart)
    foreach(_obj IN LISTS _i8_ga10x_objs)
        target_link_libraries(vecmat_int8_gemm_ga10x PRIVATE ${_obj})
    endforeach()
    target_include_directories(vecmat_int8_gemm_ga10x PUBLIC ${_i8}/include)
    set_target_properties(vecmat_int8_gemm_ga10x PROPERTIES
            C_STANDARD 11
            C_STANDARD_REQUIRED ON
            POSITION_INDEPENDENT_CODE ON)
endif()
