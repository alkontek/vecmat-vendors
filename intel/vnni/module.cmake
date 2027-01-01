# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Signed int8 by int8 block-scale GEMM. Loaded as intel/vnni.
# Scalar reference, plus an AVX-512 VNNI body on x86-64. Does not
# register a backend, a width, or a device, and does not enter
# vm_gemm_ukernel. AVX-512 VBMI is unused.

set(VECMAT_MODULE_KIND feature)

set(_vnni "${CMAKE_CURRENT_LIST_DIR}")

function(vecmat_module_intel_vnni_sources name)
    target_sources(${name} PRIVATE ${_vnni}/src/ref.c)
    target_include_directories(${name} PRIVATE ${_vnni}/include ${_vnni}/src)
    if(NOT MSVC)
        set_source_files_properties(${_vnni}/src/ref.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
    # Same host guard as the other x86 vendor kernels: x86-64, not MSVC.
    if(VECMAT_ENABLE_AVX512F AND NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_sources(${name} PRIVATE ${_vnni}/src/vnni.c)
        target_compile_definitions(${name} PRIVATE VECMAT_VNNI_I8)
        set_source_files_properties(${_vnni}/src/vnni.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vnni;-ffp-contract=off")
    endif()
endfunction()

function(vecmat_module_intel_vnni_tests)
    foreach(_t vecmat_tests vecmat_benchmarks)
        if(TARGET ${_t})
            target_include_directories(${_t} PRIVATE
                    ${_vnni}/include ${VECMAT_TEST_DIR})
        endif()
    endforeach()
    if(NOT MSVC AND TARGET vecmat_tests)
        set_source_files_properties(${_vnni}/test/test_vnni.c
                TARGET_DIRECTORY vecmat_tests
                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endfunction()

list(APPEND VECMAT_MODULE_HOOKS vecmat_module_intel_vnni_sources)
list(APPEND VECMAT_MODULE_TEST_HOOKS vecmat_module_intel_vnni_tests)
list(APPEND VECMAT_MODULE_TEST_SOURCES ${_vnni}/test/test_vnni.c)
