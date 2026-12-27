# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Spectral-graph feature: bitsets and combinatorial unrank.
# Loaded as alkontek/spectral-graph. Does not register a backend or width.

set(VECMAT_MODULE_KIND feature)

set(_sg "${CMAKE_CURRENT_LIST_DIR}")

function(vecmat_module_alkontek_spectral_graph_sources name)
    target_sources(${name} PRIVATE
            ${_sg}/src/bitset.c
            ${_sg}/src/unrank.c
            ${_sg}/src/laplacian.c)
    target_include_directories(${name} PRIVATE ${_sg}/include)
    # Same host guard as the Intel AVX-512 vendor kernels: x86-64, not MSVC.
    if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_sources(${name} PRIVATE ${_sg}/src/bitset_vpopcntdq.c)
        set_source_files_properties(${_sg}/src/bitset_vpopcntdq.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512vpopcntdq")
        target_compile_definitions(${name} PRIVATE VECMAT_SG_VPOPCNTDQ)
    endif()
endfunction()

function(vecmat_module_alkontek_spectral_graph_tests)
    foreach(_t vecmat_tests vecmat_benchmarks)
        if(TARGET ${_t})
            target_include_directories(${_t} PRIVATE
                    ${_sg}/include ${CMAKE_SOURCE_DIR}/test)
        endif()
    endforeach()
endfunction()

list(APPEND VECMAT_MODULE_HOOKS vecmat_module_alkontek_spectral_graph_sources)
list(APPEND VECMAT_MODULE_TEST_HOOKS vecmat_module_alkontek_spectral_graph_tests)
list(APPEND VECMAT_MODULE_TEST_SOURCES ${_sg}/test/test_spectral_graph.c)
