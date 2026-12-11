# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# SwiGLU, Llama half-split RoPE, and square causal attention.
# Loaded as alkontek/transformer. Does not register a backend or a width.
# Scalar only. No CUDA and no NEON.

set(VECMAT_MODULE_KIND feature)

set(_tf "${CMAKE_CURRENT_LIST_DIR}")

function(vecmat_module_alkontek_transformer_sources name)
    target_sources(${name} PRIVATE
            ${_tf}/src/swiglu.c
            ${_tf}/src/rope.c
            ${_tf}/src/attention.c)
    target_include_directories(${name} PRIVATE ${_tf}/include)
    if(NOT MSVC)
        set_source_files_properties(
                ${_tf}/src/swiglu.c
                ${_tf}/src/rope.c
                ${_tf}/src/attention.c
                TARGET_DIRECTORY ${name}
                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endfunction()

function(vecmat_module_alkontek_transformer_tests)
    foreach(_t vecmat_tests vecmat_benchmarks)
        if(TARGET ${_t})
            target_include_directories(${_t} PRIVATE
                    ${_tf}/include ${CMAKE_SOURCE_DIR}/test)
        endif()
    endforeach()
    if(NOT MSVC AND TARGET vecmat_tests)
        set_source_files_properties(
                ${_tf}/test/test_swiglu.c
                ${_tf}/test/test_rope.c
                ${_tf}/test/test_attention.c
                TARGET_DIRECTORY vecmat_tests
                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endfunction()

list(APPEND VECMAT_MODULE_HOOKS vecmat_module_alkontek_transformer_sources)
list(APPEND VECMAT_MODULE_TEST_HOOKS vecmat_module_alkontek_transformer_tests)
list(APPEND VECMAT_MODULE_TEST_SOURCES
        ${_tf}/test/test_swiglu.c
        ${_tf}/test/test_rope.c
        ${_tf}/test/test_attention.c)
