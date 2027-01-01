// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * Scalar reference for `vm_int8_gemm`. On AArch64 this module compiles
 * `neon.c` and sets `VECMAT_INT8_GEMM_NEON`, so this file steps aside.
 * On x86-64 the product uses AVX-512BW or AVX2 when those kernels are
 * compiled and the CPU reports the matching bits.
 */

#include <stddef.h>

#include <vecmat/cpu.h>
#include <vecmat/feature/int8_gemm.h>

#include "int8_gemm_internal.h"

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

#if !defined(VECMAT_INT8_GEMM_NEON)

/**
 * @brief -1 reject, 0 empty, 1 beta only, 2 product.
 */
static int int8_gemm_mode(
    const vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha)
{
    if (M < 0 || N < 0 || K < 0 || block <= 0) {
        return -1;
    }

    if (M == 0 || N == 0) {
        return 0;
    }

    if (!C || ldc < N) {
        return -1;
    }

    if (alpha == VM_F(0.0) || K == 0) {
        return 1;
    }

    if (!A || !B || !scales || lda < K || ldb < N || lds < N) {
        return -1;
    }

    return 2;
}

/**
 * @brief Write `beta * C`, or +0 when `beta` is 0.
 */
static void int8_gemm_scale_c(vm_float_t *C, const int ldc,
                              const int M, const int N, const vm_float_t beta)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            const size_t idx = (size_t)i * (size_t)ldc + (size_t)j;
            if (beta == VM_F(0.0)) {
                C[idx] = VM_F(0.0);
            } else {
                C[idx] = beta * C[idx];
            }
        }
    }
}

/**
 * @brief One `C` panel. The block scale multiplies the weight before `A`.
 */
static void int8_gemm_accum(
    vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            vm_float_t acc = VM_F(0.0);
            for (int k = 0; k < K; ++k) {
                const int blk = k / block;
                const vm_float_t s =
                    scales[(size_t)blk * (size_t)lds + (size_t)j];
                const vm_float_t w =
                    (vm_float_t)B[(size_t)k * (size_t)ldb + (size_t)j] * s;
                acc += A[(size_t)i * (size_t)lda + (size_t)k] * w;
            }

            const size_t idx = (size_t)i * (size_t)ldc + (size_t)j;
            if (beta == VM_F(0.0)) {
                C[idx] = alpha * acc;
            } else {
                C[idx] = alpha * acc + beta * C[idx];
            }
        }
    }
}

/**
 * @brief `vm_int8_gemm`. SIMD product when an x86 kernel is present.
 */
bool vm_int8_gemm(
    vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    const int mode = int8_gemm_mode(C, ldc, A, lda, B, ldb, scales, lds,
                                    M, N, K, block, alpha);

    if (mode < 0) {
        return false;
    }

    if (mode == 0) {
        return true;
    }

    if (mode == 1) {
        int8_gemm_scale_c(C, ldc, M, N, beta);
        return true;
    }

#if defined(VECMAT_INT8_GEMM_AVX512)
    if (vm_cpu_has(VM_CPU_AVX512F | VM_CPU_AVX512BW)) {
        int8_gemm_accum_avx512(C, ldc, A, lda, B, ldb, scales, lds,
                               M, N, K, block, alpha, beta);
        return true;
    }
#endif

#if defined(VECMAT_INT8_GEMM_AVX2)
    if (vm_cpu_has(VM_LEVEL_AVX2)) {
        int8_gemm_accum_avx2(C, ldc, A, lda, B, ldb, scales, lds,
                             M, N, K, block, alpha, beta);
        return true;
    }
#endif

    int8_gemm_accum(C, ldc, A, lda, B, ldb, scales, lds,
                    M, N, K, block, alpha, beta);

    return true;
}

#endif /* !VECMAT_INT8_GEMM_NEON */
