// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * Scalar reference and public entry for `vm_i8_gemm`. On x86-64 the
 * product uses AVX-512 VNNI when that kernel is compiled and the CPU
 * reports AVX-512F, AVX-512BW, and AVX-512 VNNI.
 */

#include <stddef.h>
#include <stdint.h>

#include <vecmat/cpu.h>
#include <vecmat/feature/vnni.h>

#include "vnni_internal.h"

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

/**
 * @brief -1 reject, 0 empty, 1 beta only, 2 product.
 */
static int i8_gemm_mode(
    const vm_float_t *C, const int ldc,
    const int8_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *a_scales, const int ldsa,
    const vm_float_t *b_scales, const int ldsb,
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

    if (!A || !B || !a_scales || !b_scales ||
        lda < K || ldb < N || ldsb < N) {
        return -1;
    }

    if (ldsa < i8_gemm_nblk(K, block)) {
        return -1;
    }

    return 2;
}

/**
 * @brief Write `beta * C`, or +0 when `beta` is 0.
 */
static void i8_gemm_scale_c(vm_float_t *C, const int ldc,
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
 * @brief One `C` panel. Integer dots stay in the K-block; scales apply after.
 */
static void i8_gemm_accum(
    vm_float_t *C, const int ldc,
    const int8_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *a_scales, const int ldsa,
    const vm_float_t *b_scales, const int ldsb,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            vm_float_t acc = VM_F(0.0);
            for (int k0 = 0; k0 < K; k0 += block) {
                const int kend = (k0 + block < K) ? (k0 + block) : K;
                const int blk = k0 / block;
                int32_t dot = 0;
                for (int k = k0; k < kend; ++k) {
                    const int32_t a =
                        (int32_t)A[(size_t)i * (size_t)lda + (size_t)k];
                    const int32_t b =
                        (int32_t)B[(size_t)k * (size_t)ldb + (size_t)j];
                    dot += a * b;
                }
                const vm_float_t as =
                    a_scales[(size_t)i * (size_t)ldsa + (size_t)blk];
                const vm_float_t bs =
                    b_scales[(size_t)blk * (size_t)ldsb + (size_t)j];
                acc += (vm_float_t)dot * as * bs;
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
 * @brief `vm_i8_gemm`. VNNI product when that x86 kernel is present.
 */
bool vm_i8_gemm(
    vm_float_t *C, const int ldc,
    const int8_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *a_scales, const int ldsa,
    const vm_float_t *b_scales, const int ldsb,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    const int mode = i8_gemm_mode(C, ldc, A, lda, B, ldb, a_scales, ldsa,
                                  b_scales, ldsb, M, N, K, block, alpha);

    if (mode < 0) {
        return false;
    }

    if (mode == 0) {
        return true;
    }

    if (mode == 1) {
        i8_gemm_scale_c(C, ldc, M, N, beta);
        return true;
    }

#if defined(VECMAT_VNNI_I8)
    if (vm_cpu_has(VM_CPU_AVX512F | VM_CPU_AVX512BW) &&
        vm_cpu_has_x86_ext(VM_CPU_X86_AVX512VNNI)) {
        i8_gemm_accum_vnni(C, ldc, A, lda, B, ldb, a_scales, ldsa,
                           b_scales, ldsb, M, N, K, block, alpha, beta);
        return true;
    }
#endif

    i8_gemm_accum(C, ldc, A, lda, B, ldb, a_scales, ldsa, b_scales, ldsb,
                  M, N, K, block, alpha, beta);

    return true;
}
