// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * NEON body of `vm_int8_gemm`. Same contract as the scalar reference.
 * Compiled only for AArch64. A host compiler that sees this file omits
 * the body and defines no symbol.
 */

#include <stddef.h>
#include <stdint.h>

#include <vecmat/feature/int8_gemm.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))

#include <arm_neon.h>
#include <stdalign.h>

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
 * @brief One output. Scale, then activation, then add. No contraction.
 */
static void int8_gemm_at(
    vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int i, const int j, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    vm_float_t acc = VM_F(0.0);
    for (int k = 0; k < K; ++k) {
        const int blk = k / block;
        const vm_float_t s = scales[(size_t)blk * (size_t)lds + (size_t)j];
        const vm_float_t w = (vm_float_t)B[(size_t)k * (size_t)ldb + (size_t)j] * s;
        acc += A[(size_t)i * (size_t)lda + (size_t)k] * w;
    }

    const size_t idx = (size_t)i * (size_t)ldc + (size_t)j;
    if (beta == VM_F(0.0)) {
        C[idx] = alpha * acc;
    } else {
        C[idx] = alpha * acc + beta * C[idx];
    }
}

#if defined(VECMAT_USE_F64)

/**
 * @brief Two columns per step. Tail uses the scalar element.
 */
static void int8_gemm_row(
    vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int i, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    int j = 0;
    for (; j + 2 <= N; j += 2) {
        float64x2_t acc = vdupq_n_f64(0.0);
        for (int k = 0; k < K; ++k) {
            const int blk = k / block;
            const vm_float_t a = A[(size_t)i * (size_t)lda + (size_t)k];
            const int8_t *wp = B + (size_t)k * (size_t)ldb + (size_t)j;
            const vm_float_t *sp = scales + (size_t)blk * (size_t)lds + (size_t)j;
            alignas(16) vm_float_t bv[2];
            bv[0] = (vm_float_t)wp[0];
            bv[1] = (vm_float_t)wp[1];
            const float64x2_t w = vmulq_f64(vld1q_f64(bv), vld1q_f64(sp));
            acc = vaddq_f64(acc, vmulq_f64(w, vdupq_n_f64(a)));
        }

        alignas(16) vm_float_t outv[2];
        vst1q_f64(outv, acc);
        for (int t = 0; t < 2; ++t) {
            const size_t idx = (size_t)i * (size_t)ldc + (size_t)(j + t);
            if (beta == VM_F(0.0)) {
                C[idx] = alpha * outv[t];
            } else {
                C[idx] = alpha * outv[t] + beta * C[idx];
            }
        }
    }

    for (; j < N; ++j) {
        int8_gemm_at(C, ldc, A, lda, B, ldb, scales, lds,
                     i, j, K, block, alpha, beta);
    }
}

#else

/**
 * @brief Four columns per step. Tail uses the scalar element.
 */
static void int8_gemm_row(
    vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int i, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    int j = 0;
    for (; j + 4 <= N; j += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int k = 0; k < K; ++k) {
            const int blk = k / block;
            const vm_float_t a = A[(size_t)i * (size_t)lda + (size_t)k];
            const int8_t *wp = B + (size_t)k * (size_t)ldb + (size_t)j;
            const vm_float_t *sp = scales + (size_t)blk * (size_t)lds + (size_t)j;
            alignas(8) int16_t h[4];
            h[0] = (int16_t)wp[0];
            h[1] = (int16_t)wp[1];
            h[2] = (int16_t)wp[2];
            h[3] = (int16_t)wp[3];
            const float32x4_t bf = vcvtq_f32_s32(vmovl_s16(vld1_s16(h)));
            const float32x4_t w = vmulq_f32(bf, vld1q_f32(sp));
            acc = vaddq_f32(acc, vmulq_f32(w, vdupq_n_f32(a)));
        }

        alignas(16) vm_float_t outv[4];
        vst1q_f32(outv, acc);
        for (int t = 0; t < 4; ++t) {
            const size_t idx = (size_t)i * (size_t)ldc + (size_t)(j + t);
            if (beta == VM_F(0.0)) {
                C[idx] = alpha * outv[t];
            } else {
                C[idx] = alpha * outv[t] + beta * C[idx];
            }
        }
    }

    for (; j < N; ++j) {
        int8_gemm_at(C, ldc, A, lda, B, ldb, scales, lds,
                     i, j, K, block, alpha, beta);
    }
}

#endif

/**
 * @brief NEON `vm_int8_gemm`.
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

    for (int i = 0; i < M; ++i) {
        int8_gemm_row(C, ldc, A, lda, B, ldb, scales, lds,
                      i, N, K, block, alpha, beta);
    }

    return true;
}

#endif /* aarch64 NEON */
