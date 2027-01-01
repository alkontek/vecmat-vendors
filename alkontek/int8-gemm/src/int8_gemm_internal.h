// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_INT8_GEMM_INTERNAL_H
#define VECMAT_INT8_GEMM_INTERNAL_H

#include <vecmat/feature/int8_gemm.h>

#define int8_gemm_accum_avx2 VECMAT_SYMBOL(int8_gemm_accum_avx2)
#define int8_gemm_accum_avx512 VECMAT_SYMBOL(int8_gemm_accum_avx512)

/**
 * @brief AVX2 product panel. Same math as the scalar accumulator.
 */
void int8_gemm_accum_avx2(
    vm_float_t *C, int ldc,
    const vm_float_t *A, int lda,
    const int8_t *B, int ldb,
    const vm_float_t *scales, int lds,
    int M, int N, int K,
    int block, vm_float_t alpha, vm_float_t beta);

/**
 * @brief AVX-512BW product panel. Same math as the scalar accumulator.
 */
void int8_gemm_accum_avx512(
    vm_float_t *C, int ldc,
    const vm_float_t *A, int lda,
    const int8_t *B, int ldb,
    const vm_float_t *scales, int lds,
    int M, int N, int K,
    int block, vm_float_t alpha, vm_float_t beta);

#endif /* VECMAT_INT8_GEMM_INTERNAL_H */
