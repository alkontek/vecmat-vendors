// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_VNNI_INTERNAL_H
#define VECMAT_VNNI_INTERNAL_H

#include <vecmat/feature/vnni.h>

#define i8_gemm_accum_vnni VECMAT_SYMBOL(i8_gemm_accum_vnni)

/**
 * @brief Number of K-blocks for a positive `K` and `block`.
 */
static inline int i8_gemm_nblk(const int K, const int block)
{
    return K / block + (K % block != 0);
}

/**
 * @brief AVX-512 VNNI product panel. Same math as the scalar accumulator.
 */
void i8_gemm_accum_vnni(
    vm_float_t *C, int ldc,
    const int8_t *A, int lda,
    const int8_t *B, int ldb,
    const vm_float_t *a_scales, int ldsa,
    const vm_float_t *b_scales, int ldsb,
    int M, int N, int K,
    int block, vm_float_t alpha, vm_float_t beta);

#endif /* VECMAT_VNNI_INTERNAL_H */
