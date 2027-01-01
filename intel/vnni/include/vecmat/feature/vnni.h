// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FEATURE_VNNI_H
#define VECMAT_FEATURE_VNNI_H

/**
 * @file
 * @brief Signed int8 by int8 block-scale GEMM.
 * @ingroup vecmat_ai
 *
 * Vendor feature. Not a width, not a `vm_dtype`, and not `vm_gemm_ukernel`.
 * Activations and weights are signed int8. Each K-block of an output row
 * has one activation scale, and each K-block of an output column has one
 * weight scale. The integer products accumulate in int32 inside the block.
 * The two scales apply after that integer dot.
 *
 * Callers write `vm_i8_gemm`. `VECMAT_SYMBOL` selects the `32` or `64`
 * entry point. This is not `vm_int8_gemm`: that name keeps float
 * activations. AVX-512 VNNI is an internal fast path when the CPU reports
 * it. AVX-512 VBMI is unused.
 */

#include <stdint.h>

#include <vecmat.h>

#define vm_i8_gemm VECMAT_SYMBOL(vm_i8_gemm)

/**
 * @brief `C = alpha * dequant(A) * dequant(B) + beta * C`, row-major.
 *
 * `A` is `M` by `K` int8 activations (`lda >= K`). `B` is `K` by `N` int8
 * weights (`ldb >= N`). `a_scales` is `M` by `ceil(K / block)`
 * (`ldsa >= ceil(K / block)`). `b_scales` is `ceil(K / block)` by `N`
 * (`ldsb >= N`). `C` is `M` by `N` (`ldc >= N`).
 *
 * For each output, with contraction off:
 *
 *     acc = 0
 *     for each block b covering k in [b * block, min(K, (b + 1) * block)):
 *         dot = sum_k (int32)A[i, k] * (int32)B[k, j]
 *         acc += (vm_float_t)dot * a_scales[i, b] * b_scales[b, j]
 *     C[i, j] = alpha * acc + beta * C[i, j]
 *
 * `beta == 0` writes `alpha * acc` and does not read `C`. A partial last
 * block uses that block's scale pair. `block > K` is one scale column and
 * one scale row. Every int8 value, including -128, stays signed.
 *
 * One block of length `block` with `|A|` and `|B|` at most 128 fits in
 * int32 when `block * 16384` is below `2^31 - 1`. Callers keep `block`
 * in that range.
 *
 * `M == 0` or `N == 0` returns true and does not read or write. `K == 0`
 * or `alpha == 0` scales `C` by `beta` (or writes +0 when `beta == 0`)
 * and does not read `A`, `B`, `a_scales`, or `b_scales`. A negative size,
 * `block <= 0`, a missing panel, or a leading dimension shorter than the
 * contiguous row returns false and does not write.
 *
 * On finite inputs the `vm_float_t` result differs from this expression
 * in IEEE-754 double by less than
 * `16 * max(nblk, 1) * VECMAT_EPSILON * (1 + |alpha| * sum_b |dot_b * a_s * b_s| + |beta * C_in|)`,
 * where `nblk = ceil(K / block)`, `dot_b` is the int32 block dot, and
 * `C_in` is 0 when `beta == 0`.
 *
 * @param C        Output, `M` by `N`. Unchanged on failure.
 * @param ldc      Row stride of `C`. At least `N` when `M` and `N` are positive.
 * @param A        int8 activations, or NULL when the product is not read.
 * @param lda      Row stride of `A`. At least `K` when the product is read.
 * @param B        int8 weights, or NULL when the product is not read.
 * @param ldb      Row stride of `B`. At least `N` when the product is read.
 * @param a_scales Activation block scales, or NULL when the product is not read.
 * @param ldsa     Row stride of `a_scales`. At least `ceil(K / block)` when the product is read.
 * @param b_scales Weight block scales, or NULL when the product is not read.
 * @param ldsb     Row stride of `b_scales`. At least `N` when the product is read.
 * @param M        Rows of `A`, `a_scales`, and `C`.
 * @param N        Columns of `B`, `b_scales`, and `C`.
 * @param K        Columns of `A` and rows of `B`.
 * @param block    K-block length. Must be greater than 0.
 * @param alpha    Scale of the product.
 * @param beta     Scale of the existing `C`. Zero skips the read.
 *
 * @return false when the arguments are rejected.
 */
VEC_API bool vm_i8_gemm(
    vm_float_t *C, int ldc,
    const int8_t *A, int lda,
    const int8_t *B, int ldb,
    const vm_float_t *a_scales, int ldsa,
    const vm_float_t *b_scales, int ldsb,
    int M, int N, int K,
    int block,
    vm_float_t alpha, vm_float_t beta);

#endif /* VECMAT_FEATURE_VNNI_H */
