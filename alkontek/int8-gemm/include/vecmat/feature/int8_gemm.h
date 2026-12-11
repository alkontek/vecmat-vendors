// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FEATURE_INT8_GEMM_H
#define VECMAT_FEATURE_INT8_GEMM_H

/**
 * @file
 * @brief Weight-only block-scale int8 GEMM.
 * @ingroup vecmat_ai
 *
 * Vendor feature. Not a width, not a `vm_dtype`, and not `vm_gemm_ukernel`.
 * Activations stay `vm_float_t`. Weights are symmetric int8 with one scale
 * per K-block and output column. The scale is inside the K sum.
 *
 * Callers write `vm_int8_gemm`. `VECMAT_SYMBOL` selects the `32` or `64`
 * entry point. int4 is not declared here.
 */

#include <stdint.h>

#include <vecmat.h>

#define vm_int8_gemm VECMAT_SYMBOL(vm_int8_gemm)

/**
 * @brief `C = alpha * A * dequant(B) + beta * C`, row-major.
 *
 * `A` is `M` by `K` activations (`lda >= K`). `B` is `K` by `N` int8
 * weights (`ldb >= N`). `scales` has `ceil(K / block)` rows and `N`
 * columns (`lds >= N`). Column `j` of block `k / block` is the scale for
 * `B[k, j]`. `C` is `M` by `N` (`ldc >= N`).
 *
 * For each output, with contraction off:
 *
 *     acc = 0
 *     for k in 0 .. K-1:
 *         s = scales[(k / block) * lds + j]
 *         acc += A[i, k] * ((vm_float_t)B[k, j] * s)
 *     C[i, j] = alpha * acc + beta * C[i, j]
 *
 * `beta == 0` writes `alpha * acc` and does not read `C`. A partial last
 * block uses the same scale row. Every int8 value, including -128, is
 * converted with a signed cast.
 *
 * `M == 0` or `N == 0` returns true and does not read or write. `K == 0`
 * or `alpha == 0` scales `C` by `beta` (or writes +0 when `beta == 0`)
 * and does not read `A`, `B`, or `scales`. A negative size, `block <= 0`,
 * a missing panel, or a leading dimension shorter than the contiguous
 * row returns false and does not write.
 *
 * On finite inputs the `vm_float_t` result differs from this expression
 * in IEEE-754 double by less than
 * `16 * max(K, 1) * VECMAT_EPSILON * (1 + |alpha| * sum_k |A * ((double)B * s)| + |beta * C_in|)`.
 * `C_in` is 0 when `beta == 0`.
 *
 * @param C      Output, `M` by `N`. Unchanged on failure.
 * @param ldc    Row stride of `C`. At least `N` when `M` and `N` are positive.
 * @param A      Activations, or NULL when the product is not read.
 * @param lda    Row stride of `A`. At least `K` when the product is read.
 * @param B      int8 weights, or NULL when the product is not read.
 * @param ldb    Row stride of `B`. At least `N` when the product is read.
 * @param scales Block scales, or NULL when the product is not read.
 * @param lds    Row stride of `scales`. At least `N` when the product is read.
 * @param M      Rows of `A` and `C`.
 * @param N      Columns of `B`, `scales`, and `C`.
 * @param K      Columns of `A` and rows of `B`.
 * @param block  K-block length. Must be greater than 0.
 * @param alpha  Scale of the product.
 * @param beta   Scale of the existing `C`. Zero skips the read.
 *
 * @return false when the arguments are rejected.
 */
VEC_API bool vm_int8_gemm(
    vm_float_t *C, int ldc,
    const vm_float_t *A, int lda,
    const int8_t *B, int ldb,
    const vm_float_t *scales, int lds,
    int M, int N, int K,
    int block,
    vm_float_t alpha, vm_float_t beta);

#endif /* VECMAT_FEATURE_INT8_GEMM_H */
