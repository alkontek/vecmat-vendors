// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FEATURE_SWIGLU_H
#define VECMAT_FEATURE_SWIGLU_H

/**
 * @file
 * @brief Fused SwiGLU: `SiLU(gate) * up`.
 * @ingroup vecmat_ai
 *
 * Vendor feature. Not a width and not a `vm_dtype`.
 * Callers write `vm_swiglu`. `VECMAT_SYMBOL` selects the `32` or `64`
 * entry point. There is no core alias.
 *
 * The product is one loop. The SiLU value is not stored, so this does not
 * call `vm_array_silu`. The SiLU step is the same expression as that
 * function: `x * (1 / (1 + exp(-x)))`, with `VECMAT_EXP`.
 */

#include <vecmat.h>

#define vm_swiglu VECMAT_SYMBOL(vm_swiglu)

/**
 * @brief `y[i] = SiLU(gate[i]) * up[i]`.
 *
 * `gate`, `up`, and `y` have length `n`. `y` may exactly alias `gate` or
 * `up`. A partial overlap is caller error. No allocation.
 *
 * A null pointer or `n <= 0` returns false and does not write `y`.
 *
 * On finite inputs the result differs from the same steps in IEEE-754
 * double by less than
 * `32 * VECMAT_EPSILON * (1 + |gate|) * (1 + |up|)` absolute.
 * The SiLU step matches `vm_array_silu`: `+inf` stays `+inf` before the
 * multiply by `up`, and `-inf` or a NaN in `gate` yields a NaN before
 * that multiply.
 *
 * @param y    Output; length `n`. Unchanged on failure.
 * @param gate Gate input; length `n`.
 * @param up   Up input; length `n`.
 * @param n    Element count. Must be positive.
 *
 * @return false when a pointer or the count is invalid.
 */
VEC_API bool vm_swiglu(vm_float_t *y, const vm_float_t *gate,
                       const vm_float_t *up, int n);

#endif /* VECMAT_FEATURE_SWIGLU_H */
