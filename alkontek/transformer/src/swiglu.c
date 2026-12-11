// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * Fused `SiLU(gate) * up`. The SiLU value stays in a scalar.
 */

#include <vecmat/feature/swiglu.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

/**
 * @brief `y[i] = SiLU(gate[i]) * up[i]`.
 */
bool vm_swiglu(vm_float_t *y, const vm_float_t *gate, const vm_float_t *up,
               const int n)
{
    if (!y || !gate || !up || n <= 0) {
        return false;
    }

    for (int i = 0; i < n; ++i) {
        const vm_float_t g = gate[i];
        const vm_float_t u = up[i];
        const vm_float_t sig = VM_F(1.0) / (VM_F(1.0) + VECMAT_EXP(-g));
        y[i] = (g * sig) * u;
    }

    return true;
}
