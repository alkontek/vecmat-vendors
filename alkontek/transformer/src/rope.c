// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * In-place Llama half-split RoPE. Pair `i` with `i + head_dim/2`.
 */

#include <limits.h>
#include <math.h>
#include <stddef.h>

#include <vecmat/feature/rope.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

/**
 * @brief True when the panels can be rotated.
 */
static int rope_ok(const vm_float_t *q, const vm_float_t *k, const int seq,
                   const int n_kv_heads, const int groups, const int head_dim,
                   const int rotary_dim, const int position,
                   const vm_float_t base)
{
    int n_q;

    if (!q || !k) {
        return 0;
    }
    if (seq <= 0 || n_kv_heads <= 0 || groups <= 0) {
        return 0;
    }
    if (head_dim <= 0 || (head_dim % 2) != 0) {
        return 0;
    }
    if (rotary_dim <= 0 || (rotary_dim % 2) != 0 || rotary_dim > head_dim) {
        return 0;
    }
    if (position < 0) {
        return 0;
    }
    if (seq > 1 && position > INT_MAX - (seq - 1)) {
        return 0;
    }
    if (!(base > VM_F(0.0)) || !isfinite(base)) {
        return 0;
    }
    if (n_kv_heads > INT_MAX / groups) {
        return 0;
    }

    n_q = n_kv_heads * groups;
    if ((size_t)head_dim > SIZE_MAX / (size_t)seq) {
        return 0;
    }
    {
        const size_t row = (size_t)seq * (size_t)head_dim;
        if ((size_t)n_q > SIZE_MAX / row || (size_t)n_kv_heads > SIZE_MAX / row) {
            return 0;
        }
    }

    return 1;
}

/**
 * @brief Rotate one half-split pair. `half` is `head_dim/2`.
 */
static void rope_pair(vm_float_t *row, const int i, const int half,
                      const vm_float_t c, const vm_float_t s)
{
    const vm_float_t x0 = row[i];
    const vm_float_t x1 = row[i + half];
    const vm_float_t x0c = x0 * c;
    const vm_float_t x1s = x1 * s;
    const vm_float_t x1c = x1 * c;
    const vm_float_t x0s = x0 * s;
    row[i] = x0c - x1s;
    row[i + half] = x1c + x0s;
}

/**
 * @brief In-place RoPE on Q and K.
 */
bool vm_rope(vm_float_t *q, vm_float_t *k, const int seq, const int n_kv_heads,
             const int groups, const int head_dim, const int rotary_dim,
             const int position, const vm_float_t base)
{
    int half;
    int n_pairs;
    int n_q;

    if (!rope_ok(q, k, seq, n_kv_heads, groups, head_dim, rotary_dim, position,
                 base)) {
        return false;
    }

    half = head_dim / 2;
    n_pairs = rotary_dim / 2;
    n_q = n_kv_heads * groups;

    for (int t = 0; t < seq; ++t) {
        const int pos = position + t;
        for (int i = 0; i < n_pairs; ++i) {
            const vm_float_t expnt =
                (VM_F(-2.0) * (vm_float_t)i) / (vm_float_t)rotary_dim;
            const vm_float_t inv = VECMAT_POW(base, expnt);
            const vm_float_t ang = (vm_float_t)pos * inv;
            const vm_float_t c = VECMAT_COS(ang);
            const vm_float_t s = VECMAT_SIN(ang);

            for (int h = 0; h < n_q; ++h) {
                vm_float_t *row =
                    q + ((size_t)h * (size_t)seq + (size_t)t) * (size_t)head_dim;
                rope_pair(row, i, half, c, s);
            }
            for (int h = 0; h < n_kv_heads; ++h) {
                vm_float_t *row =
                    k + ((size_t)h * (size_t)seq + (size_t)t) * (size_t)head_dim;
                rope_pair(row, i, half, c, s);
            }
        }
    }

    return true;
}
