// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FEATURE_ROPE_H
#define VECMAT_FEATURE_ROPE_H

/**
 * @file
 * @brief In-place Llama half-split rotary embedding.
 * @ingroup vecmat_ai
 *
 * Vendor feature. Not a width and not a `vm_dtype`.
 * Callers write `vm_rope`. `VECMAT_SYMBOL` selects the `32` or `64`
 * entry point. There is no core alias.
 *
 * This is not the interleaved `(2i, 2i+1)` layout. Index `i` pairs with
 * `i + head_dim/2`.
 */

#include <vecmat.h>

#define vm_rope VECMAT_SYMBOL(vm_rope)

/**
 * @brief Rotate Q and K in place.
 *
 * Both panels are row-major and tightly packed. The last dimension is
 * `head_dim`. Head `h`, token `t`, dimension `d` is at
 * `((h * seq + t) * head_dim) + d`.
 *
 * `groups` is the number of query heads that share one key head, the same
 * count `vm_attention` uses. Q has `n_kv_heads * groups` heads. K has
 * `n_kv_heads` heads. Every head at token `t` uses position `position + t`.
 * There is no batch dimension and no KV-cache type.
 *
 * `head_dim` and `rotary_dim` are even, and `rotary_dim` is a prefix of
 * `head_dim` (`0 < rotary_dim <= head_dim`). Pair `i` for
 * `i` in `0 .. rotary_dim/2 - 1` is
 *
 *     inv = base ^ (-2 * i / rotary_dim)
 *     ang = (position + t) * inv
 *     x0, x1 = x[i], x[i + head_dim/2]
 *     x[i]            = x0 * cos(ang) - x1 * sin(ang)
 *     x[i + head_dim/2] = x1 * cos(ang) + x0 * sin(ang)
 *
 * The pair offset stays `head_dim/2` when `rotary_dim < head_dim`. Indexes
 * that are not in one of those pairs are left unchanged.
 *
 * `base` must be finite and greater than 0. `position` must be greater
 * than or equal to 0, and `position + seq - 1` must fit in `int`.
 * A null pointer or a rejected size returns false and does not write.
 * No allocation.
 *
 * @param q          Query panel, updated in place.
 * @param k          Key panel, updated in place.
 * @param seq        Tokens per head. Must be positive.
 * @param n_kv_heads Key heads. Must be positive.
 * @param groups     Query heads per key head. Must be positive.
 * @param head_dim   Even head length. Must be positive.
 * @param rotary_dim Even prefix length. Must be positive and at most `head_dim`.
 * @param position   Position of token 0. Must be greater than or equal to 0.
 * @param base       Frequency base. Finite and greater than 0.
 *
 * @return false when a pointer, a size, or `base` is invalid.
 */
VEC_API bool vm_rope(vm_float_t *q, vm_float_t *k, int seq, int n_kv_heads,
                     int groups, int head_dim, int rotary_dim, int position,
                     vm_float_t base);

#endif /* VECMAT_FEATURE_ROPE_H */
