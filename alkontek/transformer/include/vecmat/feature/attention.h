// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_FEATURE_ATTENTION_H
#define VECMAT_FEATURE_ATTENTION_H

/**
 * @file
 * @brief Square causal attention with a grouped-query count.
 * @ingroup vecmat_ai
 *
 * Vendor feature. Not a width and not a `vm_dtype`.
 * Callers write `vm_attention`. `VECMAT_SYMBOL` selects the `32` or `64`
 * entry point. There is no core alias.
 *
 * The score matrix is not an argument and is not returned. A caller that
 * has a cache passes the K and V it wants to read. There is no KV-cache type.
 */

#include <vecmat.h>

#define vm_attention VECMAT_SYMBOL(vm_attention)

/**
 * @brief Causal scaled dot-product attention.
 *
 * Q, K, V, and `out` are row-major and tightly packed. The last dimension
 * is `head_dim`. Head `h`, token `t`, dimension `d` is at
 * `((h * seq + t) * head_dim) + d`. Q and `out` have
 * `n_kv_heads * groups` heads. K and V have `n_kv_heads` heads.
 * Query head `h` reads KV head `h / groups`. One `seq` is shared: the
 * mask is square. A non-square mask is not this function.
 *
 * For each query head, with `scale = 1 / sqrt(head_dim)`:
 *
 *     scores = scale * Q * K^T
 *     probs  = causal_softmax(scores)
 *     out    = probs * V
 *
 * Column `j > i` on score row `i` is masked. The calls are `vm_gemm` and
 * `vm_softmax_causal` (temperature 1). One `seq` by `seq` temporary holds
 * the scores and is freed before return.
 *
 * `out` may exactly alias `Q`. It must not overlap `K` or `V`. A null
 * pointer, a non-positive size, or a head count that overflows returns
 * false and does not write `out`. Allocation failure does the same.
 *
 * @param out        Output, same shape as `Q`. Unchanged on failure.
 * @param q          Queries.
 * @param k          Keys.
 * @param v          Values.
 * @param seq        Tokens. Must be positive. Rows and columns of the mask.
 * @param n_kv_heads Key and value heads. Must be positive.
 * @param groups     Query heads per key head. Must be positive.
 * @param head_dim   Contiguous row length. Must be positive.
 *
 * @return false when a pointer, a size, or the score allocation fails.
 */
VEC_API bool vm_attention(vm_float_t *out, const vm_float_t *q,
                          const vm_float_t *k, const vm_float_t *v, int seq,
                          int n_kv_heads, int groups, int head_dim);

#endif /* VECMAT_FEATURE_ATTENTION_H */
