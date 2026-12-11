// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * Square causal attention. Scores are a temporary, not an argument.
 */

#include <limits.h>
#include <stddef.h>
#include <stdlib.h>

#include <vecmat/feature/attention.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

/**
 * @brief True when the panels can be attended.
 */
static int attention_ok(const vm_float_t *out, const vm_float_t *q,
                        const vm_float_t *k, const vm_float_t *v, const int seq,
                        const int n_kv_heads, const int groups,
                        const int head_dim)
{
    int n_q;
    size_t head_n;

    if (!out || !q || !k || !v) {
        return 0;
    }
    if (seq <= 0 || n_kv_heads <= 0 || groups <= 0 || head_dim <= 0) {
        return 0;
    }
    if (n_kv_heads > INT_MAX / groups) {
        return 0;
    }
    if ((size_t)seq > (size_t)INT_MAX / (size_t)seq) {
        return 0;
    }
    if ((size_t)head_dim > (size_t)INT_MAX / (size_t)seq) {
        return 0;
    }

    n_q = n_kv_heads * groups;
    head_n = (size_t)seq * (size_t)head_dim;
    if ((size_t)n_q > SIZE_MAX / head_n || (size_t)n_kv_heads > SIZE_MAX / head_n) {
        return 0;
    }

    return 1;
}

/**
 * @brief One query head: scale `Q K^T`, causal softmax, then `probs V`.
 */
static bool attention_head(vm_float_t *out, const vm_float_t *q,
                           const vm_float_t *k, const vm_float_t *v,
                           vm_float_t *scores, const int seq, const int head_dim,
                           const vm_float_t scale)
{
    vm_gemm(scores, seq, q, head_dim, k, head_dim, seq, seq, head_dim, scale,
            VM_F(0.0), false, true, VM_LAYOUT_ROW_MAJOR);
    if (!vm_softmax_causal(scores, scores, seq, seq, VM_F(1.0))) {
        return false;
    }
    vm_gemm(out, head_dim, scores, seq, v, head_dim, seq, head_dim, seq,
            VM_F(1.0), VM_F(0.0), false, false, VM_LAYOUT_ROW_MAJOR);
    return true;
}

/**
 * @brief Causal GQA. Query head `h` reads KV head `h / groups`.
 */
bool vm_attention(vm_float_t *out, const vm_float_t *q, const vm_float_t *k,
                  const vm_float_t *v, const int seq, const int n_kv_heads,
                  const int groups, const int head_dim)
{
    int n_q;
    size_t head_n;
    vm_float_t scale;
    vm_float_t *scores;

    if (!attention_ok(out, q, k, v, seq, n_kv_heads, groups, head_dim)) {
        return false;
    }

    n_q = n_kv_heads * groups;
    head_n = (size_t)seq * (size_t)head_dim;
    scale = VM_F(1.0) / VECMAT_SQRT((vm_float_t)head_dim);
    scores = (vm_float_t *)malloc((size_t)seq * (size_t)seq * sizeof(vm_float_t));
    if (!scores) {
        return false;
    }

    for (int h = 0; h < n_q; ++h) {
        const int kv = h / groups;
        if (!attention_head(out + (size_t)h * head_n, q + (size_t)h * head_n,
                            k + (size_t)kv * head_n, v + (size_t)kv * head_n,
                            scores, seq, head_dim, scale)) {
            free(scores);
            return false;
        }
    }

    free(scores);
    return true;
}
