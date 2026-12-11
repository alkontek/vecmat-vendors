// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <limits.h>
#include <math.h>
#include <stddef.h>

#include <vecmat.h>
#include <vecmat/feature/attention.h>

#include "unitest.h"

static void fill_f(vm_float_t *p, const int n, const vm_float_t v)
{
    for (int i = 0; i < n; ++i) {
        p[i] = v;
    }
}

static void require_fill(const vm_float_t *p, const int n, const vm_float_t v)
{
    for (int i = 0; i < n; ++i) {
        REQUIRE(p[i] == v);
    }
}

static void require_near(const vm_float_t got, const double expect)
{
    const double tol = 128.0 * 16.0 * (double)EPSILON * (1.0 + fabs(expect));
    REQUIRE(fabs((double)got - expect) < tol + (double)EPSILON);
}

/**
 * @brief Same causal softmax steps as `vm_softmax_causal`, in double.
 */
static void softmax_causal_d(double *dst, const double *src, const int n)
{
    for (int i = 0; i < n; ++i) {
        const int used = i + 1;
        double maxv = src[(size_t)i * (size_t)n];
        double sum = 0.0;

        for (int j = 1; j < used; ++j) {
            if (src[(size_t)i * (size_t)n + (size_t)j] > maxv) {
                maxv = src[(size_t)i * (size_t)n + (size_t)j];
            }
        }
        for (int j = 0; j < used; ++j) {
            const double e = exp(src[(size_t)i * (size_t)n + (size_t)j] - maxv);
            dst[(size_t)i * (size_t)n + (size_t)j] = e;
            sum += e;
        }
        for (int j = 0; j < used; ++j) {
            dst[(size_t)i * (size_t)n + (size_t)j] /= sum;
        }
        for (int j = used; j < n; ++j) {
            dst[(size_t)i * (size_t)n + (size_t)j] = 0.0;
        }
    }
}

/**
 * @brief One head of the attention expression, in double.
 */
static void attention_head_d(double *out, const double *q, const double *k,
                             const double *v, const int seq, const int head_dim)
{
    double scores[16 * 16];
    double probs[16 * 16];
    const double scale = 1.0 / sqrt((double)head_dim);

    REQUIRE(seq <= 16);
    for (int i = 0; i < seq; ++i) {
        for (int j = 0; j < seq; ++j) {
            double acc = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                acc += q[(size_t)i * (size_t)head_dim + (size_t)d] *
                       k[(size_t)j * (size_t)head_dim + (size_t)d];
            }
            scores[(size_t)i * (size_t)seq + (size_t)j] = scale * acc;
        }
    }
    softmax_causal_d(probs, scores, seq);
    for (int i = 0; i < seq; ++i) {
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int j = 0; j < seq; ++j) {
                acc += probs[(size_t)i * (size_t)seq + (size_t)j] *
                       v[(size_t)j * (size_t)head_dim + (size_t)d];
            }
            out[(size_t)i * (size_t)head_dim + (size_t)d] = acc;
        }
    }
}

TEST_CASE(attention_single_token_exact, "[attention]") {
    const vm_float_t q[1] = { VM_F(1.0) };
    const vm_float_t k[1] = { VM_F(1.0) };
    const vm_float_t v[1] = { VM_F(3.0) };
    vm_float_t out[1] = { VM_F(0.0) };

    REQUIRE(vm_attention(out, q, k, v, 1, 1, 1, 1));
    REQUIRE(out[0] == VM_F(3.0));
}

TEST_CASE(attention_causal_ignores_future, "[attention]") {
    const vm_float_t q[2] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t k[2] = { VM_F(1.0), VM_F(100.0) };
    const vm_float_t v[2] = { VM_F(4.0), VM_F(7.0) };
    vm_float_t out[2] = { VM_F(-1.0), VM_F(-1.0) };

    REQUIRE(vm_attention(out, q, k, v, 2, 1, 1, 1));
    REQUIRE(out[0] == VM_F(4.0));
    require_near(out[1], 7.0);
}

TEST_CASE(attention_gqa_groups_share_kv, "[attention]") {
    /* h / groups, not h % n_kv. Heads 0 and 1 share V=10. Heads 2 and 3 use 20. */
    const vm_float_t q[4] = { VM_F(1.0), VM_F(2.0), VM_F(3.0), VM_F(4.0) };
    const vm_float_t k[2] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t v[2] = { VM_F(10.0), VM_F(20.0) };
    vm_float_t out[4];

    fill_f(out, 4, VM_F(-1.0));
    REQUIRE(vm_attention(out, q, k, v, 1, 2, 2, 1));
    REQUIRE(out[0] == VM_F(10.0));
    REQUIRE(out[1] == VM_F(10.0));
    REQUIRE(out[2] == VM_F(20.0));
    REQUIRE(out[3] == VM_F(20.0));
}

TEST_CASE(attention_mha_heads_do_not_mix, "[attention]") {
    const vm_float_t q[2] = { VM_F(3.0), VM_F(5.0) };
    const vm_float_t k[2] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t v[2] = { VM_F(8.0), VM_F(9.0) };
    vm_float_t out[2] = { VM_F(0.0), VM_F(0.0) };

    REQUIRE(vm_attention(out, q, k, v, 1, 2, 1, 1));
    REQUIRE(out[0] == VM_F(8.0));
    REQUIRE(out[1] == VM_F(9.0));
}

TEST_CASE(attention_matches_double, "[attention]") {
    enum { SEQ = 3, DIM = 2, KV = 1, GROUPS = 2, NQ = 2 };
    vm_float_t q[NQ * SEQ * DIM];
    vm_float_t k[KV * SEQ * DIM];
    vm_float_t v[KV * SEQ * DIM];
    vm_float_t out[NQ * SEQ * DIM];
    double qd[NQ * SEQ * DIM];
    double kd[KV * SEQ * DIM];
    double vd[KV * SEQ * DIM];
    double want[SEQ * DIM];

    for (int i = 0; i < NQ * SEQ * DIM; ++i) {
        q[i] = (vm_float_t)((i % 5) - 2);
        qd[i] = (double)q[i];
    }
    for (int i = 0; i < KV * SEQ * DIM; ++i) {
        k[i] = (vm_float_t)((i % 3) - 1);
        v[i] = (vm_float_t)(i + 1);
        kd[i] = (double)k[i];
        vd[i] = (double)v[i];
    }
    q[0] = VM_F(1.0);
    qd[0] = 1.0;

    REQUIRE(vm_attention(out, q, k, v, SEQ, KV, GROUPS, DIM));
    for (int h = 0; h < NQ; ++h) {
        attention_head_d(want, qd + (size_t)h * SEQ * DIM, kd, vd, SEQ, DIM);
        for (int i = 0; i < SEQ * DIM; ++i) {
            require_near(out[(size_t)h * SEQ * DIM + (size_t)i], want[i]);
        }
    }
    {
        int differ = 0;
        for (int i = 0; i < SEQ * DIM; ++i) {
            if (out[i] != out[SEQ * DIM + i]) {
                differ = 1;
            }
        }
        REQUIRE(differ);
    }
}

TEST_CASE(attention_rejects_without_writing, "[attention]") {
    const vm_float_t q[4] = { VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0) };
    const vm_float_t k[2] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t v[2] = { VM_F(1.0), VM_F(1.0) };
    vm_float_t out[4];
    const vm_float_t sentinel = VM_F(7.5);

    fill_f(out, 4, sentinel);
    REQUIRE(!vm_attention(NULL, q, k, v, 2, 1, 1, 1));
    REQUIRE(!vm_attention(out, NULL, k, v, 2, 1, 1, 1));
    REQUIRE(!vm_attention(out, q, NULL, v, 2, 1, 1, 1));
    REQUIRE(!vm_attention(out, q, k, NULL, 2, 1, 1, 1));
    REQUIRE(!vm_attention(out, q, k, v, 0, 1, 1, 1));
    REQUIRE(!vm_attention(out, q, k, v, -1, 1, 1, 1));
    REQUIRE(!vm_attention(out, q, k, v, 2, 0, 1, 1));
    REQUIRE(!vm_attention(out, q, k, v, 2, 1, 0, 1));
    REQUIRE(!vm_attention(out, q, k, v, 2, 1, 1, 0));
    REQUIRE(!vm_attention(out, q, k, v, 2, 1, 1, -4));
    REQUIRE(!vm_attention(out, q, k, v, 2, INT_MAX, 2, 1));
    require_fill(out, 4, sentinel);
}
