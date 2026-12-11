// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <string.h>

#include <vecmat.h>
#include <vecmat/feature/rope.h>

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
    const double tol = 64.0 * (double)EPSILON * (1.0 + fabs(expect));
    REQUIRE(fabs((double)got - expect) < tol + (double)EPSILON);
}

TEST_CASE(rope_position_zero_is_identity, "[rope]") {
    vm_float_t q[8] = {
        VM_F(1.0), VM_F(-2.0), VM_F(3.0), VM_F(-4.0),
        VM_F(0.5), VM_F(8.0), VM_F(-0.25), VM_F(1.5)
    };
    vm_float_t k[8] = {
        VM_F(-6.0), VM_F(7.0), VM_F(0.125), VM_F(-9.0),
        VM_F(2.0), VM_F(-3.0), VM_F(4.0), VM_F(-5.0)
    };
    vm_float_t q0[8];
    vm_float_t k0[8];

    memcpy(q0, q, sizeof q);
    memcpy(k0, k, sizeof k);
    REQUIRE(vm_rope(q, k, 1, 1, 1, 8, 8, 0, VM_F(10000.0)));
    for (int i = 0; i < 8; ++i) {
        REQUIRE(q[i] == q0[i]);
        REQUIRE(k[i] == k0[i]);
    }
}

TEST_CASE(rope_half_split_not_interleaved, "[rope]") {
    /* head_dim 4, full rotary. Pair (0, 2) and (1, 3), not (0, 1). */
    vm_float_t q[4] = { VM_F(1.0), VM_F(0.0), VM_F(0.0), VM_F(0.0) };
    vm_float_t k[4] = { VM_F(0.0), VM_F(0.0), VM_F(0.0), VM_F(0.0) };
    const double c = cos(1.0);
    const double s = sin(1.0);

    REQUIRE(vm_rope(q, k, 1, 1, 1, 4, 4, 1, VM_F(10000.0)));
    require_near(q[0], c);
    REQUIRE(q[1] == VM_F(0.0));
    require_near(q[2], s);
    REQUIRE(q[3] == VM_F(0.0));
    require_fill(k, 4, VM_F(0.0));
}

TEST_CASE(rope_partial_pairs_with_head_half, "[rope]") {
    /*
     * rotary_dim 2 of head_dim 4. Index 0 pairs with index 2.
     * Indexes 1 and 3 stay put. A prefix-local half would pair 0 with 1.
     */
    vm_float_t q[4] = { VM_F(1.0), VM_F(9.0), VM_F(0.0), VM_F(7.0) };
    vm_float_t k[4] = { VM_F(0.0), VM_F(4.0), VM_F(1.0), VM_F(5.0) };
    const double c = cos(1.0);
    const double s = sin(1.0);

    REQUIRE(vm_rope(q, k, 1, 1, 1, 4, 2, 1, VM_F(10000.0)));
    require_near(q[0], c);
    REQUIRE(q[1] == VM_F(9.0));
    require_near(q[2], s);
    REQUIRE(q[3] == VM_F(7.0));

    require_near(k[0], (double)VM_F(0.0) * c - 1.0 * s);
    REQUIRE(k[1] == VM_F(4.0));
    require_near(k[2], 1.0 * c + (double)VM_F(0.0) * s);
    REQUIRE(k[3] == VM_F(5.0));
}

TEST_CASE(rope_frequency_uses_rotary_dim, "[rope]") {
    /*
     * Pair i = 1 uses base^(-2/rotary_dim) = 10000^(-0.5) = 0.01.
     * head_dim in the exponent would be 10000^(-0.25) = 0.1.
     */
    vm_float_t q[8];
    vm_float_t k[8];
    const double ang = 0.01;
    fill_f(q, 8, VM_F(0.0));
    fill_f(k, 8, VM_F(0.0));
    q[1] = VM_F(1.0);

    REQUIRE(vm_rope(q, k, 1, 1, 1, 8, 4, 1, VM_F(10000.0)));
    REQUIRE(q[0] == VM_F(0.0));
    require_near(q[1], cos(ang));
    REQUIRE(q[2] == VM_F(0.0));
    REQUIRE(q[3] == VM_F(0.0));
    REQUIRE(q[4] == VM_F(0.0));
    require_near(q[5], sin(ang));
    REQUIRE(q[6] == VM_F(0.0));
    REQUIRE(q[7] == VM_F(0.0));
    REQUIRE(fabs((double)q[1] - cos(ang)) < fabs((double)q[1] - cos(0.1)));
    require_fill(k, 8, VM_F(0.0));
}

TEST_CASE(rope_sequence_heads_and_keys, "[rope]") {
    /*
     * [head, token, dim]. Two query heads, one key head, two tokens.
     * Token t uses position 5 + t. A 1 at head 1, token 0, dim 0 lands
     * at index 4 and rotates with index 5.
     */
    vm_float_t q[8];
    vm_float_t k[4];
    const double c0 = cos(5.0);
    const double s0 = sin(5.0);
    const double c1 = cos(6.0);
    const double s1 = sin(6.0);

    fill_f(q, 8, VM_F(0.0));
    fill_f(k, 4, VM_F(0.0));
    q[4] = VM_F(1.0);
    k[2] = VM_F(1.0);

    REQUIRE(vm_rope(q, k, 2, 1, 2, 2, 2, 5, VM_F(10000.0)));
    REQUIRE(q[0] == VM_F(0.0));
    REQUIRE(q[1] == VM_F(0.0));
    REQUIRE(q[2] == VM_F(0.0));
    REQUIRE(q[3] == VM_F(0.0));
    require_near(q[4], c0);
    require_near(q[5], s0);
    REQUIRE(q[6] == VM_F(0.0));
    REQUIRE(q[7] == VM_F(0.0));

    REQUIRE(k[0] == VM_F(0.0));
    REQUIRE(k[1] == VM_F(0.0));
    require_near(k[2], c1);
    require_near(k[3], s1);
    REQUIRE(fabs(c0 - c1) > 0.05);
}

TEST_CASE(rope_rejects_without_writing, "[rope]") {
    vm_float_t q[8];
    vm_float_t k[8];
    const vm_float_t sentinel = VM_F(7.5);

    fill_f(q, 8, sentinel);
    fill_f(k, 8, sentinel);

    REQUIRE(!vm_rope(NULL, k, 1, 1, 1, 4, 4, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, NULL, 1, 1, 1, 4, 4, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 0, 1, 1, 4, 4, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, -1, 1, 1, 4, 4, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 1, 0, 1, 4, 4, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 0, 4, 4, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 3, 2, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 4, 3, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 4, 0, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 4, 6, 0, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 4, 4, -1, VM_F(10000.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 4, 4, 0, VM_F(0.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 4, 4, 0, VM_F(-2.0)));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 4, 4, 0, (vm_float_t)NAN));
    REQUIRE(!vm_rope(q, k, 1, 1, 1, 4, 4, 0, INFINITY));
    require_fill(q, 8, sentinel);
    require_fill(k, 8, sentinel);
}
