// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <string.h>

#include <vecmat.h>
#include <vecmat/feature/swiglu.h>

#include "unitest.h"

/**
 * @brief Same bit pattern, including NaN and signed zero.
 */
static int same_float(const vm_float_t a, const vm_float_t b)
{
    if (isnan(a) && isnan(b)) {
        return 1;
    }
    if (a == b && signbit(a) == signbit(b)) {
        return 1;
    }
    return 0;
}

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

/**
 * @brief `vm_array_silu`, then one multiply by `up`.
 */
static void silu_then_up(vm_float_t *y, const vm_float_t *gate,
                         const vm_float_t *up, const int n)
{
    REQUIRE(vm_array_silu(y, gate, n));
    for (int i = 0; i < n; ++i) {
        y[i] = y[i] * up[i];
    }
}

TEST_CASE(swiglu_matches_silu_times_up, "[swiglu]") {
    const vm_float_t gate[] = {
        VM_F(0.0), VM_F(1.0), VM_F(-1.0), VM_F(2.0), VM_F(-2.0),
        VM_F(0.5), VM_F(-0.5), VM_F(20.0), VM_F(-20.0),
        VM_F(800.0), VM_F(-800.0), INFINITY, -INFINITY, NAN
    };
    const vm_float_t up[] = {
        VM_F(1.0), VM_F(-3.0), VM_F(0.5), VM_F(4.0), VM_F(-1.0),
        VM_F(2.0), VM_F(8.0), VM_F(-0.25), VM_F(1.0),
        VM_F(0.5), VM_F(-2.0), VM_F(3.0), VM_F(1.0), VM_F(2.0)
    };
    enum { N = (int)(sizeof(gate) / sizeof(gate[0])) };
    vm_float_t y[N];
    vm_float_t ref[N];
    vm_float_t neg0 = VM_F(0.0);

    silu_then_up(ref, gate, up, N);
    REQUIRE(vm_swiglu(y, gate, up, N));
    for (int i = 0; i < N; ++i) {
        REQUIRE(same_float(y[i], ref[i]));
    }

    neg0 = -neg0;
    {
        const vm_float_t g = neg0;
        const vm_float_t u = VM_F(4.0);
        vm_float_t one;
        vm_float_t want;
        silu_then_up(&want, &g, &u, 1);
        REQUIRE(vm_swiglu(&one, &g, &u, 1));
        REQUIRE(same_float(one, want));
    }
}

TEST_CASE(swiglu_aliases_inputs, "[swiglu]") {
    const vm_float_t gate[] = { VM_F(1.0), VM_F(-1.0), VM_F(0.5), VM_F(2.0) };
    const vm_float_t up[] = { VM_F(3.0), VM_F(-2.0), VM_F(4.0), VM_F(0.25) };
    enum { N = 4 };
    vm_float_t y[N];
    vm_float_t gate_alias[N];
    vm_float_t up_alias[N];
    vm_float_t ref[N];

    silu_then_up(ref, gate, up, N);
    memcpy(gate_alias, gate, sizeof gate);
    memcpy(up_alias, up, sizeof up);

    REQUIRE(vm_swiglu(y, gate, up, N));
    REQUIRE(vm_swiglu(gate_alias, gate_alias, up, N));
    REQUIRE(vm_swiglu(up_alias, gate, up_alias, N));
    for (int i = 0; i < N; ++i) {
        REQUIRE(y[i] == ref[i]);
        REQUIRE(gate_alias[i] == ref[i]);
        REQUIRE(up_alias[i] == ref[i]);
    }
}

TEST_CASE(swiglu_rejects_without_writing, "[swiglu]") {
    const vm_float_t gate[4] = { VM_F(1.0), VM_F(-2.0), VM_F(3.0), VM_F(0.5) };
    const vm_float_t up[4] = { VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0) };
    vm_float_t y[5];
    const vm_float_t sentinel = VM_F(7.5);

    fill_f(y, 5, sentinel);
    REQUIRE(!vm_swiglu(NULL, gate, up, 4));
    REQUIRE(!vm_swiglu(y, NULL, up, 4));
    REQUIRE(!vm_swiglu(y, gate, NULL, 4));
    REQUIRE(!vm_swiglu(NULL, NULL, NULL, 4));
    REQUIRE(!vm_swiglu(y, gate, up, 0));
    REQUIRE(!vm_swiglu(y, gate, up, -3));
    require_fill(y, 5, sentinel);
}
