// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <vecmat.h>
#include <vecmat/feature/int8_gemm.h>

#include "unitest.h"

/**
 * @brief Same expression as `vm_int8_gemm`, in IEEE-754 double.
 *
 * `term_abs[i * ldc + j]` receives the sum of absolute products. `cin`
 * is the value of `C` before the call; pass 0 when `beta` is 0.
 */
static void int8_oracle(
    double *C, const int ldc,
    const double *A, const int lda,
    const int8_t *B, const int ldb,
    const double *scales, const int lds,
    const int M, const int N, const int K,
    const int block, const double alpha, const double beta,
    double *term_abs)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            double abs_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                const int blk = k / block;
                const double s = scales[(size_t)blk * (size_t)lds + (size_t)j];
                const double w = (double)B[(size_t)k * (size_t)ldb + (size_t)j] * s;
                const double term = A[(size_t)i * (size_t)lda + (size_t)k] * w;
                acc += term;
                abs_sum += fabs(term);
            }
            const size_t idx = (size_t)i * (size_t)ldc + (size_t)j;
            const double prev = (beta == 0.0) ? 0.0 : C[idx];
            C[idx] = alpha * acc + beta * prev;
            if (term_abs) {
                term_abs[idx] = abs_sum;
            }
        }
    }
}

/**
 * @brief Header bound against the double expression.
 */
static vm_float_t int8_bound(const double alpha, const double beta,
                             const double cin, const double term_abs, const int K)
{
    const int steps = (K > 0) ? K : 1;
    const double mag = 1.0 + fabs(alpha) * term_abs + fabs(beta * cin);
    return (vm_float_t)(16.0 * (double)steps * (double)EPSILON * mag);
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
 * @brief Hand values: two blocks, two columns, scales that are not one scale.
 *
 *     C00 = -2.5, C01 = -18, C10 = 2, C11 = -1
 * A post-pass that scales the whole int8 dot by the first scale is 0, not -2.5.
 */
static void hand_panels(vm_float_t *A, int8_t *B, vm_float_t *scales)
{
    const vm_float_t a[8] = {
        VM_F(1.0), VM_F(2.0), VM_F(3.0), VM_F(4.0),
        VM_F(0.0), VM_F(1.0), VM_F(0.0), VM_F(1.0)
    };
    const int8_t b[8] = { 1, -1, 2, 0, -3, 4, 1, 1 };
    const vm_float_t s[4] = { VM_F(0.5), VM_F(2.0), VM_F(1.0), VM_F(-1.0) };
    memcpy(A, a, sizeof a);
    memcpy(B, b, sizeof b);
    memcpy(scales, s, sizeof s);
}

TEST_CASE(int8_gemm_hand_blocks, "[int8-gemm]") {
    vm_float_t A[8];
    int8_t B[8];
    vm_float_t scales[4];
    vm_float_t C[4];
    hand_panels(A, B, scales);
    fill_f(C, 4, VM_F(99.0));

    REQUIRE(vm_int8_gemm(C, 2, A, 4, B, 2, scales, 2,
                         2, 2, 4, 2, VM_F(1.0), VM_F(0.0)));
    REQUIRE(C[0] == VM_F(-2.5));
    REQUIRE(C[1] == VM_F(-18.0));
    REQUIRE(C[2] == VM_F(2.0));
    REQUIRE(C[3] == VM_F(-1.0));

    /* A single scale on the unscaled int8 dot is not this result. */
    const vm_float_t wrong = VM_F(0.5) * (
        VM_F(1.0) * VM_F(1.0) + VM_F(2.0) * VM_F(2.0) +
        VM_F(3.0) * VM_F(-3.0) + VM_F(4.0) * VM_F(1.0));
    REQUIRE(wrong == VM_F(0.0));
    REQUIRE(C[0] != wrong);
}

TEST_CASE(int8_gemm_alpha_beta, "[int8-gemm]") {
    vm_float_t A[8];
    int8_t B[8];
    vm_float_t scales[4];
    vm_float_t C[4];
    hand_panels(A, B, scales);
    C[0] = VM_F(-2.5);
    C[1] = VM_F(-18.0);
    C[2] = VM_F(2.0);
    C[3] = VM_F(-1.0);

    REQUIRE(vm_int8_gemm(C, 2, A, 4, B, 2, scales, 2,
                         2, 2, 4, 2, VM_F(2.0), VM_F(0.5)));
    REQUIRE(C[0] == VM_F(2.0) * VM_F(-2.5) + VM_F(0.5) * VM_F(-2.5));
    REQUIRE(C[1] == VM_F(2.0) * VM_F(-18.0) + VM_F(0.5) * VM_F(-18.0));
    REQUIRE(C[2] == VM_F(2.0) * VM_F(2.0) + VM_F(0.5) * VM_F(2.0));
    REQUIRE(C[3] == VM_F(2.0) * VM_F(-1.0) + VM_F(0.5) * VM_F(-1.0));
}

TEST_CASE(int8_gemm_extremes_and_one_block, "[int8-gemm]") {
    vm_float_t A[2];
    int8_t B[4];
    vm_float_t scales[2];
    vm_float_t C[2];

    A[0] = VM_F(1.0);
    B[0] = (int8_t)-128;
    scales[0] = VM_F(0.5);
    C[0] = VM_F(7.0);
    REQUIRE(vm_int8_gemm(C, 1, A, 1, B, 1, scales, 1,
                         1, 1, 1, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(C[0] == VM_F(-64.0));

    B[0] = 127;
    scales[0] = VM_F(1.0);
    REQUIRE(vm_int8_gemm(C, 1, A, 1, B, 1, scales, 1,
                         1, 1, 1, 4, VM_F(1.0), VM_F(0.0)));
    REQUIRE(C[0] == VM_F(127.0));

    /* block > K is one scale row. Columns do not share a scale. */
    A[0] = VM_F(1.0);
    A[1] = VM_F(1.0);
    B[0] = 2;
    B[1] = 3;
    B[2] = 4;
    B[3] = 5;
    scales[0] = VM_F(10.0);
    scales[1] = VM_F(100.0);
    REQUIRE(vm_int8_gemm(C, 2, A, 2, B, 2, scales, 2,
                         1, 2, 2, 8, VM_F(1.0), VM_F(0.0)));
    REQUIRE(C[0] == VM_F(60.0));
    REQUIRE(C[1] == VM_F(800.0));
}

TEST_CASE(int8_gemm_padded_matches_double, "[int8-gemm]") {
    enum { M = 3, N = 5, K = 10, BLOCK = 4, LDA = 13, LDB = 7, LDS = 9, LDC = 8 };
    enum { NBLK = (K + BLOCK - 1) / BLOCK };
    vm_float_t A[M * LDA];
    int8_t B[K * LDB];
    vm_float_t scales[NBLK * LDS];
    vm_float_t C[M * LDC];
    double Ad[M * LDA];
    double Sd[NBLK * LDS];
    double Cd[M * LDC];
    double Cin[M * LDC];
    double tabs[M * LDC];

    fill_f(A, M * LDA, VM_F(99.0));
    memset(B, 0x5a, sizeof B);
    fill_f(scales, NBLK * LDS, VM_F(-77.0));
    fill_f(C, M * LDC, VM_F(3.0));

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            const vm_float_t v = (vm_float_t)(((i * 3 + k * 5) % 7) - 3);
            A[(size_t)i * LDA + (size_t)k] = v;
            Ad[(size_t)i * LDA + (size_t)k] = (double)v;
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j) {
            const int raw = ((k * 11 + j * 13) % 251) - 125;
            B[(size_t)k * LDB + (size_t)j] = (int8_t)raw;
        }
    }
    B[0] = (int8_t)-128;
    B[LDB + 1] = 127;
    for (int b = 0; b < NBLK; ++b) {
        for (int j = 0; j < N; ++j) {
            const vm_float_t v = (vm_float_t)((b + 1) * (j + 1)) * VM_F(0.25);
            scales[(size_t)b * LDS + (size_t)j] = v;
            Sd[(size_t)b * LDS + (size_t)j] = (double)v;
        }
    }
    for (int i = 0; i < M * LDC; ++i) {
        Cd[i] = 3.0;
        Cin[i] = 3.0;
    }

    REQUIRE(vm_int8_gemm(C, LDC, A, LDA, B, LDB, scales, LDS,
                         M, N, K, BLOCK, VM_F(1.5), VM_F(-0.25)));
    int8_oracle(Cd, LDC, Ad, LDA, B, LDB, Sd, LDS,
                M, N, K, BLOCK, 1.5, -0.25, tabs);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            const size_t idx = (size_t)i * LDC + (size_t)j;
            const vm_float_t tol = int8_bound(1.5, -0.25, Cin[idx], tabs[idx], K);
            REQUIRE(VECMAT_EQ(C[idx], (vm_float_t)Cd[idx], tol));
        }
        for (int j = N; j < LDC; ++j) {
            REQUIRE(C[(size_t)i * LDC + (size_t)j] == VM_F(3.0));
        }
    }
}

TEST_CASE(int8_gemm_wide_n_matches_double, "[int8-gemm]") {
    enum { M = 2, N = 19, K = 17, BLOCK = 5, LDA = 21, LDB = 23, LDS = 25, LDC = 22 };
    enum { NBLK = (K + BLOCK - 1) / BLOCK };
    vm_float_t A[M * LDA];
    int8_t B[K * LDB];
    vm_float_t scales[NBLK * LDS];
    vm_float_t C[M * LDC];
    double Ad[M * LDA];
    double Sd[NBLK * LDS];
    double Cd[M * LDC];
    double Cin[M * LDC];
    double tabs[M * LDC];

    fill_f(A, M * LDA, VM_F(99.0));
    memset(B, 0x5a, sizeof B);
    fill_f(scales, NBLK * LDS, VM_F(-77.0));
    fill_f(C, M * LDC, VM_F(-4.0));

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            const vm_float_t v = (vm_float_t)(((i * 5 + k * 3) % 9) - 4);
            A[(size_t)i * LDA + (size_t)k] = v;
            Ad[(size_t)i * LDA + (size_t)k] = (double)v;
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j) {
            const int raw = ((k * 17 + j * 19) % 251) - 125;
            B[(size_t)k * LDB + (size_t)j] = (int8_t)raw;
        }
    }
    B[0] = (int8_t)-128;
    B[LDB + 16] = 127;
    for (int b = 0; b < NBLK; ++b) {
        for (int j = 0; j < N; ++j) {
            const vm_float_t v = (vm_float_t)((b + 1) * (j % 5 + 1)) * VM_F(0.125);
            scales[(size_t)b * LDS + (size_t)j] = v;
            Sd[(size_t)b * LDS + (size_t)j] = (double)v;
        }
    }
    for (int i = 0; i < M * LDC; ++i) {
        Cd[i] = -4.0;
        Cin[i] = -4.0;
    }

    REQUIRE(vm_int8_gemm(C, LDC, A, LDA, B, LDB, scales, LDS,
                         M, N, K, BLOCK, VM_F(0.75), VM_F(1.25)));
    int8_oracle(Cd, LDC, Ad, LDA, B, LDB, Sd, LDS,
                M, N, K, BLOCK, 0.75, 1.25, tabs);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            const size_t idx = (size_t)i * LDC + (size_t)j;
            const vm_float_t tol = int8_bound(0.75, 1.25, Cin[idx], tabs[idx], K);
            REQUIRE(VECMAT_EQ(C[idx], (vm_float_t)Cd[idx], tol));
        }
        for (int j = N; j < LDC; ++j) {
            REQUIRE(C[(size_t)i * LDC + (size_t)j] == VM_F(-4.0));
        }
    }
}

TEST_CASE(int8_gemm_beta_and_alpha_edges, "[int8-gemm]") {
    vm_float_t C[4];
    vm_float_t A[1];

    fill_f(C, 4, VM_F(3.0));
    REQUIRE(vm_int8_gemm(C, 2, NULL, 0, NULL, 0, NULL, 0,
                         2, 2, 0, 1, VM_F(1.0), VM_F(2.0)));
    require_fill(C, 4, VM_F(6.0));

    REQUIRE(vm_int8_gemm(C, 2, NULL, 0, NULL, 0, NULL, 0,
                         2, 2, 4, 1, VM_F(0.0), VM_F(0.5)));
    require_fill(C, 4, VM_F(3.0));

    REQUIRE(vm_int8_gemm(C, 2, NULL, 0, NULL, 0, NULL, 0,
                         2, 2, 0, 1, VM_F(4.0), VM_F(0.0)));
    for (int i = 0; i < 4; ++i) {
        REQUIRE(C[i] == VM_F(0.0));
        REQUIRE(!signbit(C[i]));
    }

    A[0] = VM_F(1.0);
    fill_f(C, 1, VM_F(8.0));
    REQUIRE(vm_int8_gemm(C, 1, A, 1, NULL, 0, NULL, 0,
                         1, 1, 1, 1, VM_F(0.0), VM_F(1.0)));
    REQUIRE(C[0] == VM_F(8.0));
}

TEST_CASE(int8_gemm_empty_and_reject, "[int8-gemm]") {
    vm_float_t C[4];
    vm_float_t A[4];
    int8_t B[4];
    vm_float_t scales[4];

    fill_f(C, 4, VM_F(7.0));
    fill_f(A, 4, VM_F(1.0));
    memset(B, 1, sizeof B);
    fill_f(scales, 4, VM_F(1.0));

    REQUIRE(vm_int8_gemm(NULL, 0, NULL, 0, NULL, 0, NULL, 0,
                         0, 4, 4, 1, VM_F(1.0), VM_F(1.0)));
    REQUIRE(vm_int8_gemm(C, 2, A, 2, B, 2, scales, 2,
                         2, 0, 2, 1, VM_F(1.0), VM_F(1.0)));
    require_fill(C, 4, VM_F(7.0));

    REQUIRE(!vm_int8_gemm(C, 2, A, 2, B, 2, scales, 2,
                          2, 2, 2, 0, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_int8_gemm(C, 2, A, 2, B, 2, scales, 2,
                          2, 2, 2, -3, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_int8_gemm(C, 2, A, 2, B, 2, scales, 2,
                          -1, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_int8_gemm(NULL, 2, A, 2, B, 2, scales, 2,
                          2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_int8_gemm(C, 1, A, 2, B, 2, scales, 2,
                          2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_int8_gemm(C, 2, A, 1, B, 2, scales, 2,
                          2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_int8_gemm(C, 2, A, 2, B, 2, NULL, 2,
                          2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_int8_gemm(C, 2, NULL, 2, B, 2, scales, 2,
                          2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    require_fill(C, 4, VM_F(7.0));
}
