// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <vecmat.h>
#include <vecmat/cpu.h>
#include <vecmat/feature/vnni.h>

#include "unitest.h"

/**
 * @brief Same expression as `vm_i8_gemm`, in IEEE-754 double.
 *
 * `term_abs[i * ldc + j]` receives the sum of absolute scaled block dots.
 * `cin` is the value of `C` before the call; pass 0 when `beta` is 0.
 */
static void i8_oracle(
    double *C, const int ldc,
    const int8_t *A, const int lda,
    const int8_t *B, const int ldb,
    const double *a_scales, const int ldsa,
    const double *b_scales, const int ldsb,
    const int M, const int N, const int K,
    const int block, const double alpha, const double beta,
    double *term_abs)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            double abs_sum = 0.0;
            for (int k0 = 0; k0 < K; k0 += block) {
                const int kend = (k0 + block < K) ? (k0 + block) : K;
                const int blk = k0 / block;
                int32_t dot = 0;
                for (int k = k0; k < kend; ++k) {
                    dot += (int32_t)A[(size_t)i * (size_t)lda + (size_t)k] *
                           (int32_t)B[(size_t)k * (size_t)ldb + (size_t)j];
                }
                const double term =
                    (double)dot *
                    a_scales[(size_t)i * (size_t)ldsa + (size_t)blk] *
                    b_scales[(size_t)blk * (size_t)ldsb + (size_t)j];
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
static vm_float_t i8_bound(const double alpha, const double beta,
                           const double cin, const double term_abs,
                           const int nblk)
{
    const int steps = (nblk > 0) ? nblk : 1;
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
 * Block dots then scales:
 *   i0 b0: A=[1,2] B col0=[1,-1] -> 1*1 + 2*(-1) = -1; * 0.5 * 0.5 = -0.25
 *   i0 b0 col1: B=[2,0] -> 2; * 0.5 * 2 = 2
 *   i0 b1: A=[3,4] B col0=[-3,4] -> -9+16 = 7; * 1 * 1 = 7
 *   i0 b1 col1: B=[1,1] -> 7; * 1 * -1 = -7
 *   C00 = 6.75, C01 = -5
 *   i1 b0: A=[0,1] B col0=[1,-1] -> -1; * 2 * 0.5 = -1
 *   i1 b1: A=[0,1] B col0=[-3,4] -> 4; * 0.25 * 1 = 1
 *   i1 b0 col1: 0; * 2 * 2 = 0
 *   i1 b1 col1: 1; * 0.25 * -1 = -0.25
 *   C10 = 0, C11 = -0.25
 *
 * A post-pass that scales the whole int8 GEMM by the first scale pair is
 * not this result.
 */
static void hand_panels(int8_t *A, int8_t *B, vm_float_t *a_scales,
                        vm_float_t *b_scales)
{
    const int8_t a[8] = { 1, 2, 3, 4, 0, 1, 0, 1 };
    const int8_t b[8] = { 1, 2, -1, 0, -3, 1, 4, 1 };
    const vm_float_t as[4] = { VM_F(0.5), VM_F(1.0), VM_F(2.0), VM_F(0.25) };
    const vm_float_t bs[4] = { VM_F(0.5), VM_F(2.0), VM_F(1.0), VM_F(-1.0) };
    memcpy(A, a, sizeof a);
    memcpy(B, b, sizeof b);
    memcpy(a_scales, as, sizeof as);
    memcpy(b_scales, bs, sizeof bs);
}

TEST_CASE(i8_gemm_hand_blocks, "[vnni]") {
    int8_t A[8];
    int8_t B[8];
    vm_float_t a_scales[4];
    vm_float_t b_scales[4];
    vm_float_t C[4];
    hand_panels(A, B, a_scales, b_scales);
    fill_f(C, 4, VM_F(99.0));

    REQUIRE(vm_i8_gemm(C, 2, A, 4, B, 2, a_scales, 2, b_scales, 2,
                       2, 2, 4, 2, VM_F(1.0), VM_F(0.0)));
    REQUIRE(C[0] == VM_F(6.75));
    REQUIRE(C[1] == VM_F(-5.0));
    REQUIRE(C[2] == VM_F(0.0));
    REQUIRE(C[3] == VM_F(-0.25));

    /* One scale pair on the unscaled int8 GEMM is not this result. */
    const int32_t full00 = 1 * 1 + 2 * (-1) + 3 * (-3) + 4 * 4;
    const vm_float_t wrong = VM_F(0.5) * VM_F(0.5) * (vm_float_t)full00;
    REQUIRE(C[0] != wrong);
}

TEST_CASE(i8_gemm_alpha_beta, "[vnni]") {
    int8_t A[8];
    int8_t B[8];
    vm_float_t a_scales[4];
    vm_float_t b_scales[4];
    vm_float_t C[4];
    hand_panels(A, B, a_scales, b_scales);
    C[0] = VM_F(6.75);
    C[1] = VM_F(-5.0);
    C[2] = VM_F(0.0);
    C[3] = VM_F(-0.25);

    REQUIRE(vm_i8_gemm(C, 2, A, 4, B, 2, a_scales, 2, b_scales, 2,
                       2, 2, 4, 2, VM_F(2.0), VM_F(0.5)));
    REQUIRE(C[0] == VM_F(2.0) * VM_F(6.75) + VM_F(0.5) * VM_F(6.75));
    REQUIRE(C[1] == VM_F(2.0) * VM_F(-5.0) + VM_F(0.5) * VM_F(-5.0));
    REQUIRE(C[2] == VM_F(2.0) * VM_F(0.0) + VM_F(0.5) * VM_F(0.0));
    REQUIRE(C[3] == VM_F(2.0) * VM_F(-0.25) + VM_F(0.5) * VM_F(-0.25));
}

TEST_CASE(i8_gemm_extremes_and_one_block, "[vnni]") {
    int8_t A[2];
    int8_t B[4];
    vm_float_t a_scales[2];
    vm_float_t b_scales[2];
    vm_float_t C[2];

    A[0] = 1;
    B[0] = (int8_t)-128;
    a_scales[0] = VM_F(1.0);
    b_scales[0] = VM_F(0.5);
    C[0] = VM_F(7.0);
    REQUIRE(vm_i8_gemm(C, 1, A, 1, B, 1, a_scales, 1, b_scales, 1,
                       1, 1, 1, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(C[0] == VM_F(-64.0));

    A[0] = 1;
    B[0] = 127;
    a_scales[0] = VM_F(1.0);
    b_scales[0] = VM_F(1.0);
    REQUIRE(vm_i8_gemm(C, 1, A, 1, B, 1, a_scales, 1, b_scales, 1,
                       1, 1, 1, 4, VM_F(1.0), VM_F(0.0)));
    REQUIRE(C[0] == VM_F(127.0));

    /* block > K is one scale pair. Columns do not share a weight scale. */
    A[0] = 1;
    A[1] = 1;
    B[0] = 2;
    B[1] = 3;
    B[2] = 4;
    B[3] = 5;
    a_scales[0] = VM_F(1.0);
    b_scales[0] = VM_F(10.0);
    b_scales[1] = VM_F(100.0);
    REQUIRE(vm_i8_gemm(C, 2, A, 2, B, 2, a_scales, 1, b_scales, 2,
                       1, 2, 2, 8, VM_F(1.0), VM_F(0.0)));
    REQUIRE(C[0] == VM_F(60.0));
    REQUIRE(C[1] == VM_F(800.0));
}

TEST_CASE(i8_gemm_padded_matches_double, "[vnni]") {
    enum { M = 3, N = 5, K = 10, BLOCK = 4, LDA = 13, LDB = 7, LDSA = 5,
           LDSB = 9, LDC = 8 };
    enum { NBLK = (K + BLOCK - 1) / BLOCK };
    int8_t A[M * LDA];
    int8_t B[K * LDB];
    vm_float_t a_scales[M * LDSA];
    vm_float_t b_scales[NBLK * LDSB];
    vm_float_t C[M * LDC];
    double Asd[M * LDSA];
    double Bsd[NBLK * LDSB];
    double Cd[M * LDC];
    double Cin[M * LDC];
    double tabs[M * LDC];

    memset(A, 0x5a, sizeof A);
    memset(B, 0x5a, sizeof B);
    fill_f(a_scales, M * LDSA, VM_F(-77.0));
    fill_f(b_scales, NBLK * LDSB, VM_F(-77.0));
    fill_f(C, M * LDC, VM_F(3.0));

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            A[(size_t)i * LDA + (size_t)k] =
                (int8_t)(((i * 3 + k * 5) % 7) - 3);
        }
        for (int b = 0; b < NBLK; ++b) {
            const vm_float_t v = (vm_float_t)((i + 1) * (b + 1)) * VM_F(0.25);
            a_scales[(size_t)i * LDSA + (size_t)b] = v;
            Asd[(size_t)i * LDSA + (size_t)b] = (double)v;
        }
    }
    A[0] = (int8_t)-128;
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j) {
            const int raw = ((k * 11 + j * 13) % 251) - 125;
            B[(size_t)k * LDB + (size_t)j] = (int8_t)raw;
        }
    }
    B[0] = 127;
    for (int b = 0; b < NBLK; ++b) {
        for (int j = 0; j < N; ++j) {
            const vm_float_t v = (vm_float_t)((b + 1) * (j + 1)) * VM_F(0.25);
            b_scales[(size_t)b * LDSB + (size_t)j] = v;
            Bsd[(size_t)b * LDSB + (size_t)j] = (double)v;
        }
    }
    for (int i = 0; i < M * LDC; ++i) {
        Cd[i] = 3.0;
        Cin[i] = 3.0;
    }

    REQUIRE(vm_i8_gemm(C, LDC, A, LDA, B, LDB, a_scales, LDSA, b_scales, LDSB,
                       M, N, K, BLOCK, VM_F(1.5), VM_F(-0.25)));
    i8_oracle(Cd, LDC, A, LDA, B, LDB, Asd, LDSA, Bsd, LDSB,
              M, N, K, BLOCK, 1.5, -0.25, tabs);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            const size_t idx = (size_t)i * LDC + (size_t)j;
            const vm_float_t tol = i8_bound(1.5, -0.25, Cin[idx], tabs[idx], NBLK);
            REQUIRE(VECMAT_EQ(C[idx], (vm_float_t)Cd[idx], tol));
        }
        for (int j = N; j < LDC; ++j) {
            REQUIRE(C[(size_t)i * LDC + (size_t)j] == VM_F(3.0));
        }
    }
}

TEST_CASE(i8_gemm_wide_n_and_k_tail, "[vnni]") {
    enum { M = 2, N = 19, K = 7, BLOCK = 3, LDA = 7, LDB = 19, LDSA = 3,
           LDSB = 19, LDC = 19 };
    enum { NBLK = (K + BLOCK - 1) / BLOCK };
    int8_t A[M * LDA];
    int8_t B[K * LDB];
    vm_float_t a_scales[M * LDSA];
    vm_float_t b_scales[NBLK * LDSB];
    vm_float_t C[M * LDC];
    double Asd[M * LDSA];
    double Bsd[NBLK * LDSB];
    double Cd[M * LDC];
    double Cin[M * LDC];
    double tabs[M * LDC];

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            A[(size_t)i * LDA + (size_t)k] =
                (int8_t)(((i * 5 + k * 3) % 11) - 5);
        }
        for (int b = 0; b < NBLK; ++b) {
            const vm_float_t v = (vm_float_t)(i + b + 1) * VM_F(0.5);
            a_scales[(size_t)i * LDSA + (size_t)b] = v;
            Asd[(size_t)i * LDSA + (size_t)b] = (double)v;
        }
    }
    A[1] = (int8_t)-128;
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j) {
            B[(size_t)k * LDB + (size_t)j] =
                (int8_t)(((k * 7 + j * 9) % 29) - 14);
            b_scales[j] = VM_F(1.0);
        }
    }
    for (int b = 0; b < NBLK; ++b) {
        for (int j = 0; j < N; ++j) {
            const vm_float_t v = (vm_float_t)((b + 2) * (j % 5 + 1)) * VM_F(0.125);
            b_scales[(size_t)b * LDSB + (size_t)j] = v;
            Bsd[(size_t)b * LDSB + (size_t)j] = (double)v;
        }
    }
    fill_f(C, M * LDC, VM_F(0.0));
    for (int i = 0; i < M * LDC; ++i) {
        Cd[i] = 0.0;
        Cin[i] = 0.0;
    }

    REQUIRE(vm_i8_gemm(C, LDC, A, LDA, B, LDB, a_scales, LDSA, b_scales, LDSB,
                       M, N, K, BLOCK, VM_F(1.0), VM_F(0.0)));
    i8_oracle(Cd, LDC, A, LDA, B, LDB, Asd, LDSA, Bsd, LDSB,
              M, N, K, BLOCK, 1.0, 0.0, tabs);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            const size_t idx = (size_t)i * LDC + (size_t)j;
            const vm_float_t tol = i8_bound(1.0, 0.0, Cin[idx], tabs[idx], NBLK);
            REQUIRE(VECMAT_EQ(C[idx], (vm_float_t)Cd[idx], tol));
        }
    }

    vm_cpu_init();
    if (vm_cpu_has_x86_ext(VM_CPU_X86_AVX512VNNI)) {
        REQUIRE(vm_cpu_has(VM_CPU_AVX512F));
    }
}

TEST_CASE(i8_gemm_beta_and_alpha_edges, "[vnni]") {
    vm_float_t C[4];
    int8_t A[1];

    fill_f(C, 4, VM_F(3.0));
    REQUIRE(vm_i8_gemm(C, 2, NULL, 0, NULL, 0, NULL, 0, NULL, 0,
                       2, 2, 0, 1, VM_F(1.0), VM_F(2.0)));
    require_fill(C, 4, VM_F(6.0));

    REQUIRE(vm_i8_gemm(C, 2, NULL, 0, NULL, 0, NULL, 0, NULL, 0,
                       2, 2, 4, 1, VM_F(0.0), VM_F(0.5)));
    require_fill(C, 4, VM_F(3.0));

    REQUIRE(vm_i8_gemm(C, 2, NULL, 0, NULL, 0, NULL, 0, NULL, 0,
                       2, 2, 0, 1, VM_F(4.0), VM_F(0.0)));
    for (int i = 0; i < 4; ++i) {
        REQUIRE(C[i] == VM_F(0.0));
        REQUIRE(!signbit(C[i]));
    }

    A[0] = 1;
    fill_f(C, 1, VM_F(8.0));
    REQUIRE(vm_i8_gemm(C, 1, A, 1, NULL, 0, NULL, 0, NULL, 0,
                       1, 1, 1, 1, VM_F(0.0), VM_F(1.0)));
    REQUIRE(C[0] == VM_F(8.0));
}

TEST_CASE(i8_gemm_empty_and_reject, "[vnni]") {
    vm_float_t C[4];
    int8_t A[4];
    int8_t B[4];
    vm_float_t a_scales[4];
    vm_float_t b_scales[4];

    fill_f(C, 4, VM_F(7.0));
    memset(A, 1, sizeof A);
    memset(B, 1, sizeof B);
    fill_f(a_scales, 4, VM_F(1.0));
    fill_f(b_scales, 4, VM_F(1.0));

    REQUIRE(vm_i8_gemm(NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0,
                       0, 4, 4, 1, VM_F(1.0), VM_F(1.0)));
    REQUIRE(vm_i8_gemm(C, 2, A, 2, B, 2, a_scales, 1, b_scales, 2,
                       2, 0, 2, 1, VM_F(1.0), VM_F(1.0)));
    require_fill(C, 4, VM_F(7.0));

    REQUIRE(!vm_i8_gemm(C, 2, A, 2, B, 2, a_scales, 2, b_scales, 2,
                        2, 2, 2, 0, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(C, 2, A, 2, B, 2, a_scales, 2, b_scales, 2,
                        2, 2, 2, -3, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(C, 2, A, 2, B, 2, a_scales, 2, b_scales, 2,
                        -1, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(NULL, 2, A, 2, B, 2, a_scales, 2, b_scales, 2,
                        2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(C, 1, A, 2, B, 2, a_scales, 2, b_scales, 2,
                        2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(C, 2, A, 1, B, 2, a_scales, 2, b_scales, 2,
                        2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(C, 2, A, 2, B, 2, NULL, 2, b_scales, 2,
                        2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(C, 2, A, 2, B, 2, a_scales, 2, NULL, 2,
                        2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(C, 2, NULL, 2, B, 2, a_scales, 2, b_scales, 2,
                        2, 2, 2, 1, VM_F(1.0), VM_F(0.0)));
    REQUIRE(!vm_i8_gemm(C, 2, A, 2, B, 2, a_scales, 1, b_scales, 2,
                        2, 2, 4, 2, VM_F(1.0), VM_F(0.0)));
    require_fill(C, 4, VM_F(7.0));
}
