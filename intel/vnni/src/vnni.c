// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * AVX-512 VNNI body of the `vm_i8_gemm` product. Same contract as the
 * scalar reference. Signed activations become unsigned by adding 128,
 * `vpdpbusd` accumulates the integer block, then `128 * sum(B)` is
 * subtracted. Block scales apply in float after the integer dot.
 * Products stay multiply-then-add. The caller checks AVX-512F, AVX-512BW,
 * and AVX-512 VNNI. Packing uses AVX-512BW loads and unpacks.
 */

#include "vnni_internal.h"

#include <stddef.h>
#include <stdint.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)

#include <immintrin.h>

#if defined(VECMAT_USE_F64)
#define LANES 8
#else
#define LANES 16
#endif

/**
 * @brief Load `n` bytes, or zeros when the K index is past `kend`.
 */
static void load_b_row(int8_t *dst, const int8_t *B, const int ldb,
                       const int k, const int kend, const int j, const int n)
{
    if (k >= kend) {
        for (int t = 0; t < n; ++t) {
            dst[t] = 0;
        }
        return;
    }

    const int8_t *src = B + (size_t)k * (size_t)ldb + (size_t)j;
    for (int t = 0; t < n; ++t) {
        dst[t] = src[t];
    }
}

/**
 * @brief Pack `LANES` columns of four K rows into VNNI 4-byte groups.
 */
static __m512i pack_b4(const int8_t *r0, const int8_t *r1,
                       const int8_t *r2, const int8_t *r3)
{
#if LANES == 16
    const __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)r0);
    const __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)r1);
    const __m128i v2 = _mm_loadu_si128((const __m128i *)(const void *)r2);
    const __m128i v3 = _mm_loadu_si128((const __m128i *)(const void *)r3);
#else
    const __m128i v0 = _mm_loadl_epi64((const __m128i *)(const void *)r0);
    const __m128i v1 = _mm_loadl_epi64((const __m128i *)(const void *)r1);
    const __m128i v2 = _mm_loadl_epi64((const __m128i *)(const void *)r2);
    const __m128i v3 = _mm_loadl_epi64((const __m128i *)(const void *)r3);
#endif
    const __m128i u01_lo = _mm_unpacklo_epi8(v0, v1);
    const __m128i u23_lo = _mm_unpacklo_epi8(v2, v3);
    const __m128i p0 = _mm_unpacklo_epi16(u01_lo, u23_lo);
    const __m128i p1 = _mm_unpackhi_epi16(u01_lo, u23_lo);
#if LANES == 16
    const __m128i u01_hi = _mm_unpackhi_epi8(v0, v1);
    const __m128i u23_hi = _mm_unpackhi_epi8(v2, v3);
    const __m128i p2 = _mm_unpacklo_epi16(u01_hi, u23_hi);
    const __m128i p3 = _mm_unpackhi_epi16(u01_hi, u23_hi);
    __m512i packed = _mm512_castsi128_si512(p0);
    packed = _mm512_inserti32x4(packed, p1, 1);
    packed = _mm512_inserti32x4(packed, p2, 2);
    packed = _mm512_inserti32x4(packed, p3, 3);
    return packed;
#else
    __m512i packed = _mm512_castsi128_si512(p0);
    packed = _mm512_inserti32x4(packed, p1, 1);
    return packed;
#endif
}

/**
 * @brief Signed int8 to unsigned by adding 128. Padding stays 0.
 */
static uint8_t a_unsigned(const int8_t v, const int live)
{
    if (!live) {
        return 0;
    }
    return (uint8_t)((int)v + 128);
}

/**
 * @brief One output. Used for the N tail.
 */
static void i8_gemm_at(
    vm_float_t *C, const int ldc,
    const int8_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *a_scales, const int ldsa,
    const vm_float_t *b_scales, const int ldsb,
    const int i, const int j, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    vm_float_t acc = VM_F(0.0);
    for (int k0 = 0; k0 < K; k0 += block) {
        const int kend = (k0 + block < K) ? (k0 + block) : K;
        const int blk = k0 / block;
        int32_t dot = 0;
        for (int k = k0; k < kend; ++k) {
            const int32_t a = (int32_t)A[(size_t)i * (size_t)lda + (size_t)k];
            const int32_t b = (int32_t)B[(size_t)k * (size_t)ldb + (size_t)j];
            dot += a * b;
        }
        const vm_float_t as =
            a_scales[(size_t)i * (size_t)ldsa + (size_t)blk];
        const vm_float_t bs =
            b_scales[(size_t)blk * (size_t)ldsb + (size_t)j];
        acc += (vm_float_t)dot * as * bs;
    }

    const size_t idx = (size_t)i * (size_t)ldc + (size_t)j;
    if (beta == VM_F(0.0)) {
        C[idx] = alpha * acc;
    } else {
        C[idx] = alpha * acc + beta * C[idx];
    }
}

/**
 * @brief AVX-512 VNNI product panel. Same math as the scalar accumulator.
 */
void i8_gemm_accum_vnni(
    vm_float_t *C, const int ldc,
    const int8_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *a_scales, const int ldsa,
    const vm_float_t *b_scales, const int ldsb,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    const __m512i bias = _mm512_set1_epi32(128);
    int8_t rows[4][16];

    for (int i = 0; i < M; ++i) {
        int j = 0;
        for (; j + LANES <= N; j += LANES) {
            vm_float_t acc_f[LANES];
            for (int t = 0; t < LANES; ++t) {
                acc_f[t] = VM_F(0.0);
            }

            for (int k0 = 0; k0 < K; k0 += block) {
                const int kend = (k0 + block < K) ? (k0 + block) : K;
                const int blk = k0 / block;
                __m512i acc_i = _mm512_setzero_si512();

                for (int k = k0; k < kend; k += 4) {
                    load_b_row(rows[0], B, ldb, k, kend, j, LANES);
                    load_b_row(rows[1], B, ldb, k + 1, kend, j, LANES);
                    load_b_row(rows[2], B, ldb, k + 2, kend, j, LANES);
                    load_b_row(rows[3], B, ldb, k + 3, kend, j, LANES);

                    const __m512i packed =
                        pack_b4(rows[0], rows[1], rows[2], rows[3]);

                    const uint8_t ua0 = a_unsigned(
                        A[(size_t)i * (size_t)lda + (size_t)k], 1);
                    const uint8_t ua1 = (k + 1 < kend)
                        ? a_unsigned(
                              A[(size_t)i * (size_t)lda + (size_t)(k + 1)], 1)
                        : 0;
                    const uint8_t ua2 = (k + 2 < kend)
                        ? a_unsigned(
                              A[(size_t)i * (size_t)lda + (size_t)(k + 2)], 1)
                        : 0;
                    const uint8_t ua3 = (k + 3 < kend)
                        ? a_unsigned(
                              A[(size_t)i * (size_t)lda + (size_t)(k + 3)], 1)
                        : 0;
                    const uint32_t abits = (uint32_t)ua0 |
                        ((uint32_t)ua1 << 8) |
                        ((uint32_t)ua2 << 16) |
                        ((uint32_t)ua3 << 24);
                    const __m512i avec = _mm512_set1_epi32((int)abits);

                    acc_i = _mm512_dpbusd_epi32(acc_i, avec, packed);

                    __m512i sum_b = _mm512_setzero_si512();
                    for (int t = 0; t < 4; ++t) {
#if LANES == 16
                        const __m128i raw = _mm_loadu_si128(
                            (const __m128i *)(const void *)rows[t]);
                        sum_b = _mm512_add_epi32(
                            sum_b, _mm512_cvtepi8_epi32(raw));
#else
                        const __m128i raw = _mm_loadl_epi64(
                            (const __m128i *)(const void *)rows[t]);
                        sum_b = _mm512_add_epi32(
                            sum_b, _mm512_cvtepi8_epi32(raw));
#endif
                    }
                    acc_i = _mm512_sub_epi32(
                        acc_i, _mm512_mullo_epi32(sum_b, bias));
                }

                const vm_float_t as =
                    a_scales[(size_t)i * (size_t)ldsa + (size_t)blk];
                int32_t dots[16];
                _mm512_storeu_si512((void *)dots, acc_i);
                for (int t = 0; t < LANES; ++t) {
                    const vm_float_t bs =
                        b_scales[(size_t)blk * (size_t)ldsb +
                                 (size_t)(j + t)];
                    acc_f[t] += (vm_float_t)dots[t] * as * bs;
                }
            }

            for (int t = 0; t < LANES; ++t) {
                const size_t idx =
                    (size_t)i * (size_t)ldc + (size_t)(j + t);
                if (beta == VM_F(0.0)) {
                    C[idx] = alpha * acc_f[t];
                } else {
                    C[idx] = alpha * acc_f[t] + beta * C[idx];
                }
            }
        }

        for (; j < N; ++j) {
            i8_gemm_at(C, ldc, A, lda, B, ldb, a_scales, ldsa, b_scales,
                       ldsb, i, j, K, block, alpha, beta);
        }
    }
}

#endif /* AVX-512 VNNI */
