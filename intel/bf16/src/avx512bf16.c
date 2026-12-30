// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "intel_bf16.h"

#include <stddef.h>

#include "vecmat/bf16.h"

#if defined(__AVX512BF16__)
#include <immintrin.h>
#define VECMAT_INTEL_BF16_KERNEL 1
#else
#define VECMAT_INTEL_BF16_KERNEL 0
#endif

#if VECMAT_INTEL_BF16_KERNEL
static __m512bh broadcast_a_pair(vm_bf16_t a0, vm_bf16_t a1)
{
    const unsigned pair = (unsigned)a0 | ((unsigned)a1 << 16);
    return (__m512bh)_mm512_set1_epi32((int)pair);
}

static __m512bh pack_b_pair(__m256i b0, __m256i b1)
{
    const __m512i lo = _mm512_cvtepu16_epi32(b0);
    const __m512i hi = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16);
    return (__m512bh)_mm512_or_si512(lo, hi);
}

static __m256i load_b16(const vm_bf16_t *p)
{
    return _mm256_loadu_si256((const __m256i *)p);
}

static __m256i load_b16_mask(const vm_bf16_t *p, __mmask16 mask)
{
    return _mm256_maskz_loadu_epi16(mask, p);
}

static __m512 cvtpbh16(__m256i h)
{
    return _mm512_cvtpbh_ps((__m256bh)h);
}

static void scale_store(float *row, __m512 sum, float alpha, float beta)
{
    __m512 c = _mm512_loadu_ps(row);
    if (beta == 0.0f)
        c = _mm512_setzero_ps();
    else if (beta != 1.0f)
        c = _mm512_mul_ps(c, _mm512_set1_ps(beta));
    if (alpha != 1.0f)
        sum = _mm512_mul_ps(sum, _mm512_set1_ps(alpha));
    _mm512_storeu_ps(row, _mm512_add_ps(c, sum));
}

static void scale_store_mask(float *row, __mmask16 mask, __m512 sum,
                             float alpha, float beta)
{
    __m512 c = _mm512_maskz_loadu_ps(mask, row);
    if (beta == 0.0f)
        c = _mm512_setzero_ps();
    else if (beta != 1.0f)
        c = _mm512_mul_ps(c, _mm512_set1_ps(beta));
    if (alpha != 1.0f)
        sum = _mm512_mul_ps(sum, _mm512_set1_ps(alpha));
    _mm512_mask_storeu_ps(row, mask, _mm512_add_ps(c, sum));
}

static __m512 dot16(const vm_bf16_t *arow, const vm_bf16_t *b, int ldb,
                    int j, int k)
{
    __m512 sum = _mm512_setzero_ps();
    int p = 0;
    for (; p + 2 <= k; p += 2) {
        const vm_bf16_t *b0 = b + (size_t)p * (size_t)ldb + j;
        const vm_bf16_t *b1 = b0 + ldb;
        sum = _mm512_dpbf16_ps(sum, broadcast_a_pair(arow[p], arow[p + 1]),
                               pack_b_pair(load_b16(b0), load_b16(b1)));
    }
    if (p < k) {
        const float av = vm_f32_from_bf16(arow[p]);
        const vm_bf16_t *brow = b + (size_t)p * (size_t)ldb + j;
        sum = _mm512_fmadd_ps(_mm512_set1_ps(av), cvtpbh16(load_b16(brow)), sum);
    }
    return sum;
}

static __m512 dot16_mask(const vm_bf16_t *arow, const vm_bf16_t *b, int ldb,
                         int j, int k, __mmask16 mask)
{
    __m512 sum = _mm512_setzero_ps();
    int p = 0;
    for (; p + 2 <= k; p += 2) {
        const vm_bf16_t *b0 = b + (size_t)p * (size_t)ldb + j;
        const vm_bf16_t *b1 = b0 + ldb;
        sum = _mm512_mask_dpbf16_ps(
            sum, mask, broadcast_a_pair(arow[p], arow[p + 1]),
            pack_b_pair(load_b16_mask(b0, mask), load_b16_mask(b1, mask)));
    }
    if (p < k) {
        const float av = vm_f32_from_bf16(arow[p]);
        const vm_bf16_t *brow = b + (size_t)p * (size_t)ldb + j;
        sum = _mm512_fmadd_ps(_mm512_set1_ps(av),
                              cvtpbh16(load_b16_mask(brow, mask)), sum);
    }
    return sum;
}

void vm_intel_bf16_gemm_avx512bf16(
    float *c, int ldc,
    const vm_bf16_t *a, int lda,
    const vm_bf16_t *b, int ldb,
    int m, int n, int k,
    float alpha, float beta)
{
    if (m <= 0 || n <= 0 || !c)
        return;

    const int use = alpha != 0.0f && k > 0 && a && b;
    for (int i = 0; i < m; ++i) {
        float *crow = c + (size_t)i * (size_t)ldc;
        const vm_bf16_t *arow = a + (size_t)i * (size_t)lda;
        int j = 0;
        for (; j + 16 <= n; j += 16) {
            const __m512 sum = use ? dot16(arow, b, ldb, j, k)
                                   : _mm512_setzero_ps();
            scale_store(crow + j, sum, alpha, beta);
        }
        if (j < n) {
            const __mmask16 mask = (__mmask16)((1u << (n - j)) - 1u);
            const __m512 sum = use ? dot16_mask(arow, b, ldb, j, k, mask)
                                   : _mm512_setzero_ps();
            scale_store_mask(crow + j, mask, sum, alpha, beta);
        }
    }
}
#else
void vm_intel_bf16_gemm_avx512bf16(
    float *c, int ldc,
    const vm_bf16_t *a, int lda,
    const vm_bf16_t *b, int ldb,
    int m, int n, int k,
    float alpha, float beta)
{
    (void)c; (void)ldc; (void)a; (void)lda; (void)b; (void)ldb;
    (void)m; (void)n; (void)k; (void)alpha; (void)beta;
}
#endif

