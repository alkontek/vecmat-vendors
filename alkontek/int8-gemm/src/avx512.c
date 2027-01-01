// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * AVX-512BW body of the `vm_int8_gemm` product. Same contract as the scalar
 * reference. Activations stay `vm_float_t`. Weights convert from int8,
 * then the block scale multiplies the weight before `A`. Products stay
 * multiply-then-add. The caller checks AVX-512F and AVX-512BW.
 */

#include "int8_gemm_internal.h"

#include <stddef.h>
#include <stdint.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)

#include <immintrin.h>

#if defined(VECMAT_USE_F64)
#define LANES 8
typedef __m512d vec_t;
#define vload(p)     _mm512_loadu_pd((p))
#define vstore(p, v) _mm512_storeu_pd((p), (v))
#define vadd(a, b)   _mm512_add_pd((a), (b))
#define vmul(a, b)   _mm512_mul_pd((a), (b))
#define vset(x)      _mm512_set1_pd((x))
#else
#define LANES 16
typedef __m512 vec_t;
#define vload(p)     _mm512_loadu_ps((p))
#define vstore(p, v) _mm512_storeu_ps((p), (v))
#define vadd(a, b)   _mm512_add_ps((a), (b))
#define vmul(a, b)   _mm512_mul_ps((a), (b))
#define vset(x)      _mm512_set1_ps((x))
#endif

/**
 * @brief One output. Scale, then activation, then add. No contraction.
 */
static void int8_gemm_at(
    vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int i, const int j, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    vm_float_t acc = VM_F(0.0);
    for (int k = 0; k < K; ++k) {
        const int blk = k / block;
        const vm_float_t s = scales[(size_t)blk * (size_t)lds + (size_t)j];
        const vm_float_t w =
            (vm_float_t)B[(size_t)k * (size_t)ldb + (size_t)j] * s;
        acc += A[(size_t)i * (size_t)lda + (size_t)k] * w;
    }

    const size_t idx = (size_t)i * (size_t)ldc + (size_t)j;
    if (beta == VM_F(0.0)) {
        C[idx] = alpha * acc;
    } else {
        C[idx] = alpha * acc + beta * C[idx];
    }
}

/**
 * @brief `LANES` signed int8 values as `vm_float_t`. Loads exactly those bytes.
 */
static vec_t load_i8(const int8_t *p)
{
#if defined(VECMAT_USE_F64)
    const __m128i b = _mm_loadl_epi64((const __m128i *)(const void *)p);
    return _mm512_cvtepi32_pd(_mm256_cvtepi8_epi32(b));
#else
    const __m128i b = _mm_loadu_si128((const __m128i *)(const void *)p);
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
#endif
}

/**
 * @brief Write one SIMD panel of `C`. `beta == 0` does not read `C`.
 */
static void store_panel(vm_float_t *Cp, const vec_t acc,
                        const vm_float_t alpha, const vm_float_t beta)
{
    const vec_t scaled = vmul(acc, vset(alpha));
    if (beta == VM_F(0.0)) {
        vstore(Cp, scaled);
        return;
    }

    vstore(Cp, vadd(scaled, vmul(vload(Cp), vset(beta))));
}

/**
 * @brief AVX-512 `vm_int8_gemm` product. Tail uses the scalar element.
 */
void int8_gemm_accum_avx512(
    vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    for (int i = 0; i < M; ++i) {
        int j = 0;
        for (; j + LANES <= N; j += LANES) {
            vec_t acc = vset(VM_F(0.0));
            for (int k = 0; k < K; ++k) {
                const int blk = k / block;
                const vm_float_t a =
                    A[(size_t)i * (size_t)lda + (size_t)k];
                const int8_t *wp =
                    B + (size_t)k * (size_t)ldb + (size_t)j;
                const vm_float_t *sp =
                    scales + (size_t)blk * (size_t)lds + (size_t)j;
                const vec_t w = vmul(load_i8(wp), vload(sp));
                acc = vadd(acc, vmul(w, vset(a)));
            }

            store_panel(C + (size_t)i * (size_t)ldc + (size_t)j,
                        acc, alpha, beta);
        }

        for (; j < N; ++j) {
            int8_gemm_at(C, ldc, A, lda, B, ldb, scales, lds,
                         i, j, K, block, alpha, beta);
        }
    }
}

#endif /* __AVX512F__ && __AVX512BW__ */
