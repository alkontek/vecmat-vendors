// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <string.h>

#include "intel_bf16.h"
#include "unitest.h"
#include "vecmat/bf16.h"
#include "vecmat/cpu.h"

static int near(float got, float ref, float tol)
{
    return fabsf(got - ref) <= tol;
}

static int avx512_bf16_ready(void)
{
    return vm_cpu_has(VM_CPU_AVX512BF16 | VM_CPU_AVX512BW | VM_CPU_AVX512VL);
}

TEST_CASE(intel_bf16_note, "[intel-bf16]")
{
    vm_bf16_init();
    const char *note = vm_bf16_note();
    REQUIRE(strcmp(note, "bf16=scalar") == 0
            || strcmp(note, "bf16=avx2") == 0
            || strcmp(note, "bf16=avx512bf16") == 0);
    if (avx512_bf16_ready())
        REQUIRE(strcmp(note, "bf16=avx512bf16") == 0);
    else if (vm_cpu_has(VM_LEVEL_AVX2))
        REQUIRE(strcmp(note, "bf16=avx2") == 0);
    else
        REQUIRE(strcmp(note, "bf16=scalar") == 0);
}

TEST_CASE(intel_bf16_wide_odd_k, "[intel-bf16]")
{
    enum { M = 2, N = 36, K = 5 };
    vm_bf16_t a[M * K], b[K * N];
    float c[M * N], ref[M * N];
    for (int i = 0; i < M * K; ++i)
        a[i] = vm_bf16_from_f32(0.25f * (float)(i + 1) - 1.0f);
    for (int i = 0; i < K * N; ++i)
        b[i] = vm_bf16_from_f32((float)(i % 7) - 3.0f);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < K; ++p)
                acc += vm_f32_from_bf16(a[i * K + p]) *
                       vm_f32_from_bf16(b[p * N + j]);
            ref[i * N + j] = 0.5f * 2.0f + 1.5f * acc;
            c[i * N + j] = 2.0f;
        }
    }
    vm_gemm_bf16f32(c, N, a, K, b, N, M, N, K, 1.5f, 0.5f);
    for (int i = 0; i < M * N; ++i)
        REQUIRE(near(c[i], ref[i], 1e-4f));
}

TEST_CASE(intel_bf16_avx2_matches_scalar, "[intel-bf16]")
{
    if (!vm_cpu_has(VM_LEVEL_AVX2))
        return;

    enum { M = 3, N = 19, K = 7 };
    vm_bf16_t a[M * K], b[K * N];
    float c[M * N], ref[M * N];
    for (int i = 0; i < M * K; ++i)
        a[i] = vm_bf16_from_f32((i % 5 == 0) ? 0.0f
                                             : 0.25f * (float)(i + 1) - 1.5f);
    for (int i = 0; i < K * N; ++i)
        b[i] = vm_bf16_from_f32((float)(i % 9) - 4.0f);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < K; ++p) {
                const float av = vm_f32_from_bf16(a[i * K + p]);
                if (av == 0.0f)
                    continue;
                acc += av * vm_f32_from_bf16(b[p * N + j]);
            }
            ref[i * N + j] = 0.5f * 2.0f + 1.5f * acc;
            c[i * N + j] = 2.0f;
        }
    }
    vm_intel_bf16_gemm_avx2(c, N, a, K, b, N, M, N, K, 1.5f, 0.5f);
    for (int i = 0; i < M * N; ++i)
        REQUIRE(near(c[i], ref[i], 1e-4f));
}

TEST_CASE(intel_bf16_avx2_beta0_alpha0, "[intel-bf16]")
{
    if (!vm_cpu_has(VM_LEVEL_AVX2))
        return;

    enum { M = 2, N = 11, K = 4 };
    vm_bf16_t a[M * K], b[K * N];
    float c[M * N];
    for (int i = 0; i < M * K; ++i)
        a[i] = vm_bf16_from_f32(0.5f * (float)(i + 1));
    for (int i = 0; i < K * N; ++i)
        b[i] = vm_bf16_from_f32((float)(i % 3) - 1.0f);
    for (int i = 0; i < M * N; ++i)
        c[i] = 3.0f;

    vm_intel_bf16_gemm_avx2(c, N, a, K, b, N, M, N, K, 0.0f, 0.0f);
    for (int i = 0; i < M * N; ++i)
        REQUIRE(c[i] == 0.0f);

    for (int i = 0; i < M * N; ++i)
        c[i] = 4.0f;
    vm_intel_bf16_gemm_avx2(c, N, a, K, b, N, M, N, K, 0.0f, 0.5f);
    for (int i = 0; i < M * N; ++i)
        REQUIRE(c[i] == 2.0f);
}
