// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_INTEL_BF16_H
#define VECMAT_INTEL_BF16_H

/**
 * @brief Install a SIMD bf16 GEMM slot when the CPU can run one.
 *
 * `VM_CPU_AVX512BF16` with `VM_CPU_AVX512BW` and `VM_CPU_AVX512VL`:
 * `vdpbf16ps` and f32 accumulators, note `bf16=avx512bf16`. Otherwise
 * `VM_CPU_AVX2` with `VM_CPU_FMA`: widen bf16 to f32 and FMA in AVX2,
 * note `bf16=avx2`. Leaves the scalar slot when neither path can run.
 */
void vm_intel_bf16_register(void);

#endif /* VECMAT_INTEL_BF16_H */
