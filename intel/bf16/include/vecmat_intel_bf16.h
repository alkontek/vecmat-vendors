// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_INTEL_BF16_H
#define VECMAT_INTEL_BF16_H

/**
 * @brief Install the AVX-512 BF16 slot if the CPU has BF16, BW, and VL.
 *
 * The slot uses `vdpbf16ps` and f32 accumulators. Leaves the scalar slot
 * when any of those bits is missing.
 */
void vm_intel_bf16_register(void);

#endif /* VECMAT_INTEL_BF16_H */
