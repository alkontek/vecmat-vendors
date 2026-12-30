// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "intel_bf16.h"
#include "vecmat/cpu.h"
#include "vecmat_intel_bf16.h"

void vm_intel_bf16_register(void)
{
    /* Kernel file is built with -mavx512bw and -mavx512vl. */
    if (vm_cpu_has(VM_CPU_AVX512BF16 | VM_CPU_AVX512BW | VM_CPU_AVX512VL)) {
        vm_bf16_set_gemm(vm_intel_bf16_gemm_avx512bf16, "bf16=avx512bf16");
        return;
    }
    /* Widen kernel is built with -mavx2 and -mfma. */
    if (vm_cpu_has(VM_LEVEL_AVX2))
        vm_bf16_set_gemm(vm_intel_bf16_gemm_avx2, "bf16=avx2");
}
