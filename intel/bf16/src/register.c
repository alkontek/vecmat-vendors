// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "vecmat/bf16.h"
#include "vecmat/cpu.h"
#include "vecmat_intel_bf16.h"

void vm_intel_bf16_set(void);

void vm_intel_bf16_register(void)
{
    /* Kernel file is built with -mavx512bw and -mavx512vl. */
    if (vm_cpu_has(VM_CPU_AVX512BF16 | VM_CPU_AVX512BW | VM_CPU_AVX512VL))
        vm_intel_bf16_set();
}
