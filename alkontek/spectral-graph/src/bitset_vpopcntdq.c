// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief AVX-512 VPOPCNTDQ bitset population count.
 *
 * Eight 64-bit words per `vpopcntq`. A scalar Kernighan tail covers the
 * remaining words. The caller checks `VM_CPU_X86_AVX512VPOPCNTDQ`.
 */

#include <immintrin.h>
#include <vecmat/feature/spectral_graph.h>

#ifndef VECMAT_ABI_REPLICA

int vm_bitset_popcount_vpopcntdq(const vm_bitset *bs)
{
    int count = 0;
    int i = 0;

    for (; i + 8 <= bs->nwords; i += 8) {
        const __m512i v = _mm512_loadu_si512((const void *)(bs->words + i));
        const __m512i c = _mm512_popcnt_epi64(v);
        count += (int)_mm512_reduce_add_epi64(c);
    }

    for (; i < bs->nwords; ++i) {
        uint64_t w = bs->words[i];
        while (w) {
            w &= w - 1;
            ++count;
        }
    }

    return count;
}

#endif /* VECMAT_ABI_REPLICA */
