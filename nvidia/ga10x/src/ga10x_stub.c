// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * CUDA-less side of the GA10x device. The library still builds. The probe
 * registers nothing and every entry returns VM_DEVICE_ERR_UNSUPPORTED.
 */

#include <stddef.h>

#include <vecmat.h>

int ga10x_probe(int *ordinal, size_t *mem_bytes, int *host_memory)
{
    (void)ordinal;
    (void)mem_bytes;
    if (host_memory) {
        *host_memory = 0;
    }
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_buffer_create(int ordinal, size_t bytes, void **native)
{
    (void)ordinal;
    (void)bytes;
    (void)native;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

void ga10x_buffer_destroy(int ordinal, void *native, int wrapped)
{
    (void)ordinal;
    (void)native;
    (void)wrapped;
}

int ga10x_buffer_wrap(int ordinal, void *host, size_t bytes, void **native)
{
    (void)ordinal;
    (void)host;
    (void)bytes;
    (void)native;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_queue_create(int ordinal, void **native)
{
    (void)ordinal;
    (void)native;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

void ga10x_queue_destroy(int ordinal, void *native)
{
    (void)ordinal;
    (void)native;
}

int ga10x_queue_sync(int ordinal, void *native)
{
    (void)ordinal;
    (void)native;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_write(int ordinal, void *native, void *dst, size_t offset,
                const void *src, size_t bytes)
{
    (void)ordinal;
    (void)native;
    (void)dst;
    (void)offset;
    (void)src;
    (void)bytes;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_read(int ordinal, void *native, const void *src, size_t offset,
               void *dst, size_t bytes)
{
    (void)ordinal;
    (void)native;
    (void)src;
    (void)offset;
    (void)dst;
    (void)bytes;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_copy(int ordinal, void *native, void *dst, size_t dst_offset,
               const void *src, size_t src_offset, size_t bytes)
{
    (void)ordinal;
    (void)native;
    (void)dst;
    (void)dst_offset;
    (void)src;
    (void)src_offset;
    (void)bytes;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_add(int ordinal, void *native, float *dst, const float *a,
              const float *b, int n)
{
    (void)ordinal;
    (void)native;
    (void)dst;
    (void)a;
    (void)b;
    (void)n;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_mul(int ordinal, void *native, float *dst, const float *a,
              const float *b, int n)
{
    (void)ordinal;
    (void)native;
    (void)dst;
    (void)a;
    (void)b;
    (void)n;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_axpy(int ordinal, void *native, float *y, float alpha,
               const float *x, int n)
{
    (void)ordinal;
    (void)native;
    (void)y;
    (void)alpha;
    (void)x;
    (void)n;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int ga10x_gemm(int ordinal, void *native, float *C, const float *A,
               const float *B, int m, int n, int k, float alpha, float beta)
{
    (void)ordinal;
    (void)native;
    (void)C;
    (void)A;
    (void)B;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)beta;
    return VM_DEVICE_ERR_UNSUPPORTED;
}
