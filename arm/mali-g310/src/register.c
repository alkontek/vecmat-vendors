// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stddef.h>

#include <vecmat_arm_mali_g310.h>

/**
 * OpenCL entry points implemented in mali_g310.c. This file stays free of
 * OpenCL headers. The native queue pointer is owned by mali_g310.c.
 */
int mali_g310_probe(size_t *mem_bytes, int *host_memory);
int mali_g310_buffer_create(size_t bytes, void **native);
void mali_g310_buffer_destroy(void *native, int wrapped);
int mali_g310_buffer_wrap(void *host, size_t bytes, void **native);
int mali_g310_queue_create(void **native);
void mali_g310_queue_destroy(void *native);
int mali_g310_queue_sync(void *native);
int mali_g310_write(void *native, void *dst, size_t offset,
                    const void *src, size_t bytes);
int mali_g310_read(void *native, const void *src, size_t offset,
                   void *dst, size_t bytes);
int mali_g310_copy(void *native, void *dst, size_t dst_offset,
                   const void *src, size_t src_offset, size_t bytes);
int mali_g310_add(void *native, float *dst, const float *a,
                  const float *b, int n);
int mali_g310_mul(void *native, float *dst, const float *a,
                  const float *b, int n);
int mali_g310_axpy(void *native, float *y, float alpha,
                   const float *x, int n);
int mali_g310_gemm(void *native, float *C, const float *A,
                   const float *B, int m, int n, int k, float alpha, float beta);

typedef struct mali_ctx {
    size_t mem_bytes;
    int host_memory;
} mali_ctx;

static mali_ctx mali_state;
static int mali_have;
static const vm_device_ops *mali_use;

static void mali_info(void *ctx, vm_device_info *out)
{
    const mali_ctx *g = (const mali_ctx *)ctx;

    out->kind = VM_DEVICE_GPU;
    out->name = "arm-mali-g310";
    out->dtypes = VM_DTYPE_BIT(VM_DTYPE_F32);
    out->caps = VM_DEVICE_CAP_ASYNC;
    if (g->host_memory) {
        out->caps |= VM_DEVICE_CAP_HOST_MEMORY;
    }
    out->mem_bytes = g->mem_bytes;
}

static int mali_supports(void *ctx, vm_device_op op, vm_dtype dt)
{
    (void)ctx;
    if (dt != VM_DTYPE_F32) {
        return 0;
    }
    return op == VM_DEVICE_OP_ARRAY_ADD || op == VM_DEVICE_OP_ARRAY_MUL
        || op == VM_DEVICE_OP_AXPY || op == VM_DEVICE_OP_GEMM;
}

static int mali_buf_create(void *ctx, size_t bytes, void **native)
{
    (void)ctx;
    return mali_g310_buffer_create(bytes, native);
}

static int mali_buf_wrap(void *ctx, void *host, size_t bytes, void **native)
{
    (void)ctx;
    return mali_g310_buffer_wrap(host, bytes, native);
}

static void mali_buf_destroy(void *ctx, void *native, int wrapped)
{
    (void)ctx;
    mali_g310_buffer_destroy(native, wrapped);
}

static int mali_q_create(void *ctx, void **native)
{
    (void)ctx;
    return mali_g310_queue_create(native);
}

static void mali_q_destroy(void *ctx, void *native)
{
    (void)ctx;
    mali_g310_queue_destroy(native);
}

static int mali_q_write(void *ctx, void *q, void *dst, size_t offset,
                        const void *src, size_t bytes)
{
    (void)ctx;
    return mali_g310_write(q, dst, offset, src, bytes);
}

static int mali_q_read(void *ctx, void *q, const void *src, size_t offset,
                       void *dst, size_t bytes)
{
    (void)ctx;
    return mali_g310_read(q, src, offset, dst, bytes);
}

static int mali_q_copy(void *ctx, void *q, void *dst, size_t dst_offset,
                       const void *src, size_t src_offset, size_t bytes)
{
    (void)ctx;
    return mali_g310_copy(q, dst, dst_offset, src, src_offset, bytes);
}

static int mali_submit(void *ctx, void *q, const vm_device_cmd *cmd)
{
    float *dst = (float *)cmd->dst;
    const float *a = (const float *)cmd->a;
    const float *b = (const float *)cmd->b;

    (void)ctx;
    switch (cmd->op) {
    case VM_DEVICE_OP_ARRAY_ADD:
        return mali_g310_add(q, dst, a, b, cmd->n);
    case VM_DEVICE_OP_ARRAY_MUL:
        return mali_g310_mul(q, dst, a, b, cmd->n);
    case VM_DEVICE_OP_AXPY:
        return mali_g310_axpy(q, dst, (float)cmd->alpha, a, cmd->n);
    case VM_DEVICE_OP_GEMM:
        return mali_g310_gemm(q, dst, a, b, cmd->m, cmd->n, cmd->k,
                              (float)cmd->alpha, (float)cmd->beta);
    default:
        return VM_DEVICE_ERR_UNSUPPORTED;
    }
}

static int mali_finish(void *ctx, void *q)
{
    (void)ctx;
    return mali_g310_queue_sync(q);
}

static const vm_device_ops mali_ops = {
    sizeof(vm_device_ops), VM_DEVICE_OPS_VERSION,
    mali_info, mali_supports,
    mali_buf_create, NULL, mali_buf_destroy,
    mali_q_create, mali_q_destroy,
    mali_q_write, mali_q_read, mali_q_copy, mali_submit, mali_finish
};

static const vm_device_ops mali_ops_host = {
    sizeof(vm_device_ops), VM_DEVICE_OPS_VERSION,
    mali_info, mali_supports,
    mali_buf_create, mali_buf_wrap, mali_buf_destroy,
    mali_q_create, mali_q_destroy,
    mali_q_write, mali_q_read, mali_q_copy, mali_submit, mali_finish
};

int vm_arm_mali_g310_register(void)
{
    size_t mem_bytes = 0;
    int host_memory = 0;

    if (mali_have) {
        return vm_device_register(mali_use, &mali_state);
    }

    int rc = mali_g310_probe(&mem_bytes, &host_memory);
    if (rc != VM_DEVICE_OK) {
        return rc;
    }

    mali_state.mem_bytes = mem_bytes;
    mali_state.host_memory = host_memory;
    mali_use = host_memory ? &mali_ops_host : &mali_ops;
    mali_have = 1;
    return vm_device_register(mali_use, &mali_state);
}
