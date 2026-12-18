// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * OpenCL side of the Pi 5 VideoCore VII device. Not a float object. The
 * four f32 ops run as OpenCL kernels. Without the OpenCL headers this file
 * only exports a probe that registers nothing.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vecmat.h>

#if defined(VECMAT_VIDEOCORE_OPENCL)

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

static const char *k_src =
    "__kernel void add_f32(__global float *dst, __global const float *a,\n"
    "                      __global const float *b, int n) {\n"
    "    int i = (int)get_global_id(0);\n"
    "    if (i < n) {\n"
    "        dst[i] = a[i] + b[i];\n"
    "    }\n"
    "}\n"
    "__kernel void mul_f32(__global float *dst, __global const float *a,\n"
    "                      __global const float *b, int n) {\n"
    "    int i = (int)get_global_id(0);\n"
    "    if (i < n) {\n"
    "        dst[i] = a[i] * b[i];\n"
    "    }\n"
    "}\n"
    "__kernel void axpy_f32(__global float *y, float alpha,\n"
    "                       __global const float *x, int n) {\n"
    "    int i = (int)get_global_id(0);\n"
    "    if (i < n) {\n"
    "        y[i] += alpha * x[i];\n"
    "    }\n"
    "}\n"
    "__kernel void gemm_f32(__global float *C, __global const float *A,\n"
    "                       __global const float *B, int m, int n, int k,\n"
    "                       float alpha, float beta) {\n"
    "    int col = (int)get_global_id(0);\n"
    "    int row = (int)get_global_id(1);\n"
    "    int t;\n"
    "    float acc = 0.0f;\n"
    "    float prev;\n"
    "    if (row >= m || col >= n) {\n"
    "        return;\n"
    "    }\n"
    "    if (k > 0) {\n"
    "        for (t = 0; t < k; ++t) {\n"
    "            acc += A[(size_t)row * (size_t)k + (size_t)t]\n"
    "                 * B[(size_t)t * (size_t)n + (size_t)col];\n"
    "        }\n"
    "    }\n"
    "    if (beta != 0.0f) {\n"
    "        prev = C[(size_t)row * (size_t)n + (size_t)col];\n"
    "    } else {\n"
    "        prev = 0.0f;\n"
    "    }\n"
    "    C[(size_t)row * (size_t)n + (size_t)col] = alpha * acc + beta * prev;\n"
    "}\n";

struct ocl_queue {
    cl_command_queue q;
    cl_kernel add;
    cl_kernel mul;
    cl_kernel axpy;
    cl_kernel gemm;
};

static cl_context g_ctx;
static cl_device_id g_dev;
static cl_program g_prog;
static cl_mem g_dummy;
static size_t g_mem_bytes;
static int g_host_memory;
static int g_ready;

/**
 * @brief Map an OpenCL error onto a device status.
 *
 * @param err OpenCL status from the call just made.
 *
 * @return `VM_DEVICE_OK`, `VM_DEVICE_ERR_NOMEM` for an allocation failure,
 *         or `VM_DEVICE_ERR_DEVICE` for any other error.
 */
static int ocl_map(cl_int err)
{
    if (err == CL_SUCCESS) {
        return VM_DEVICE_OK;
    }

    if (err == CL_OUT_OF_HOST_MEMORY || err == CL_OUT_OF_RESOURCES) {
        return VM_DEVICE_ERR_NOMEM;
    }

    return VM_DEVICE_ERR_DEVICE;
}

/**
 * @brief 1 when @p name is VideoCore VII (V3D 7.x), not an earlier VideoCore.
 * @param name OpenCL `CL_DEVICE_NAME` string.
 * @return 1 on a match, else 0.
 */
static int name_ok(const char *name)
{
    if (strstr(name, "VideoCore VII") || strstr(name, "VideoCore 7")) {
        return 1;
    }

    if (strstr(name, "V3D 7.")) {
        return 1;
    }

    return 0;
}

/**
 * @brief Drop a half-built context.
 */
static void ocl_reset(void)
{
    if (g_dummy) {
        clReleaseMemObject(g_dummy);
        g_dummy = NULL;
    }

    if (g_prog) {
        clReleaseProgram(g_prog);
        g_prog = NULL;
    }

    if (g_ctx) {
        clReleaseContext(g_ctx);
        g_ctx = NULL;
    }

    g_dev = NULL;
    g_ready = 0;
}

/**
 * @brief Print the program build log.
 * @param prog Program that failed to build.
 * @param dev Device the build targeted.
 */
static void ocl_build_log(cl_program prog, cl_device_id dev)
{
    size_t len = 0;
    char *log;

    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &len);
    if (len <= 1) {
        return;
    }

    log = (char *)malloc(len);
    if (!log) {
        return;
    }

    if (clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, log, NULL) == CL_SUCCESS) {
        fprintf(stderr, "broadcom/videocore: %s\n", log);
    }

    free(log);
}

/**
 * @brief Create the context, program, and a dummy buffer for `k == 0`.
 * @param dev OpenCL device to keep.
 * @return `VM_DEVICE_OK`, or a device error. State is cleared on failure.
 */
static int ocl_init(cl_device_id dev)
{
    cl_int err = CL_SUCCESS;
    const char *src = k_src;

    g_dev = dev;

    g_ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    if (err != CL_SUCCESS || !g_ctx) {
        ocl_reset();
        return ocl_map(err);
    }

    g_prog = clCreateProgramWithSource(g_ctx, 1, &src, NULL, &err);
    if (err != CL_SUCCESS || !g_prog) {
        ocl_reset();
        return ocl_map(err);
    }

    err = clBuildProgram(g_prog, 1, &dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        ocl_build_log(g_prog, dev);
        ocl_reset();
        return VM_DEVICE_ERR_DEVICE;
    }

    g_dummy = clCreateBuffer(g_ctx, CL_MEM_READ_ONLY, sizeof(float), NULL, &err);
    if (err != CL_SUCCESS || !g_dummy) {
        ocl_reset();
        return ocl_map(err);
    }

    return VM_DEVICE_OK;
}

/**
 * @brief 1 when caller memory can be used as a buffer.
 *
 * Requires `CL_DEVICE_HOST_UNIFIED_MEMORY` and a successful
 * `CL_MEM_USE_HOST_PTR` allocation. The trial context is released.
 *
 * @param dev OpenCL device to test.
 * @return 1 when the mapping works, else 0.
 */
static int unified_works(cl_device_id dev)
{
    cl_bool uni = CL_FALSE;
    cl_int err;
    cl_context ctx;
    cl_mem mem;
    void *host;
    int ok = 0;

    err = clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof uni, &uni, NULL);
    if (err != CL_SUCCESS || !uni) {
        return 0;
    }

    host = malloc(256);
    if (!host) {
        return 0;
    }

    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    if (err != CL_SUCCESS || !ctx) {
        free(host);
        return 0;
    }

    mem = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, 256, host, &err);
    if (err == CL_SUCCESS && mem) {
        ok = 1;
        clReleaseMemObject(mem);
    }

    clReleaseContext(ctx);
    free(host);
    return ok;
}

/**
 * @brief Find the first VideoCore VII GPU.
 *
 * No platform, no matching device, or a missing ICD registers nothing.
 * A device that is found but whose program will not build returns
 * `VM_DEVICE_ERR_DEVICE`.
 *
 * @param mem_bytes Receives `CL_DEVICE_GLOBAL_MEM_SIZE`.
 * @param host_memory Receives 1 when `buffer_wrap` can map caller memory.
 *
 * @return `VM_DEVICE_OK`, `VM_DEVICE_ERR_UNSUPPORTED`, or a device error.
 */
int videocore_probe(size_t *mem_bytes, int *host_memory)
{
    cl_uint np = 0;
    cl_platform_id *plats = NULL;
    cl_int err;

    if (host_memory) {
        *host_memory = 0;
    }

    if (g_ready) {
        *mem_bytes = g_mem_bytes;
        if (host_memory) {
            *host_memory = g_host_memory;
        }
        return VM_DEVICE_OK;
    }

    err = clGetPlatformIDs(0, NULL, &np);
    if (err != CL_SUCCESS || np == 0) {
        return VM_DEVICE_ERR_UNSUPPORTED;
    }

    plats = (cl_platform_id *)malloc((size_t)np * sizeof *plats);
    if (!plats) {
        return VM_DEVICE_ERR_NOMEM;
    }

    err = clGetPlatformIDs(np, plats, NULL);
    if (err != CL_SUCCESS) {
        free(plats);
        return VM_DEVICE_ERR_UNSUPPORTED;
    }

    for (cl_uint p = 0; p < np; ++p) {
        cl_uint nd = 0;
        cl_device_id *devs = NULL;
        err = clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 0, NULL, &nd);

        if (err != CL_SUCCESS || nd == 0) {
            continue;
        }

        devs = (cl_device_id *)malloc((size_t)nd * sizeof *devs);
        if (!devs) {
            free(plats);
            return VM_DEVICE_ERR_NOMEM;
        }

        err = clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, nd, devs, NULL);
        if (err != CL_SUCCESS) {
            free(devs);
            continue;
        }

        for (cl_uint d = 0; d < nd; ++d) {
            char name[256];
            cl_bool avail = CL_FALSE;
            cl_ulong mem = 0;
            int host;
            int rc;

            name[0] = 0;
            if (clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof name, name, NULL) != CL_SUCCESS) {
                continue;
            }
            name[sizeof name - 1] = 0;
            if (!name_ok(name)) {
                continue;
            }

            if (clGetDeviceInfo(devs[d], CL_DEVICE_AVAILABLE, sizeof avail, &avail, NULL) != CL_SUCCESS
                    || !avail) {
                continue;
            }

            if (clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, NULL) != CL_SUCCESS) {
                mem = 0;
            }

            host = unified_works(devs[d]);
            rc = ocl_init(devs[d]);
            if (rc != VM_DEVICE_OK) {
                free(devs);
                free(plats);
                return rc;
            }

            g_mem_bytes = (size_t)mem;
            g_host_memory = host;
            g_ready = 1;
            *mem_bytes = g_mem_bytes;
            if (host_memory) {
                *host_memory = host;
            }

            free(devs);
            free(plats);
            return VM_DEVICE_OK;
        }

        free(devs);
    }

    free(plats);
    return VM_DEVICE_ERR_UNSUPPORTED;
}

/**
 * @brief Allocate a device buffer.
 *
 * @param bytes Number of bytes. The caller has already rejected zero.
 * @param native Receives the `cl_mem`.
 *
 * @return Mapped `clCreateBuffer` status.
 */
int videocore_buffer_create(size_t bytes, void **native)
{
    cl_int err = CL_SUCCESS;
    cl_mem mem;

    mem = clCreateBuffer(g_ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
    if (err != CL_SUCCESS || !mem) {
        return ocl_map(err);
    }
    *native = mem;

    return VM_DEVICE_OK;
}

/**
 * @brief Release a buffer. Does not free wrapped caller memory.
 *
 * @param native `cl_mem` from create or wrap.
 * @param wrapped Non-zero for `videocore_buffer_wrap`.
 */
void videocore_buffer_destroy(void *native, int wrapped)
{
    (void)wrapped;
    if (native) {
        clReleaseMemObject((cl_mem)native);
    }
}

/**
 * @brief Use caller memory as a buffer.
 *
 * @param host Caller pointer. Must stay valid until the buffer is destroyed.
 * @param bytes Number of bytes.
 * @param native Receives the `cl_mem`.
 *
 * @return Mapped `clCreateBuffer` status.
 */
int videocore_buffer_wrap(void *host, size_t bytes, void **native)
{
    cl_int err = CL_SUCCESS;
    cl_mem mem;

    mem = clCreateBuffer(g_ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, bytes, host, &err);
    if (err != CL_SUCCESS || !mem) {
        return ocl_map(err);
    }
    *native = mem;

    return VM_DEVICE_OK;
}

/**
 * @brief Release kernels on a queue that failed to open.
 * @param oq Queue whose kernel slots are cleared.
 */
static void ocl_queue_kernels_release(struct ocl_queue *oq)
{
    if (oq->add) {
        clReleaseKernel(oq->add);
    }

    if (oq->mul) {
        clReleaseKernel(oq->mul);
    }

    if (oq->axpy) {
        clReleaseKernel(oq->axpy);
    }

    if (oq->gemm) {
        clReleaseKernel(oq->gemm);
    }

    oq->add = oq->mul = oq->axpy = oq->gemm = NULL;
}

/**
 * @brief Create an in-order queue and its four kernels.
 * @param native Receives the queue object. Freed if creation fails.
 * @return `VM_DEVICE_OK`, `VM_DEVICE_ERR_NOMEM`, or a mapped OpenCL status.
 */
int videocore_queue_create(void **native)
{
    struct ocl_queue *oq;
    cl_int err = CL_SUCCESS;

    oq = (struct ocl_queue *)calloc(1, sizeof *oq);
    if (!oq) {
        return VM_DEVICE_ERR_NOMEM;
    }

    oq->q = clCreateCommandQueueWithProperties(g_ctx, g_dev, NULL, &err);
    if (err != CL_SUCCESS || !oq->q) {
        free(oq);
        return ocl_map(err);
    }

    oq->add = clCreateKernel(g_prog, "add_f32", &err);
    if (err == CL_SUCCESS) {
        oq->mul = clCreateKernel(g_prog, "mul_f32", &err);
    }

    if (err == CL_SUCCESS) {
        oq->axpy = clCreateKernel(g_prog, "axpy_f32", &err);
    }

    if (err == CL_SUCCESS) {
        oq->gemm = clCreateKernel(g_prog, "gemm_f32", &err);
    }

    if (err != CL_SUCCESS || !oq->add || !oq->mul || !oq->axpy || !oq->gemm) {
        ocl_queue_kernels_release(oq);
        clReleaseCommandQueue(oq->q);
        free(oq);
        return err == CL_SUCCESS ? VM_DEVICE_ERR_DEVICE : ocl_map(err);
    }

    *native = oq;
    return VM_DEVICE_OK;
}

/**
 * @brief Finish a queue, then release it. A null queue does nothing.
 * @param native Queue from `videocore_queue_create`, or NULL.
 */
void videocore_queue_destroy(void *native)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;

    if (!oq) {
        return;
    }

    clFinish(oq->q);
    ocl_queue_kernels_release(oq);
    clReleaseCommandQueue(oq->q);
    free(oq);
}

/**
 * @brief Wait until every command on the queue has finished.
 * @param native Queue from `videocore_queue_create`.
 * @return Mapped `clFinish` status.
 */
int videocore_queue_sync(void *native)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;
    return ocl_map(clFinish(oq->q));
}

/**
 * @brief Queue a host-to-device copy. @p src stays valid until sync.
 *
 * @param native Queue.
 * @param dst Device buffer.
 * @param offset Byte offset into @p dst.
 * @param src Host pointer.
 * @param bytes Number of bytes.
 *
 * @return Mapped `clEnqueueWriteBuffer` status.
 */
int videocore_write(void *native, void *dst, size_t offset, const void *src, size_t bytes)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;

    if (bytes == 0) {
        return VM_DEVICE_OK;
    }

    return ocl_map(clEnqueueWriteBuffer(oq->q, (cl_mem)dst, CL_FALSE, offset, bytes,
                                        src, 0, NULL, NULL));
}

/**
 * @brief Queue a device-to-host copy. @p dst stays valid until sync.
 *
 * @param native Queue.
 * @param src Device buffer.
 * @param offset Byte offset into @p src.
 * @param dst Host pointer.
 * @param bytes Number of bytes.
 *
 * @return Mapped `clEnqueueReadBuffer` status.
 */
int videocore_read(void *native, const void *src, size_t offset, void *dst, size_t bytes)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;

    if (bytes == 0) {
        return VM_DEVICE_OK;
    }

    return ocl_map(clEnqueueReadBuffer(oq->q, (cl_mem)src, CL_FALSE, offset, bytes,
                                       dst, 0, NULL, NULL));
}

/**
 * @brief Queue a device-to-device copy.
 *
 * Copies through a temporary so the two ranges may overlap. The temporary
 * is released after the commands are queued; the queue keeps it alive.
 * A zero byte count does nothing.
 *
 * @param native Queue.
 * @param dst Destination buffer.
 * @param dst_offset Byte offset into @p dst.
 * @param src Source buffer.
 * @param src_offset Byte offset into @p src.
 * @param bytes Number of bytes.
 *
 * @return `VM_DEVICE_OK`, or a mapped OpenCL status.
 */
int videocore_copy(void *native, void *dst, size_t dst_offset,
                   const void *src, size_t src_offset, size_t bytes)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;
    cl_int err = CL_SUCCESS;
    cl_mem tmp;

    if (bytes == 0) {
        return VM_DEVICE_OK;
    }

    tmp = clCreateBuffer(g_ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
    if (err != CL_SUCCESS || !tmp) {
        return ocl_map(err);
    }

    err = clEnqueueCopyBuffer(oq->q, (cl_mem)src, tmp, src_offset, 0, bytes, 0, NULL, NULL);
    if (err == CL_SUCCESS) {
        err = clEnqueueCopyBuffer(oq->q, tmp, (cl_mem)dst, 0, dst_offset, bytes, 0, NULL, NULL);
    }

    clReleaseMemObject(tmp);
    return ocl_map(err);
}

/**
 * @brief Launch `add_f32` on the queue.
 *
 * @param native Queue.
 * @param dst Device output.
 * @param a Device addend.
 * @param b Device addend.
 * @param n Element count.
 *
 * @return Mapped launch status.
 */
int videocore_add(void *native, float *dst, const float *a, const float *b, int n)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;
    cl_mem md = (cl_mem)dst;
    cl_mem ma = (cl_mem)a;
    cl_mem mb = (cl_mem)b;
    size_t global = (size_t)n;
    cl_int err;

    if (n <= 0) {
        return VM_DEVICE_OK;
    }

    err = clSetKernelArg(oq->add, 0, sizeof md, &md);
    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->add, 1, sizeof ma, &ma);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->add, 2, sizeof mb, &mb);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->add, 3, sizeof n, &n);
    }

    if (err != CL_SUCCESS) {
        return ocl_map(err);
    }

    return ocl_map(clEnqueueNDRangeKernel(oq->q, oq->add, 1, NULL, &global, NULL, 0, NULL, NULL));
}

/**
 * @brief Launch `mul_f32` on the queue.
 *
 * @param native Queue.
 * @param dst Device output.
 * @param a Device factor.
 * @param b Device factor.
 * @param n Element count.
 *
 * @return Mapped launch status.
 */
int videocore_mul(void *native, float *dst, const float *a, const float *b, int n)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;
    cl_mem md = (cl_mem)dst;
    cl_mem ma = (cl_mem)a;
    cl_mem mb = (cl_mem)b;
    size_t global = (size_t)n;
    cl_int err;

    if (n <= 0) {
        return VM_DEVICE_OK;
    }

    err = clSetKernelArg(oq->mul, 0, sizeof md, &md);
    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->mul, 1, sizeof ma, &ma);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->mul, 2, sizeof mb, &mb);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->mul, 3, sizeof n, &n);
    }

    if (err != CL_SUCCESS) {
        return ocl_map(err);
    }

    return ocl_map(clEnqueueNDRangeKernel(oq->q, oq->mul, 1, NULL, &global, NULL, 0, NULL, NULL));
}

/**
 * @brief Launch `axpy_f32` on the queue.
 *
 * @param native Queue.
 * @param y Device vector, updated in place.
 * @param alpha Scale applied to @p x.
 * @param x Device vector.
 * @param n Element count.
 *
 * @return Mapped launch status.
 */
int videocore_axpy(void *native, float *y, float alpha, const float *x, int n)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;
    cl_mem my = (cl_mem)y;
    cl_mem mx = (cl_mem)x;
    size_t global = (size_t)n;
    cl_int err;

    if (n <= 0) {
        return VM_DEVICE_OK;
    }

    err = clSetKernelArg(oq->axpy, 0, sizeof my, &my);
    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->axpy, 1, sizeof alpha, &alpha);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->axpy, 2, sizeof mx, &mx);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->axpy, 3, sizeof n, &n);
    }

    if (err != CL_SUCCESS) {
        return ocl_map(err);
    }

    return ocl_map(clEnqueueNDRangeKernel(oq->q, oq->axpy, 1, NULL, &global, NULL, 0, NULL, NULL));
}

/**
 * @brief Launch `gemm_f32` on the queue.
 *
 * An empty tile count (m or n is zero) returns success without a launch.
 * `k == 0` passes a dummy buffer and does not read A or B.
 *
 * @param native Queue.
 * @param C Device output, m by n, row-major.
 * @param A Device matrix, m by k, row-major. NULL when @p k is 0.
 * @param B Device matrix, k by n, row-major. NULL when @p k is 0.
 * @param m Rows of A and C.
 * @param n Columns of B and C.
 * @param k Inner dimension.
 * @param alpha Scale for the product.
 * @param beta Scale for the existing C.
 *
 * @return Mapped launch status, or `VM_DEVICE_OK` when nothing is launched.
 */
int videocore_gemm(void *native, float *C, const float *A, const float *B,
                   int m, int n, int k, float alpha, float beta)
{
    struct ocl_queue *oq = (struct ocl_queue *)native;
    cl_mem mc = (cl_mem)C;
    cl_mem ma = A ? (cl_mem)A : g_dummy;
    cl_mem mb = B ? (cl_mem)B : g_dummy;
    size_t global[2];
    cl_int err;

    if (m <= 0 || n <= 0) {
        return VM_DEVICE_OK;
    }

    global[0] = (size_t)n;
    global[1] = (size_t)m;

    err = clSetKernelArg(oq->gemm, 0, sizeof mc, &mc);
    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->gemm, 1, sizeof ma, &ma);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->gemm, 2, sizeof mb, &mb);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->gemm, 3, sizeof m, &m);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->gemm, 4, sizeof n, &n);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->gemm, 5, sizeof k, &k);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->gemm, 6, sizeof alpha, &alpha);
    }

    if (err == CL_SUCCESS) {
        err = clSetKernelArg(oq->gemm, 7, sizeof beta, &beta);
    }

    if (err != CL_SUCCESS) {
        return ocl_map(err);
    }

    return ocl_map(clEnqueueNDRangeKernel(oq->q, oq->gemm, 2, NULL, global, NULL, 0, NULL, NULL));
}

#else /* !VECMAT_VIDEOCORE_OPENCL */

int videocore_probe(size_t *mem_bytes, int *host_memory)
{
    (void)mem_bytes;
    if (host_memory) {
        *host_memory = 0;
    }
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_buffer_create(size_t bytes, void **native)
{
    (void)bytes;
    (void)native;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

void videocore_buffer_destroy(void *native, int wrapped)
{
    (void)native;
    (void)wrapped;
}

int videocore_buffer_wrap(void *host, size_t bytes, void **native)
{
    (void)host;
    (void)bytes;
    (void)native;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_queue_create(void **native)
{
    (void)native;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

void videocore_queue_destroy(void *native)
{
    (void)native;
}

int videocore_queue_sync(void *native)
{
    (void)native;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_write(void *native, void *dst, size_t offset, const void *src, size_t bytes)
{
    (void)native;
    (void)dst;
    (void)offset;
    (void)src;
    (void)bytes;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_read(void *native, const void *src, size_t offset, void *dst, size_t bytes)
{
    (void)native;
    (void)src;
    (void)offset;
    (void)dst;
    (void)bytes;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_copy(void *native, void *dst, size_t dst_offset,
                   const void *src, size_t src_offset, size_t bytes)
{
    (void)native;
    (void)dst;
    (void)dst_offset;
    (void)src;
    (void)src_offset;
    (void)bytes;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_add(void *native, float *dst, const float *a, const float *b, int n)
{
    (void)native;
    (void)dst;
    (void)a;
    (void)b;
    (void)n;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_mul(void *native, float *dst, const float *a, const float *b, int n)
{
    (void)native;
    (void)dst;
    (void)a;
    (void)b;
    (void)n;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_axpy(void *native, float *y, float alpha, const float *x, int n)
{
    (void)native;
    (void)y;
    (void)alpha;
    (void)x;
    (void)n;
    return VM_DEVICE_ERR_UNSUPPORTED;
}

int videocore_gemm(void *native, float *C, const float *A, const float *B,
                   int m, int n, int k, float alpha, float beta)
{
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

#endif /* VECMAT_VIDEOCORE_OPENCL */
