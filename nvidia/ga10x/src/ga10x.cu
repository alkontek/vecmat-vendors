// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * CUDA side of the GA10x device. Compiled for sm_86 and sm_87, not as a
 * float object. f32 GEMM runs on the Ampere tensor cores (WMMA TF32).
 * Host copies stage through pinned memory so the device transfer stays
 * asynchronous. Caller pointers stay valid until the queue is synced.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>
#include <mma.h>

/**
 * @brief 16x16x8 TF32 WMMA GEMM kernel (C = alpha * A*B + beta * C).
 *
 * Inputs remain f32; each product is rounded to TF32. Short edges are
 * zero-padded. When @p k is 0, A and B are not read.
 *
 * @param C Output matrix (m x n), row-major; may be scaled by beta in-place.
 * @param A Input matrix A (m x k), row-major; may be null if unused.
 * @param B Input matrix B (k x n), row-major; may be null if unused.
 * @param m Number of rows of A and C.
 * @param n Number of columns of B and C.
 * @param k Shared inner dimension of A and B.
 * @param alpha Scale factor for the A*B product.
 * @param beta Scale factor for the existing C values (0 skips reading C).
 */
__global__ void ga10x_gemm_tf32(float *C, const float *A, const float *B,
                                int m, int n, int k, float alpha, float beta)
{
    const int TM = 16;
    const int TN = 16;
    const int TK = 8;
    const int warp_in_block = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int warps = (int)blockDim.x >> 5;
    const int tiles_n = (n + TN - 1) / TN;
    const int tile = (int)blockIdx.x * warps + warp_in_block;
    const int tile_count = ((m + TM - 1) / TM) * tiles_n;
    int tile_m, tile_n, stride;
    extern __shared__ float smem[];
    float *as, *bs, *cs;

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 8,
                           nvcuda::wmma::precision::tf32, nvcuda::wmma::row_major> af;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 8,
                           nvcuda::wmma::precision::tf32, nvcuda::wmma::row_major> bf;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 8, float> cf;

    if (tile >= tile_count) {
        return;
    }
    tile_m = tile / tiles_n;
    tile_n = tile - tile_m * tiles_n;
    stride = TM * TK + TK * TN + TM * TN;
    as = smem + warp_in_block * stride;
    bs = as + TM * TK;
    cs = bs + TK * TN;

    nvcuda::wmma::fill_fragment(cf, 0.0f);
    for (int kk = 0; kk < k; kk += TK) {
        for (int i = lane; i < TM * TK; i += 32) {
            const int r = i / TK;
            const int c = i - r * TK;
            const int gr = tile_m * TM + r;
            const int gc = kk + c;
            as[i] = (A && gr < m && gc < k)
                ? A[(size_t)gr * (size_t)k + (size_t)gc] : 0.0f;
        }
        for (int i = lane; i < TK * TN; i += 32) {
            const int r = i / TN;
            const int c = i - r * TN;
            const int gr = kk + r;
            const int gc = tile_n * TN + c;
            bs[i] = (B && gr < k && gc < n)
                ? B[(size_t)gr * (size_t)n + (size_t)gc] : 0.0f;
        }
        __syncwarp();
        nvcuda::wmma::load_matrix_sync(af, as, TK);
        nvcuda::wmma::load_matrix_sync(bf, bs, TN);
        nvcuda::wmma::mma_sync(cf, af, bf, cf);
        __syncwarp();
    }

    nvcuda::wmma::store_matrix_sync(cs, cf, TN, nvcuda::wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < TM * TN; i += 32) {
        const int r = i / TN;
        const int c = i - r * TN;
        const int gr = tile_m * TM + r;
        const int gc = tile_n * TN + c;
        if (gr < m && gc < n) {
            const float acc = cs[r * TN + c];
            const float prev = (beta != 0.0f)
                ? C[(size_t)gr * (size_t)n + (size_t)gc] : 0.0f;
            C[(size_t)gr * (size_t)n + (size_t)gc] = alpha * acc + beta * prev;
        }
    }
}

extern "C" {

#include <vecmat.h>

/* Pinned slab reused across copies. cudaMallocHost while this queue still has
 * work queued deadlocks against the legacy default stream, and doing it on
 * every copy makes the benchmark's 200k iterations never return. */
struct ga10x_pin {
    void *ptr;
    size_t cap;
    void *copy_to;    /* Host destination filled from ptr after a successful sync. */
    size_t copy_bytes;
    int in_use;
    struct ga10x_pin *next;
};

struct ga10x_pending {
    void *ptr; /* Device temp from ga10x_copy. cudaFree after sync. */
    struct ga10x_pending *next;
};

struct ga10x_wrap {
    void *host;
    void *dev;
    struct ga10x_wrap *next;
};

struct ga10x_queue {
    cudaStream_t stream;
    struct ga10x_pin *pins; /* oldest first, so read copy-back stays in order */
    struct ga10x_pin *pins_tail;
    struct ga10x_pending *dev_pending;
    int pending_work; /* Non-zero once a copy or kernel is queued since the last sync. */
};

/* Free pinned slots kept ready so the next copies do not allocate while work is queued. */
enum { GA10X_PIN_SPARES = 2 };

static struct ga10x_wrap *ga10x_wraps;

/**
 * @brief Map a CUDA error onto a device status.
 *
 * @param err CUDA status from the call just made.
 * @return `VM_DEVICE_OK`, `VM_DEVICE_ERR_NOMEM` for an allocation failure,
 *         or `VM_DEVICE_ERR_DEVICE` for any other error.
 */
static int ga10x_map(cudaError_t err)
{
    if (err == cudaSuccess) {
        return VM_DEVICE_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return VM_DEVICE_ERR_NOMEM;
    }
    return VM_DEVICE_ERR_DEVICE;
}

/**
 * @brief Make @p ordinal the current CUDA device.
 *
 * @param ordinal Device index from `ga10x_probe`.
 * @return Mapped `cudaSetDevice` status.
 */
static int ga10x_set(int ordinal)
{
    return ga10x_map(cudaSetDevice(ordinal));
}

/**
 * @brief Wait for @p q, copy reads back, and free device temps.
 *
 * Pinned slabs stay allocated and become free for the next copy. They are
 * released with `cudaFreeHost` only when the queue is destroyed, after this
 * wait, so that call is not made against a busy stream.
 *
 * @param q Queue to drain.
 * @return Mapped `cudaStreamSynchronize` status. Device temps are freed
 *         either way. Read copy-back runs only when the wait succeeds.
 */
static int ga10x_flush(ga10x_queue *q)
{
    ga10x_pin *pin;
    ga10x_pending *node;
    int rc = ga10x_map(cudaStreamSynchronize(q->stream));

    for (pin = q->pins; pin; pin = pin->next) {
        if (rc == VM_DEVICE_OK && pin->in_use && pin->copy_to) {
            memcpy(pin->copy_to, pin->ptr, pin->copy_bytes);
        }
        pin->in_use = 0;
        pin->copy_to = NULL;
        pin->copy_bytes = 0;
    }
    node = q->dev_pending;
    q->dev_pending = NULL;
    while (node) {
        ga10x_pending *next = node->next;
        cudaFree(node->ptr);
        free(node);
        node = next;
    }
    q->pending_work = 0;
    return rc;
}

/**
 * @brief Append a pinned slab to @p q.
 *
 * The stream must be idle. `cudaMallocHost` synchronizes the legacy default
 * stream, which deadlocks with a copy or kernel still queued here.
 *
 * @param q Queue that will own the slab.
 * @param bytes Capacity in bytes.
 * @param in_use Non-zero when the caller is about to use the slab.
 * @param copy_to Host read destination, or NULL.
 * @param out Receives the slab. May be NULL when only a spare is reserved.
 * @return `VM_DEVICE_OK`, or a mapped CUDA / allocation status.
 */
static int ga10x_pin_add(ga10x_queue *q, size_t bytes, int in_use, void *copy_to,
                         ga10x_pin **out)
{
    void *mem = NULL;
    ga10x_pin *pin;
    int rc = ga10x_map(cudaMallocHost(&mem, bytes));

    if (out) {
        *out = NULL;
    }
    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    pin = (ga10x_pin *)calloc(1, sizeof *pin);
    if (!pin) {
        cudaFreeHost(mem);
        return VM_DEVICE_ERR_NOMEM;
    }
    pin->ptr = mem;
    pin->cap = bytes;
    pin->in_use = in_use;
    pin->copy_to = copy_to;
    pin->copy_bytes = (in_use && copy_to) ? bytes : 0;
    if (q->pins_tail) {
        q->pins_tail->next = pin;
    } else {
        q->pins = pin;
    }
    q->pins_tail = pin;
    if (out) {
        *out = pin;
    }
    return VM_DEVICE_OK;
}

/**
 * @brief Keep @p want free slabs of at least @p bytes.
 *
 * Called only while the stream is idle, so the extra `cudaMallocHost` calls
 * cannot deadlock with queued work.
 *
 * @param q Queue whose pool is topped up.
 * @param bytes Minimum capacity of each spare.
 * @param want Number of free slabs to have ready.
 * @return `VM_DEVICE_OK`, or the status from `ga10x_pin_add`.
 */
static int ga10x_pin_spares(ga10x_queue *q, size_t bytes, int want)
{
    int have = 0;
    ga10x_pin *pin;

    for (pin = q->pins; pin; pin = pin->next) {
        if (!pin->in_use && pin->cap >= bytes) {
            have++;
        }
    }
    while (have < want) {
        int rc = ga10x_pin_add(q, bytes, 0, NULL, NULL);
        if (rc != VM_DEVICE_OK) {
            return rc;
        }
        have++;
    }
    return VM_DEVICE_OK;
}

/**
 * @brief Take a pinned slab of at least @p bytes.
 *
 * A free slab is reused. Otherwise queued work is finished first, and the
 * new slab is allocated on an idle stream. Two spare slabs are then reserved
 * so the next copies in this queue do not allocate again.
 *
 * @param q Queue that owns the pool.
 * @param bytes Bytes the copy will use.
 * @param copy_to Host destination for a later read, or NULL.
 * @param out Receives the slab.
 * @return `VM_DEVICE_OK`, or a flush / allocation status.
 */
static int ga10x_pin_acquire(ga10x_queue *q, size_t bytes, void *copy_to, ga10x_pin **out)
{
    ga10x_pin *pin;
    int rc;

    *out = NULL;
    for (pin = q->pins; pin; pin = pin->next) {
        if (!pin->in_use && pin->cap >= bytes) {
            break;
        }
    }
    if (!pin && q->pending_work) {
        rc = ga10x_flush(q);
        if (rc != VM_DEVICE_OK) {
            return rc;
        }
        for (pin = q->pins; pin; pin = pin->next) {
            if (!pin->in_use && pin->cap >= bytes) {
                break;
            }
        }
    }
    if (!pin) {
        rc = ga10x_pin_add(q, bytes, 1, copy_to, &pin);
        if (rc != VM_DEVICE_OK) {
            return rc;
        }
    } else {
        pin->in_use = 1;
        pin->copy_to = copy_to;
        pin->copy_bytes = copy_to ? bytes : 0;
    }
    if (!q->pending_work) {
        rc = ga10x_pin_spares(q, bytes, GA10X_PIN_SPARES);
        if (rc != VM_DEVICE_OK) {
            pin->in_use = 0;
            pin->copy_to = NULL;
            pin->copy_bytes = 0;
            return rc;
        }
    }
    *out = pin;
    return VM_DEVICE_OK;
}

/**
 * @brief Keep a device temp alive until the next flush.
 *
 * @param q Queue that will outlive the queued copy.
 * @param ptr Device allocation from `cudaMalloc`.
 * @return `VM_DEVICE_OK`, or `VM_DEVICE_ERR_NOMEM` after freeing @p ptr.
 */
static int ga10x_retain_dev(ga10x_queue *q, void *ptr)
{
    ga10x_pending *node;

    if (!ptr) {
        return VM_DEVICE_OK;
    }
    node = (ga10x_pending *)malloc(sizeof *node);
    if (!node) {
        (void)ga10x_flush(q);
        cudaFree(ptr);
        return VM_DEVICE_ERR_NOMEM;
    }
    node->ptr = ptr;
    node->next = q->dev_pending;
    q->dev_pending = node;
    return VM_DEVICE_OK;
}

/**
 * @brief Remember a host mapping so destroy can unregister it.
 *
 * @param host Caller pointer passed to `cudaHostRegister`.
 * @param dev Device pointer from `cudaHostGetDevicePointer`.
 * @return `VM_DEVICE_OK`, or `VM_DEVICE_ERR_NOMEM`.
 */
static int ga10x_wrap_add(void *host, void *dev)
{
    ga10x_wrap *w = (ga10x_wrap *)malloc(sizeof *w);

    if (!w) {
        return VM_DEVICE_ERR_NOMEM;
    }
    w->host = host;
    w->dev = dev;
    w->next = ga10x_wraps;
    ga10x_wraps = w;
    return VM_DEVICE_OK;
}

/**
 * @brief Drop the wrap record for @p dev and return its host pointer.
 *
 * @param dev Device pointer stored as the buffer native handle.
 * @return The caller pointer, or NULL when @p dev was not wrapped.
 */
static void *ga10x_wrap_take(void *dev)
{
    ga10x_wrap **pp = &ga10x_wraps;

    while (*pp) {
        if ((*pp)->dev == dev) {
            ga10x_wrap *w = *pp;
            void *host = w->host;
            *pp = w->next;
            free(w);
            return host;
        }
        pp = &(*pp)->next;
    }
    return NULL;
}

/**
 * @brief Try a page-aligned `cudaHostRegister` on @p ordinal.
 *
 * Used for compute capability 8.7. A discrete 8.6 device never calls this.
 *
 * @param ordinal CUDA device index.
 * @return 1 when the host pointer maps to a device pointer, else 0.
 */
static int ga10x_map_works(int ordinal)
{
    void *raw;
    void *page;
    void *dev = NULL;
    uintptr_t addr;
    cudaError_t err;

    if (ga10x_set(ordinal) != VM_DEVICE_OK) {
        return 0;
    }
    raw = malloc(8192);
    if (!raw) {
        return 0;
    }
    addr = ((uintptr_t)raw + 4095u) & ~(uintptr_t)4095u;
    page = (void *)addr;
    err = cudaHostRegister(page, 4096, cudaHostRegisterMapped);
    if (err == cudaSuccess) {
        err = cudaHostGetDevicePointer(&dev, page, 0);
    }
    if (err == cudaSuccess && dev) {
        cudaHostUnregister(page);
        free(raw);
        return 1;
    }
    if (err == cudaSuccess) {
        cudaHostUnregister(page);
    }
    free(raw);
    return 0;
}

/**
 * @brief Find the first compute-capability 8.6 or 8.7 device.
 *
 * 8.6 is a discrete GeForce 30xx part. 8.7 is Jetson Orin. A failed
 * property query skips that device. No match, or a failed device count,
 * registers nothing. @p host_memory is set only for an integrated 8.7
 * device whose `cudaHostRegister` mapping succeeds.
 *
 * @param ordinal Receives the CUDA device index.
 * @param mem_bytes Receives `totalGlobalMem` for that device.
 * @param host_memory Receives 1 when `buffer_wrap` can map caller memory.
 * @return `VM_DEVICE_OK`, or `VM_DEVICE_ERR_UNSUPPORTED`.
 */
int ga10x_probe(int *ordinal, size_t *mem_bytes, int *host_memory)
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);

    if (host_memory) {
        *host_memory = 0;
    }
    if (err != cudaSuccess || count <= 0) {
        return VM_DEVICE_ERR_UNSUPPORTED;
    }

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop;
        err = cudaGetDeviceProperties(&prop, i);
        if (err != cudaSuccess) {
            continue;
        }
        if (prop.major == 8 && (prop.minor == 6 || prop.minor == 7)) {
            *ordinal = i;
            *mem_bytes = (size_t)prop.totalGlobalMem;
            if (host_memory && prop.minor == 7 && prop.integrated
                    && prop.canMapHostMemory && ga10x_map_works(i)) {
                *host_memory = 1;
            }
            return VM_DEVICE_OK;
        }
    }
    return VM_DEVICE_ERR_UNSUPPORTED;
}

/**
 * @brief Allocate device memory.
 *
 * @param ordinal CUDA device index.
 * @param bytes Number of bytes. The caller has already rejected zero.
 * @param native Receives the device pointer.
 * @return Mapped `cudaMalloc` status.
 */
int ga10x_buffer_create(int ordinal, size_t bytes, void **native)
{
    int rc = ga10x_set(ordinal);
    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    return ga10x_map(cudaMalloc(native, bytes));
}

/**
 * @brief Free a device allocation, or unregister a wrapped host pointer.
 *
 * Does nothing when the device cannot be selected. @p wrapped is non-zero
 * for `ga10x_buffer_wrap`. That path never frees the caller pointer.
 *
 * @param ordinal CUDA device index.
 * @param native Device pointer from create or wrap.
 * @param wrapped Non-zero when @p native came from `ga10x_buffer_wrap`.
 */
void ga10x_buffer_destroy(int ordinal, void *native, int wrapped)
{
    void *host;

    if (ga10x_set(ordinal) != VM_DEVICE_OK) {
        return;
    }
    if (!wrapped) {
        cudaFree(native);
        return;
    }
    host = ga10x_wrap_take(native);
    if (host) {
        cudaHostUnregister(host);
    }
}

/**
 * @brief Map caller memory onto the device.
 *
 * The caller pointer stays owned by the caller. The native handle is the
 * device pointer kernels use.
 *
 * @param ordinal CUDA device index.
 * @param host Caller pointer. Must stay valid until the buffer is destroyed.
 * @param bytes Number of bytes.
 * @param native Receives the device pointer.
 * @return `VM_DEVICE_OK`, or a mapped CUDA status.
 */
int ga10x_buffer_wrap(int ordinal, void *host, size_t bytes, void **native)
{
    void *dev = NULL;
    int rc = ga10x_set(ordinal);

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    rc = ga10x_map(cudaHostRegister(host, bytes, cudaHostRegisterMapped));
    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    rc = ga10x_map(cudaHostGetDevicePointer(&dev, host, 0));
    if (rc != VM_DEVICE_OK || !dev) {
        cudaHostUnregister(host);
        if (rc != VM_DEVICE_OK) {
            return rc;
        }
        return VM_DEVICE_ERR_DEVICE;
    }
    rc = ga10x_wrap_add(host, dev);
    if (rc != VM_DEVICE_OK) {
        cudaHostUnregister(host);
        return rc;
    }
    *native = dev;
    return VM_DEVICE_OK;
}

int ga10x_queue_sync(int ordinal, void *native);

/**
 * @brief Create an in-order stream.
 *
 * The stream does not sync with the legacy default stream. Pinned slabs are
 * still allocated only while this stream is idle and then reused: a fresh
 * `cudaMallocHost` on every copy is what kept the benchmark from returning.
 * Ops on this stream stay in order.
 *
 * @param ordinal CUDA device index.
 * @param native Receives the queue object. Freed if the stream cannot be created.
 * @return `VM_DEVICE_OK`, `VM_DEVICE_ERR_NOMEM`, or a mapped CUDA status.
 */
int ga10x_queue_create(int ordinal, void **native)
{
    ga10x_queue *q;
    int rc = ga10x_set(ordinal);
    cudaStream_t stream = NULL;

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    q = (ga10x_queue *)calloc(1, sizeof *q);
    if (!q) {
        return VM_DEVICE_ERR_NOMEM;
    }
    rc = ga10x_map(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (rc != VM_DEVICE_OK) {
        free(q);
        return rc;
    }
    q->stream = stream;
    *native = q;
    return VM_DEVICE_OK;
}

/**
 * @brief Sync a queue, destroy its stream, and free it.
 *
 * A null queue does nothing. The stream is left in place when the device
 * cannot be selected; the queue object is still freed.
 *
 * @param ordinal CUDA device index.
 * @param native Queue from `ga10x_queue_create`, or NULL.
 */
void ga10x_queue_destroy(int ordinal, void *native)
{
    ga10x_queue *q = (ga10x_queue *)native;

    if (!q) {
        return;
    }
    (void)ga10x_queue_sync(ordinal, q);
    if (ga10x_set(ordinal) == VM_DEVICE_OK) {
        ga10x_pin *pin = q->pins;
        while (pin) {
            ga10x_pin *next = pin->next;
            cudaFreeHost(pin->ptr);
            free(pin);
            pin = next;
        }
        q->pins = NULL;
        q->pins_tail = NULL;
        cudaStreamDestroy(q->stream);
    }
    free(q);
}

/**
 * @brief Wait for the stream, copy reads back, and recycle pinned slabs.
 *
 * Device temps are freed. Pinned slabs stay in the queue pool.
 *
 * @param ordinal CUDA device index.
 * @param native Queue from `ga10x_queue_create`.
 * @return Mapped `cudaStreamSynchronize` status.
 */
int ga10x_queue_sync(int ordinal, void *native)
{
    ga10x_queue *q = (ga10x_queue *)native;
    int rc = ga10x_set(ordinal);

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    return ga10x_flush(q);
}

/**
 * @brief Queue a host-to-device copy.
 *
 * Copies @p src into a reused pinned slab, then `cudaMemcpyAsync` from that
 * slab. The caller pointer is not passed to `cudaMemcpyAsync`. It must still
 * stay valid until the queue is synced.
 *
 * @param ordinal CUDA device index.
 * @param native Queue whose stream receives the copy.
 * @param dst Device buffer.
 * @param offset Byte offset into @p dst.
 * @param src Host pointer. Must stay valid until the queue is synced.
 * @param bytes Number of bytes.
 * @return `VM_DEVICE_OK`, or a mapped CUDA status.
 */
int ga10x_write(int ordinal, void *native, void *dst, size_t offset,
                const void *src, size_t bytes)
{
    ga10x_queue *q = (ga10x_queue *)native;
    ga10x_pin *pin = NULL;
    int rc = ga10x_set(ordinal);
    char *dev = (char *)dst + offset;

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    if (bytes == 0) {
        return VM_DEVICE_OK;
    }
    rc = ga10x_pin_acquire(q, bytes, NULL, &pin);
    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    memcpy(pin->ptr, src, bytes);
    rc = ga10x_map(cudaMemcpyAsync(dev, pin->ptr, bytes, cudaMemcpyHostToDevice, q->stream));
    if (rc != VM_DEVICE_OK) {
        pin->in_use = 0;
        pin->copy_to = NULL;
        pin->copy_bytes = 0;
        return rc;
    }
    q->pending_work = 1;
    return VM_DEVICE_OK;
}

/**
 * @brief Queue a device-to-host copy.
 *
 * `cudaMemcpyAsync` lands in a reused pinned slab. The caller pointer is
 * filled from that slab when the queue syncs. It is not passed to
 * `cudaMemcpyAsync`, and it must stay valid until that sync returns.
 *
 * @param ordinal CUDA device index.
 * @param native Queue whose stream receives the copy.
 * @param src Device buffer.
 * @param offset Byte offset into @p src.
 * @param dst Host pointer. Must stay valid until the queue is synced.
 * @param bytes Number of bytes.
 * @return `VM_DEVICE_OK`, or a mapped CUDA status.
 */
int ga10x_read(int ordinal, void *native, const void *src, size_t offset,
               void *dst, size_t bytes)
{
    ga10x_queue *q = (ga10x_queue *)native;
    ga10x_pin *pin = NULL;
    int rc = ga10x_set(ordinal);
    const char *dev = (const char *)src + offset;

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    if (bytes == 0) {
        return VM_DEVICE_OK;
    }
    rc = ga10x_pin_acquire(q, bytes, dst, &pin);
    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    rc = ga10x_map(cudaMemcpyAsync(pin->ptr, dev, bytes, cudaMemcpyDeviceToHost, q->stream));
    if (rc != VM_DEVICE_OK) {
        pin->in_use = 0;
        pin->copy_to = NULL;
        pin->copy_bytes = 0;
        return rc;
    }
    q->pending_work = 1;
    return VM_DEVICE_OK;
}

/**
 * @brief Queue a device-to-device copy.
 *
 * Copies through a temporary so the two ranges may overlap. The temporary
 * is retained until sync. A zero byte count does nothing.
 *
 * @param ordinal CUDA device index.
 * @param native Queue whose stream receives the copy.
 * @param dst Destination device buffer.
 * @param dst_offset Byte offset into @p dst.
 * @param src Source device buffer.
 * @param src_offset Byte offset into @p src.
 * @param bytes Number of bytes.
 * @return `VM_DEVICE_OK`, or a mapped CUDA status.
 */
int ga10x_copy(int ordinal, void *native, void *dst, size_t dst_offset,
               const void *src, size_t src_offset, size_t bytes)
{
    ga10x_queue *q = (ga10x_queue *)native;
    int rc = ga10x_set(ordinal);
    void *tmp = NULL;
    char *d = (char *)dst + dst_offset;
    const char *s = (const char *)src + src_offset;

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    if (bytes == 0) {
        return VM_DEVICE_OK;
    }
    /* cudaMalloc synchronizes the default stream. Drain this queue first. */
    if (q->pending_work) {
        rc = ga10x_flush(q);
        if (rc != VM_DEVICE_OK) {
            return rc;
        }
    }
    /* A temporary makes overlapping device ranges well defined. */
    rc = ga10x_map(cudaMalloc(&tmp, bytes));
    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    rc = ga10x_map(cudaMemcpyAsync(tmp, s, bytes, cudaMemcpyDeviceToDevice, q->stream));
    if (rc == VM_DEVICE_OK) {
        rc = ga10x_map(cudaMemcpyAsync(d, tmp, bytes, cudaMemcpyDeviceToDevice, q->stream));
    }
    if (rc != VM_DEVICE_OK) {
        (void)ga10x_flush(q);
        cudaFree(tmp);
        return rc;
    }
    /* cudaFree is not ordered with the stream, so the temporary stays until sync. */
    rc = ga10x_retain_dev(q, tmp);
    if (rc == VM_DEVICE_OK) {
        q->pending_work = 1;
    }
    return rc;
}

/**
 * @brief `dst[i] = a[i] + b[i]` for `i` in `[0, n)`.
 *
 * @param dst Device output.
 * @param a Device addend.
 * @param b Device addend.
 * @param n Element count.
 */
__global__ void ga10x_add_k(float *dst, const float *a, const float *b, int n)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] = a[i] + b[i];
    }
}

/**
 * @brief `dst[i] = a[i] * b[i]` for `i` in `[0, n)`.
 *
 * @param dst Device output.
 * @param a Device factor.
 * @param b Device factor.
 * @param n Element count.
 */
__global__ void ga10x_mul_k(float *dst, const float *a, const float *b, int n)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] = a[i] * b[i];
    }
}

/**
 * @brief `y[i] += alpha * x[i]` for `i` in `[0, n)`.
 *
 * @param y Device vector, updated in place.
 * @param alpha Scale applied to @p x.
 * @param x Device vector.
 * @param n Element count.
 */
__global__ void ga10x_axpy_k(float *y, float alpha, const float *x, int n)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        y[i] += alpha * x[i];
    }
}

/**
 * @brief Launch `ga10x_add_k` on the queue stream.
 *
 * @param ordinal CUDA device index.
 * @param native Queue whose stream runs the kernel.
 * @param dst Device output.
 * @param a Device addend.
 * @param b Device addend.
 * @param n Element count.
 * @return Mapped launch status.
 */
int ga10x_add(int ordinal, void *native, float *dst, const float *a,
              const float *b, int n)
{
    ga10x_queue *q = (ga10x_queue *)native;
    int threads = 128;
    int blocks = (n + threads - 1) / threads;
    int rc = ga10x_set(ordinal);

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    ga10x_add_k<<<blocks, threads, 0, q->stream>>>(dst, a, b, n);
    rc = ga10x_map(cudaGetLastError());
    if (rc == VM_DEVICE_OK) {
        q->pending_work = 1;
    }
    return rc;
}

/**
 * @brief Launch `ga10x_mul_k` on the queue stream.
 *
 * @param ordinal CUDA device index.
 * @param native Queue whose stream runs the kernel.
 * @param dst Device output.
 * @param a Device factor.
 * @param b Device factor.
 * @param n Element count.
 * @return Mapped launch status.
 */
int ga10x_mul(int ordinal, void *native, float *dst, const float *a,
              const float *b, int n)
{
    ga10x_queue *q = (ga10x_queue *)native;
    int threads = 128;
    int blocks = (n + threads - 1) / threads;
    int rc = ga10x_set(ordinal);

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    ga10x_mul_k<<<blocks, threads, 0, q->stream>>>(dst, a, b, n);
    rc = ga10x_map(cudaGetLastError());
    if (rc == VM_DEVICE_OK) {
        q->pending_work = 1;
    }
    return rc;
}

/**
 * @brief Launch `ga10x_axpy_k` on the queue stream.
 *
 * @param ordinal CUDA device index.
 * @param native Queue whose stream runs the kernel.
 * @param y Device vector, updated in place.
 * @param alpha Scale applied to @p x.
 * @param x Device vector.
 * @param n Element count.
 * @return Mapped launch status.
 */
int ga10x_axpy(int ordinal, void *native, float *y, float alpha,
               const float *x, int n)
{
    ga10x_queue *q = (ga10x_queue *)native;
    int threads = 128;
    int blocks = (n + threads - 1) / threads;
    int rc = ga10x_set(ordinal);

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    ga10x_axpy_k<<<blocks, threads, 0, q->stream>>>(y, alpha, x, n);
    rc = ga10x_map(cudaGetLastError());
    if (rc == VM_DEVICE_OK) {
        q->pending_work = 1;
    }
    return rc;
}

/**
 * @brief Launch `ga10x_gemm_tf32` on the queue stream.
 *
 * An empty tile count (m or n is zero) returns success without a launch.
 * `k == 0` is left to the kernel, which does not read A or B.
 *
 * @param ordinal CUDA device index.
 * @param native Queue whose stream runs the kernel.
 * @param C Device output, m by n, row-major.
 * @param A Device matrix, m by k, row-major.
 * @param B Device matrix, k by n, row-major.
 * @param m Rows of A and C.
 * @param n Columns of B and C.
 * @param k Inner dimension.
 * @param alpha Scale for the product.
 * @param beta Scale for the existing C.
 * @return Mapped launch status, or `VM_DEVICE_OK` when nothing is launched.
 */
int ga10x_gemm(int ordinal, void *native, float *C, const float *A,
               const float *B, int m, int n, int k, float alpha, float beta)
{
    ga10x_queue *q = (ga10x_queue *)native;
    const int tiles_m = (m + 15) / 16;
    const int tiles_n = (n + 15) / 16;
    const int tiles = tiles_m * tiles_n;
    const int warps = 4;
    const int blocks = (tiles + warps - 1) / warps;
    const size_t smem = (size_t)warps * (16 * 8 + 8 * 16 + 16 * 16) * sizeof(float);
    int rc = ga10x_set(ordinal);

    if (rc != VM_DEVICE_OK) {
        return rc;
    }
    if (tiles == 0) {
        return VM_DEVICE_OK;
    }
    ga10x_gemm_tf32<<<blocks, warps * 32, smem, q->stream>>>(
        C, A, B, m, n, k, alpha, beta);
    rc = ga10x_map(cudaGetLastError());
    if (rc == VM_DEVICE_OK) {
        q->pending_work = 1;
    }
    return rc;
}

} /* extern "C" */
