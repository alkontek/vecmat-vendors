// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief GA10x device crossover bench.
 *
 * Same f32 matrix as the core CPU device bench. Add, mul, and axpy at
 * 32, 128, 1 Ki, 64 Ki, 1 Mi, and 16 Mi. Gemm at square 16, 17, 64, 256,
 * 1024, and skinny 64×1024×64. Each case is end-to-end (write, op, read,
 * finish) and resident (op and finish). A chain runs four resident adds
 * and four axpys, then one read. Wrap rows are registered only when the
 * device sets VM_DEVICE_CAP_HOST_MEMORY. Nothing is registered when the
 * probe does not find an 8.6 or 8.7 GPU, so a missing card prints no time.
 *
 * The harness times the whole function. The iteration count in the tag is
 * the repeated region.
 */

#include <stdlib.h>
#include <string.h>
#include <vecmat.h>
#include <vecmat_nvidia_ga10x.h>

#include "unitest.h"

#if defined(VECMAT_HAVE_ABI_32)

enum { CHAIN_PAIRS = 4 };
enum { GA10X_E2E = 0, GA10X_RESIDENT = 1, GA10X_WRAP = 2 };
enum { OP_ADD = 0, OP_MUL = 1, OP_AXPY = 2 };
enum { GA10X_BENCH_MAX = 96 };

static volatile float sink;
static vm_device *ga10x_dev;
static struct benchmark_node ga10x_nodes[GA10X_BENCH_MAX];
static int ga10x_node_count;

static void consume(const float *p, int n)
{
    sink = p[0] + p[n - 1];
}

static void must(int status)
{
    if (status != VM_DEVICE_OK) {
        abort();
    }
}

static float *fill_alloc(int n, int seed)
{
    float *p;

    if (n <= 0) {
        return NULL;
    }
    p = (float *)malloc((size_t)n * sizeof(float));
    if (!p) {
        abort();
    }
    for (int i = 0; i < n; ++i) {
        p[i] = (float)((i * 3 + seed) % 17) - 8.0f;
    }
    return p;
}

typedef struct ga10x_ws {
    vm_queue *q;
    vm_buffer *a;
    vm_buffer *b;
    vm_buffer *c;
    float *ha;
    float *hb;
    float *hc;
    size_t bytes_a;
    size_t bytes_b;
    size_t bytes_c;
    int wrap;
} ga10x_ws;

static void ga10x_ws_open(ga10x_ws *w, int na, int nb, int nc, int seed, int wrap)
{
    if (!ga10x_dev) {
        abort();
    }
    w->q = NULL;
    w->a = w->b = w->c = NULL;
    w->ha = w->hb = w->hc = NULL;
    w->wrap = wrap;
    w->bytes_a = (size_t)na * sizeof(float);
    w->bytes_b = (size_t)nb * sizeof(float);
    w->bytes_c = (size_t)nc * sizeof(float);
    must(vm_queue_create(ga10x_dev, &w->q));
    w->ha = fill_alloc(na, seed);
    w->hb = fill_alloc(nb, seed + 1);
    w->hc = fill_alloc(nc, seed + 2);
    if (na > 0) {
        if (wrap) {
            must(vm_buffer_wrap(ga10x_dev, w->ha, w->bytes_a, &w->a));
        } else {
            must(vm_buffer_create(ga10x_dev, w->bytes_a, &w->a));
        }
    }
    if (nb > 0) {
        if (wrap) {
            must(vm_buffer_wrap(ga10x_dev, w->hb, w->bytes_b, &w->b));
        } else {
            must(vm_buffer_create(ga10x_dev, w->bytes_b, &w->b));
        }
    }
    if (nc > 0) {
        if (wrap) {
            must(vm_buffer_wrap(ga10x_dev, w->hc, w->bytes_c, &w->c));
        } else {
            must(vm_buffer_create(ga10x_dev, w->bytes_c, &w->c));
        }
    }
}

static void ga10x_ws_close(ga10x_ws *w)
{
    vm_queue_destroy(w->q);
    vm_buffer_destroy(w->a);
    vm_buffer_destroy(w->b);
    vm_buffer_destroy(w->c);
    free(w->ha);
    free(w->hb);
    free(w->hc);
}

static void ew_run(int op, int n, int iters, int mode)
{
    ga10x_ws w;
    const int wrap = mode == GA10X_WRAP;
    const int nb = op == OP_AXPY ? 0 : n;

    ga10x_ws_open(&w, n, nb, n, 1, wrap);
    if (mode == GA10X_RESIDENT) {
        must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
        if (op == OP_AXPY) {
            must(vm_queue_write(w.q, w.c, 0, w.hc, w.bytes_c));
        } else {
            must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        }
        must(vm_queue_finish(w.q));
    }
    for (int i = 0; i < iters; ++i) {
        if (mode == GA10X_E2E) {
            must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
            if (op == OP_AXPY) {
                must(vm_queue_write(w.q, w.c, 0, w.hc, w.bytes_c));
            } else {
                must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
            }
        }
        if (op == OP_ADD) {
            must(vm_queue_array_add(w.q, VM_DTYPE_F32, w.c, w.a, w.b, n));
        } else if (op == OP_MUL) {
            must(vm_queue_array_mul(w.q, VM_DTYPE_F32, w.c, w.a, w.b, n));
        } else {
            must(vm_queue_axpy(w.q, VM_DTYPE_F32, w.c, 1.5, w.a, n));
        }
        if (mode == GA10X_E2E) {
            must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
            w.ha[0] = w.hc[0];
        }
        must(vm_queue_finish(w.q));
    }
    if (mode == GA10X_RESIDENT) {
        must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
        must(vm_queue_finish(w.q));
    }
    consume(w.hc, n);
    ga10x_ws_close(&w);
}

static void gemm_run(int m, int n, int k, int iters, int mode)
{
    ga10x_ws w;
    const int wrap = mode == GA10X_WRAP;

    ga10x_ws_open(&w, m * k, k * n, m * n, 1, wrap);
    if (mode == GA10X_RESIDENT) {
        must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
        must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        must(vm_queue_finish(w.q));
    }
    for (int i = 0; i < iters; ++i) {
        if (mode == GA10X_E2E) {
            must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
            must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        }
        must(vm_queue_gemm(w.q, VM_DTYPE_F32, m, n, k, 1.0, w.a, w.b, 0.0, w.c));
        if (mode == GA10X_E2E) {
            must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
            w.ha[0] = w.hc[0];
        }
        must(vm_queue_finish(w.q));
    }
    if (mode == GA10X_RESIDENT) {
        must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
        must(vm_queue_finish(w.q));
    }
    consume(w.hc, m * n);
    ga10x_ws_close(&w);
}

/* Resident adds and axpys, then one read. Wrap leaves the result in host memory. */
static void chain_run(int n, int iters, int wrap)
{
    ga10x_ws w;

    ga10x_ws_open(&w, n, n, n, 1, wrap);
    if (!wrap) {
        must(vm_queue_write(w.q, w.a, 0, w.ha, w.bytes_a));
        must(vm_queue_write(w.q, w.b, 0, w.hb, w.bytes_b));
        must(vm_queue_finish(w.q));
    }
    for (int i = 0; i < iters; ++i) {
        for (int k = 0; k < CHAIN_PAIRS; ++k) {
            must(vm_queue_array_add(w.q, VM_DTYPE_F32, w.c, w.a, w.b, n));
            must(vm_queue_axpy(w.q, VM_DTYPE_F32, w.c, 1.5, w.b, n));
        }
        if (!wrap) {
            must(vm_queue_read(w.q, w.c, 0, w.hc, w.bytes_c));
        }
        must(vm_queue_finish(w.q));
    }
    consume(w.hc, n);
    ga10x_ws_close(&w);
}

#define EW_FN(opname, opid, mode, mode_id, n, iters, tag, wrapflag) \
    static void ga10x_##opname##_##mode##_##tag(void) \
    { \
        (void)wrapflag; \
        ew_run(opid, n, iters, mode_id); \
    }

#define GEMM_FN(mode, mode_id, m, n, k, iters, tag, wrapflag) \
    static void ga10x_gemm_##mode##_##tag(void) \
    { \
        (void)wrapflag; \
        gemm_run(m, n, k, iters, mode_id); \
    }

#define CHAIN_FN(mode, n, iters, tag, wrapflag) \
    static void ga10x_chain_##mode##_##tag(void) \
    { \
        chain_run(n, iters, wrapflag); \
    }

#define GA10X_EW(X) \
    X(add, OP_ADD, e2e, GA10X_E2E, 32, 200000, n32, 0) \
    X(add, OP_ADD, resident, GA10X_RESIDENT, 32, 200000, n32, 0) \
    X(add, OP_ADD, wrap, GA10X_WRAP, 32, 200000, n32, 1) \
    X(add, OP_ADD, e2e, GA10X_E2E, 128, 100000, n128, 0) \
    X(add, OP_ADD, resident, GA10X_RESIDENT, 128, 100000, n128, 0) \
    X(add, OP_ADD, wrap, GA10X_WRAP, 128, 100000, n128, 1) \
    X(add, OP_ADD, e2e, GA10X_E2E, 1024, 20000, n1ki, 0) \
    X(add, OP_ADD, resident, GA10X_RESIDENT, 1024, 20000, n1ki, 0) \
    X(add, OP_ADD, wrap, GA10X_WRAP, 1024, 20000, n1ki, 1) \
    X(add, OP_ADD, e2e, GA10X_E2E, 65536, 2000, n64ki, 0) \
    X(add, OP_ADD, resident, GA10X_RESIDENT, 65536, 2000, n64ki, 0) \
    X(add, OP_ADD, wrap, GA10X_WRAP, 65536, 2000, n64ki, 1) \
    X(add, OP_ADD, e2e, GA10X_E2E, 1048576, 100, n1mi, 0) \
    X(add, OP_ADD, resident, GA10X_RESIDENT, 1048576, 100, n1mi, 0) \
    X(add, OP_ADD, wrap, GA10X_WRAP, 1048576, 100, n1mi, 1) \
    X(add, OP_ADD, e2e, GA10X_E2E, 16777216, 20, n16mi, 0) \
    X(add, OP_ADD, resident, GA10X_RESIDENT, 16777216, 20, n16mi, 0) \
    X(add, OP_ADD, wrap, GA10X_WRAP, 16777216, 20, n16mi, 1) \
    X(mul, OP_MUL, e2e, GA10X_E2E, 32, 200000, n32, 0) \
    X(mul, OP_MUL, resident, GA10X_RESIDENT, 32, 200000, n32, 0) \
    X(mul, OP_MUL, wrap, GA10X_WRAP, 32, 200000, n32, 1) \
    X(mul, OP_MUL, e2e, GA10X_E2E, 128, 100000, n128, 0) \
    X(mul, OP_MUL, resident, GA10X_RESIDENT, 128, 100000, n128, 0) \
    X(mul, OP_MUL, wrap, GA10X_WRAP, 128, 100000, n128, 1) \
    X(mul, OP_MUL, e2e, GA10X_E2E, 1024, 20000, n1ki, 0) \
    X(mul, OP_MUL, resident, GA10X_RESIDENT, 1024, 20000, n1ki, 0) \
    X(mul, OP_MUL, wrap, GA10X_WRAP, 1024, 20000, n1ki, 1) \
    X(mul, OP_MUL, e2e, GA10X_E2E, 65536, 2000, n64ki, 0) \
    X(mul, OP_MUL, resident, GA10X_RESIDENT, 65536, 2000, n64ki, 0) \
    X(mul, OP_MUL, wrap, GA10X_WRAP, 65536, 2000, n64ki, 1) \
    X(mul, OP_MUL, e2e, GA10X_E2E, 1048576, 100, n1mi, 0) \
    X(mul, OP_MUL, resident, GA10X_RESIDENT, 1048576, 100, n1mi, 0) \
    X(mul, OP_MUL, wrap, GA10X_WRAP, 1048576, 100, n1mi, 1) \
    X(mul, OP_MUL, e2e, GA10X_E2E, 16777216, 20, n16mi, 0) \
    X(mul, OP_MUL, resident, GA10X_RESIDENT, 16777216, 20, n16mi, 0) \
    X(mul, OP_MUL, wrap, GA10X_WRAP, 16777216, 20, n16mi, 1) \
    X(axpy, OP_AXPY, e2e, GA10X_E2E, 32, 200000, n32, 0) \
    X(axpy, OP_AXPY, resident, GA10X_RESIDENT, 32, 200000, n32, 0) \
    X(axpy, OP_AXPY, wrap, GA10X_WRAP, 32, 200000, n32, 1) \
    X(axpy, OP_AXPY, e2e, GA10X_E2E, 128, 100000, n128, 0) \
    X(axpy, OP_AXPY, resident, GA10X_RESIDENT, 128, 100000, n128, 0) \
    X(axpy, OP_AXPY, wrap, GA10X_WRAP, 128, 100000, n128, 1) \
    X(axpy, OP_AXPY, e2e, GA10X_E2E, 1024, 20000, n1ki, 0) \
    X(axpy, OP_AXPY, resident, GA10X_RESIDENT, 1024, 20000, n1ki, 0) \
    X(axpy, OP_AXPY, wrap, GA10X_WRAP, 1024, 20000, n1ki, 1) \
    X(axpy, OP_AXPY, e2e, GA10X_E2E, 65536, 2000, n64ki, 0) \
    X(axpy, OP_AXPY, resident, GA10X_RESIDENT, 65536, 2000, n64ki, 0) \
    X(axpy, OP_AXPY, wrap, GA10X_WRAP, 65536, 2000, n64ki, 1) \
    X(axpy, OP_AXPY, e2e, GA10X_E2E, 1048576, 100, n1mi, 0) \
    X(axpy, OP_AXPY, resident, GA10X_RESIDENT, 1048576, 100, n1mi, 0) \
    X(axpy, OP_AXPY, wrap, GA10X_WRAP, 1048576, 100, n1mi, 1) \
    X(axpy, OP_AXPY, e2e, GA10X_E2E, 16777216, 20, n16mi, 0) \
    X(axpy, OP_AXPY, resident, GA10X_RESIDENT, 16777216, 20, n16mi, 0) \
    X(axpy, OP_AXPY, wrap, GA10X_WRAP, 16777216, 20, n16mi, 1)

#define GA10X_GEMM(X) \
    X(e2e, GA10X_E2E, 16, 16, 16, 20000, s16, 0) \
    X(resident, GA10X_RESIDENT, 16, 16, 16, 20000, s16, 0) \
    X(wrap, GA10X_WRAP, 16, 16, 16, 20000, s16, 1) \
    X(e2e, GA10X_E2E, 17, 17, 17, 10000, s17, 0) \
    X(resident, GA10X_RESIDENT, 17, 17, 17, 10000, s17, 0) \
    X(wrap, GA10X_WRAP, 17, 17, 17, 10000, s17, 1) \
    X(e2e, GA10X_E2E, 64, 64, 64, 2000, s64, 0) \
    X(resident, GA10X_RESIDENT, 64, 64, 64, 2000, s64, 0) \
    X(wrap, GA10X_WRAP, 64, 64, 64, 2000, s64, 1) \
    X(e2e, GA10X_E2E, 256, 256, 256, 40, s256, 0) \
    X(resident, GA10X_RESIDENT, 256, 256, 256, 40, s256, 0) \
    X(wrap, GA10X_WRAP, 256, 256, 256, 40, s256, 1) \
    X(e2e, GA10X_E2E, 1024, 1024, 1024, 6, s1024, 0) \
    X(resident, GA10X_RESIDENT, 1024, 1024, 1024, 6, s1024, 0) \
    X(wrap, GA10X_WRAP, 1024, 1024, 1024, 6, s1024, 1) \
    X(e2e, GA10X_E2E, 64, 1024, 64, 200, s64x1024x64, 0) \
    X(resident, GA10X_RESIDENT, 64, 1024, 64, 200, s64x1024x64, 0) \
    X(wrap, GA10X_WRAP, 64, 1024, 64, 200, s64x1024x64, 1)

#define GA10X_CHAIN(X) \
    X(read, 32, 50000, n32, 0) \
    X(wrap, 32, 50000, n32, 1) \
    X(read, 128, 20000, n128, 0) \
    X(wrap, 128, 20000, n128, 1) \
    X(read, 1024, 4000, n1ki, 0) \
    X(wrap, 1024, 4000, n1ki, 1) \
    X(read, 65536, 400, n64ki, 0) \
    X(wrap, 65536, 400, n64ki, 1) \
    X(read, 1048576, 20, n1mi, 0) \
    X(wrap, 1048576, 20, n1mi, 1) \
    X(read, 16777216, 4, n16mi, 0) \
    X(wrap, 16777216, 4, n16mi, 1)

GA10X_EW(EW_FN)
GA10X_GEMM(GEMM_FN)
GA10X_CHAIN(CHAIN_FN)

typedef struct ga10x_case {
    const char *name;
    const char *tags;
    void (*fn)(void);
    int wrap;
} ga10x_case;

#define EW_ROW(opname, opid, mode, mode_id, n, iters, tag, wrapflag) \
    { "ga10x_" #opname "_" #mode "_" #tag, \
      "iterations: " #iters " [ga10x," #opname "," #mode ",f32,n=" #n "]", \
      ga10x_##opname##_##mode##_##tag, wrapflag },

#define GEMM_ROW(mode, mode_id, m, n, k, iters, tag, wrapflag) \
    { "ga10x_gemm_" #mode "_" #tag, \
      "iterations: " #iters " [ga10x,gemm," #mode ",f32,m=" #m ",n=" #n ",k=" #k "]", \
      ga10x_gemm_##mode##_##tag, wrapflag },

#define CHAIN_ROW(mode, n, iters, tag, wrapflag) \
    { "ga10x_chain_" #mode "_" #tag, \
      "iterations: " #iters " [ga10x,chain," #mode ",f32,n=" #n ",add4+axpy4]", \
      ga10x_chain_##mode##_##tag, wrapflag },

static const ga10x_case ga10x_cases[] = {
    GA10X_EW(EW_ROW)
    GA10X_GEMM(GEMM_ROW)
    GA10X_CHAIN(CHAIN_ROW)
};

static vm_device *find_named(const char *name)
{
    const int count = vm_device_count();

    for (int i = 0; i < count; ++i) {
        vm_device_info info;
        vm_device *dev = vm_device_get(i);
        if (vm_device_info_get(dev, &info) == VM_DEVICE_OK
                && info.name && strcmp(info.name, name) == 0) {
            return dev;
        }
    }
    return NULL;
}

INITIALIZER(ga10x_bench_init)
{
    vm_device_info info;
    int wrap = 0;
    const int ncases = (int)(sizeof ga10x_cases / sizeof ga10x_cases[0]);

    if (vm_nvidia_ga10x_register() != VM_DEVICE_OK) {
        return;
    }
    ga10x_dev = find_named("nvidia-ga10x");
    if (!ga10x_dev) {
        return;
    }
    if (vm_device_info_get(ga10x_dev, &info) == VM_DEVICE_OK
            && (info.caps & VM_DEVICE_CAP_HOST_MEMORY) != 0) {
        wrap = 1;
    }
    for (int i = 0; i < ncases; ++i) {
        struct benchmark_node *node;
        if (ga10x_cases[i].wrap && !wrap) {
            continue;
        }
        if (ga10x_node_count >= GA10X_BENCH_MAX) {
            abort();
        }
        node = &ga10x_nodes[ga10x_node_count++];
        node->name = ga10x_cases[i].name;
        node->tags = ga10x_cases[i].tags;
        node->func = ga10x_cases[i].fn;
        node->next = benchmark_head;
        benchmark_head = node;
    }
}

#undef CHAIN_ROW
#undef GEMM_ROW
#undef EW_ROW
#undef GA10X_CHAIN
#undef GA10X_GEMM
#undef GA10X_EW
#undef CHAIN_FN
#undef GEMM_FN
#undef EW_FN

#endif /* VECMAT_HAVE_ABI_32 */
