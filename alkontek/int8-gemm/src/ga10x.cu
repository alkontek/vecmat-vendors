// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * GA10x body of `vm_int8_gemm`. Same contract as the scalar reference.
 * Activations stay the float width, so this is not an int8 tensor-core
 * MMA, and it is not the TF32 WMMA path in nvidia/ga10x. Built as
 * `vecmat_int8_gemm_ga10x` for sm_86 and sm_87 when the CUDA toolkit is present.
 * vecmat core keeps the scalar or NEON symbol; linking both duplicates it.
 */

#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

#if defined(VECMAT_USE_F64) || (defined(VECMAT_ABI_BITS) && (VECMAT_ABI_BITS == 64))
typedef double ga10x_float_t;
#define GA10X_INT8_KERNEL ga10x_int8_gemm_k64
#else
typedef float ga10x_float_t;
#define GA10X_INT8_KERNEL ga10x_int8_gemm_k32
#endif

/**
 * @brief One thread, one output. The block scale is inside the K sum.
 */
__global__ void GA10X_INT8_KERNEL(
    ga10x_float_t *C, const int ldc,
    const ga10x_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const ga10x_float_t *scales, const int lds,
    const int M, const int N, const int K,
    const int k_block, const ga10x_float_t alpha, const ga10x_float_t beta)
{
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    if (row >= M || col >= N) {
        return;
    }

    auto acc = static_cast<ga10x_float_t>(0);
    for (int k = 0; k < K; ++k) {
        const int blk = k / k_block;
        const ga10x_float_t s =
            scales[static_cast<size_t>(blk) * static_cast<size_t>(lds) + static_cast<size_t>(col)];
        const ga10x_float_t w =
            static_cast<ga10x_float_t>(B[static_cast<size_t>(k) * static_cast<size_t>(ldb) + static_cast<size_t>(col)]) * s;
        acc += A[static_cast<size_t>(row) * static_cast<size_t>(lda) + static_cast<size_t>(k)] * w;
    }

    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(ldc) + static_cast<size_t>(col);
    if (beta == static_cast<ga10x_float_t>(0)) {
        C[idx] = alpha * acc;
    } else {
        C[idx] = alpha * acc + beta * C[idx];
    }
}

#if !defined(__CUDA_ARCH__)

extern "C" {

#include <vecmat/feature/int8_gemm.h>

/**
 * @brief Drop device panels allocated for this call.
 */
static void ga10x_free(void *a, void *b, void *c, void *scales)
{
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
    cudaFree(scales);
}

/**
 * @brief Copy `cols` elements of each of `rows` rows. `ld` is the stride.
 */
static cudaError_t ga10x_copy_rows(void *dst, const void *src,
                                   const int rows, const int ld, const int cols,
                                   const size_t e_size, const cudaMemcpyKind kind)
{
    const auto d = static_cast<char *>(dst);
    const auto s = static_cast<const char *>(src);
    const size_t row_bytes = static_cast<size_t>(cols) * e_size;
    const size_t stride = static_cast<size_t>(ld) * e_size;
    for (int r = 0; r < rows; ++r) {
        const cudaError_t err = cudaMemcpy(
            d + static_cast<size_t>(r) * stride, s + static_cast<size_t>(r) * stride,
            row_bytes, kind);
        if (err != cudaSuccess) {
            return err;
        }
    }
    return cudaSuccess;
}

/**
 * @brief -1 reject, 0 empty, 1 beta only, 2 product.
 */
static int int8_gemm_mode(
    const vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha)
{
    if (M < 0 || N < 0 || K < 0 || block <= 0) {
        return -1;
    }

    if (M == 0 || N == 0) {
        return 0;
    }

    if (!C || ldc < N) {
        return -1;
    }

    if (alpha == VM_F(0.0) || K == 0) {
        return 1;
    }

    if (!A || !B || !scales || lda < K || ldb < N || lds < N) {
        return -1;
    }

    return 2;
}

/**
 * @brief Write `beta * C`, or +0 when `beta` is 0.
 */
static void int8_gemm_scale_c(vm_float_t *C, const int ldc,
                              const int M, const int N, const vm_float_t beta)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            const size_t idx = static_cast<size_t>(i) * static_cast<size_t>(ldc) + static_cast<size_t>(j);
            if (beta == VM_F(0.0)) {
                C[idx] = VM_F(0.0);
            } else {
                C[idx] = beta * C[idx];
            }
        }
    }
}

/**
 * @brief GA10x `vm_int8_gemm`. Host panels stay with the caller.
 */
bool vm_int8_gemm(
    vm_float_t *C, const int ldc,
    const vm_float_t *A, const int lda,
    const int8_t *B, const int ldb,
    const vm_float_t *scales, const int lds,
    const int M, const int N, const int K,
    const int block, const vm_float_t alpha, const vm_float_t beta)
{
    const int mode = int8_gemm_mode(C, ldc, A, lda, B, ldb, scales, lds,
                                    M, N, K, block, alpha);
    ga10x_float_t *dA = nullptr;
    int8_t *dB = nullptr;
    ga10x_float_t *dC = nullptr;
    ga10x_float_t *dS = nullptr;
    cudaError_t err = cudaSuccess;
    constexpr size_t vm_float_size = sizeof(vm_float_t);

    if (mode < 0) {
        return false;
    }

    if (mode == 0) {
        return true;
    }

    if (mode == 1) {
        int8_gemm_scale_c(C, ldc, M, N, beta);
        return true;
    }

    static_assert(sizeof(ga10x_float_t) == sizeof(vm_float_t), "GA10x kernel float width");

    if (cudaMalloc(reinterpret_cast<void **>(&dA), static_cast<size_t>(M) * static_cast<size_t>(lda) * vm_float_size) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&dC), static_cast<size_t>(M) * static_cast<size_t>(ldc) * vm_float_size) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&dB), static_cast<size_t>(K) * static_cast<size_t>(ldb) * sizeof(int8_t)) != cudaSuccess) {
        ga10x_free(dA, dB, dC, dS);
        return false;
    }

    {
        const int n_blocks = static_cast<int>((static_cast<size_t>(K) + static_cast<size_t>(block) - 1) / static_cast<size_t>(block));
        if (cudaMalloc(reinterpret_cast<void **>(&dS), static_cast<size_t>(n_blocks) * static_cast<size_t>(lds) * vm_float_size) != cudaSuccess) {
            ga10x_free(dA, dB, dC, dS);
            return false;
        }
        err = ga10x_copy_rows(dS, scales, n_blocks, lds, N, vm_float_size, cudaMemcpyHostToDevice);
    }

    if (err != cudaSuccess) {
        ga10x_free(dA, dB, dC, dS);
        return false;
    }

    err = ga10x_copy_rows(dA, A, M, lda, K, vm_float_size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        ga10x_free(dA, dB, dC, dS);
        return false;
    }

    err = ga10x_copy_rows(dB, B, K, ldb, N, sizeof(int8_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        ga10x_free(dA, dB, dC, dS);
        return false;
    }

    if (beta != VM_F(0.0)) {
        err = ga10x_copy_rows(dC, C, M, ldc, N, vm_float_size, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            ga10x_free(dA, dB, dC, dS);
            return false;
        }
    }

    {
        constexpr dim3 tile(16, 16);
        const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
        GA10X_INT8_KERNEL<<<grid, tile>>>(
            dC, ldc, dA, lda, dB, ldb, dS, lds,
            M, N, K, block, alpha, beta);
    }

    err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaDeviceSynchronize();
    }
    if (err != cudaSuccess) {
        ga10x_free(dA, dB, dC, dS);
        return false;
    }

    err = ga10x_copy_rows(C, dC, M, ldc, N, vm_float_size, cudaMemcpyDeviceToHost);
    ga10x_free(dA, dB, dC, dS);
    if (err != cudaSuccess) {
        return false;
    }
    return true;
}

} /* extern "C" */

#endif /* !__CUDA_ARCH__ */
