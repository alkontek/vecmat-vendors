# Block-scale int8 GEMM

Feature module for [Vecmat](https://github.com/alkavan/vecmat) `0.5.x`.
Loaded as `alkontek/int8-gemm`. It does not register a backend or a width,
it does not add a `vm_dtype`, and it does not enter `vm_gemm_ukernel`.

`vm_int8_gemm` is weight-only. Activations stay `vm_float_t`. Weights are
symmetric int8. Each K-block of an output column has one scale, and that
scale is multiplied into the weight before it accumulates with the
activation. int4 is a later slice and is not in this module.

`VECMAT_SYMBOL` pastes the `32` or `64` suffix. There is no core alias.

Row-major panels:

- `A` is `M` by `K` (`lda >= K`)
- `B` is `K` by `N` int8 (`ldb >= N`)
- `scales` has `ceil(K / block)` rows and `N` columns (`lds >= N`)
- `C` is `M` by `N` (`ldc >= N`)

```
acc += A[i, k] * ((vm_float_t)B[k, j] * scales[(k / block), j])
C[i, j] = alpha * acc + beta * C[i, j]
```

`beta == 0` does not read `C`. The scalar reference is `src/ref.c`.
On AArch64, `src/neon.c` replaces that body. When the CUDA toolkit is
present, `src/ga10x.cu` builds `vecmat_int8_gemm_ga10x` for sm_86 and
sm_87. That library defines the same symbols and is not linked into
libvecmat. It does not register a device.
`nvidia/ga10x` stays TF32 WMMA.

```bash
cmake -S vecmat -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVECMAT_MODULES="alkontek/int8-gemm" \
  -DVECMAT_MODULES_PATH=../vecmat-vendors \
  -DVECMAT_BUILD_TESTS=ON \
  -DVECMAT_INSTALL=OFF
cmake --build build --parallel --target vecmat_tests
./build/test/vecmat_tests
```

Point `vecmat` at `0.5.x-dev`. Link `vecmat_int8_gemm_ga10x` only in a
binary that does not already contain `vm_int8_gemm` from libvecmat.
