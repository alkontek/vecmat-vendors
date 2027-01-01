# Signed int8 GEMM

Feature module for [Vecmat](https://github.com/alkavan/vecmat) `0.6.x-dev`.
Loaded as `intel/vnni`. It does not register a backend or a width,
it does not add a `vm_dtype`, and it does not enter `vm_gemm_ukernel`.

`vm_i8_gemm` multiplies signed int8 activations by signed int8 weights.
Each K-block of an output row has one activation scale. Each K-block of
an output column has one weight scale. Integer products accumulate in
int32 inside the block. The two scales apply after that integer dot.
This is not `vm_int8_gemm`: that name keeps float activations.

`VECMAT_SYMBOL` pastes the `32` or `64` suffix. There is no core alias.

Row-major panels:

- `A` is `M` by `K` int8 (`lda >= K`)
- `B` is `K` by `N` int8 (`ldb >= N`)
- `a_scales` is `M` by `ceil(K / block)` (`ldsa >= ceil(K / block)`)
- `b_scales` is `ceil(K / block)` by `N` (`ldsb >= N`)
- `C` is `M` by `N` (`ldc >= N`)

```
acc = 0
for each block b covering k in [b * block, min(K, (b + 1) * block)):
    dot = sum_k (int32)A[i, k] * (int32)B[k, j]
    acc += (vm_float_t)dot * a_scales[i, b] * b_scales[b, j]
C[i, j] = alpha * acc + beta * C[i, j]
```

`beta == 0` does not read `C`. The scalar reference is `src/ref.c`.
On x86-64, `src/ref.c` keeps the public entry and the scalar fallback.
When AVX-512F, AVX-512BW, and AVX-512 VNNI are present it uses
`src/vnni.c` (16 f32 columns or 8 f64 columns). AVX-512 VBMI is unused.

```bash
cmake -S vecmat -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVECMAT_MODULES="intel/vnni" \
  -DVECMAT_MODULES_PATH=../vecmat-vendors \
  -DVECMAT_BUILD_TESTS=ON \
  -DVECMAT_INSTALL=OFF
cmake --build build --parallel --target vecmat_tests
./build/test/vecmat_tests
```

Point `vecmat` at `0.6.x-dev`. The VNNI probe lives in that branch's
x86 extension word.
