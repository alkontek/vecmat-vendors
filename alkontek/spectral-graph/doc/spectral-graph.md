# Spectral graph

Feature module for [Vecmat](https://github.com/alkavan/vecmat). Loaded as
`alkontek/spectral-graph`.

Bitset primitives and combinatorial unrank. The dense Laplacian builder turns
row bitsets into a dense matrix the in-tree spectral kernels can use.

`vm_bitset_popcount` uses AVX-512 VPOPCNTDQ (`vpopcntq`, eight 64-bit words
at a time) when `vm_cpu_has_x86_ext(VM_CPU_X86_AVX512VPOPCNTDQ)` is set. The
scalar Kernighan loop remains the fallback. That extension bit lives in
Vecmat's x86 extension word, not the primary `vm_cpu_features_t` mask.

```bash
cmake -S vecmat -B build \
  -DVECMAT_MODULES="alkontek/spectral-graph" \
  -DVECMAT_MODULES_PATH=../vecmat-vendors
```
