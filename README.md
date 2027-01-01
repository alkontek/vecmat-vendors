# Vendors of Vecmat 

Optional modules for [Vecmat](https://github.com/alkavan/vecmat) a simple math linear algebra library in C.

Modules live under `<vendor>/<name>/` and are loaded when their path appears in
`VECMAT_MODULES`. Each module provides a `module.cmake` that sets
`VECMAT_MODULE_KIND` to `backend|width|feature|device`.

## Using the official repository

After cloning vecmat, add this repository as the `vendors/` submodule:

```bash
cd vecmat
git submodule add git@github.com:alkontek/vecmat-vendors.git vendors
git submodule update --init
```

Then configure with the modules you want:

```bash
cmake -S . -B build \
  -DVECMAT_MODULES="arm/fp16;alkontek/int8-gemm;alkontek/transformer"
```

Paths are relative to `vendors/`. You can also keep the repository beside the
tree and pass `-DVECMAT_MODULES_PATH=../vecmat-vendors` instead of using a
submodule.

## Your own vendors repository

Anyone can create a `vendors/` repository. The only requirement is the same
layout: a directory tree of `<vendor>/<name>/module.cmake` (plus the sources the
module lists).

Point vecmat at it the same way:

```bash
# as a submodule
git submodule add git@github.com:you/my-vecmat-vendors.git vendors

# or as an external root
cmake -S . -B build \
  -DVECMAT_MODULES_PATH=/path/to/my-vecmat-vendors \
  -DVECMAT_MODULES="acme/fast-gemm"
```

---

**Official modules currently include:**

- `arm/fp16` — Arm fp16 GEMM override (width)
- `intel/fp16` — Intel fp16 GEMM override (width)
- `intel/vnni` — signed int8 by int8 block-scale GEMM (feature).
  Activations and weights are int8. AVX-512 VNNI on x86-64 when the
  CPU reports it. Not `vm_int8_gemm`.
- `alkontek/md` — cutoff neighbor lists, caller-supplied pair exclusions,
  shifted-force Lennard-Jones and Coulomb pairs, and the kinetic energy of a 
  particle span (feature).
- `alkontek/int8-gemm` — weight-only block-scale int8 GEMM (feature). 
  Activations stay the float width. NEON on AArch64, AVX-512BW or AVX2 on
  x86-64, GA10x when CUDA is present.
- `alkontek/transformer` — fused SwiGLU, Llama half-split RoPE, and square 
  causal grouped-query attention (feature). Scalar f32 and f64.
- `nvidia/ga10x` — GeForce 30xx (compute capability 8.6) and Jetson Orin
  (8.7) f32 device. Tensor-core GEMM. Orin can wrap host memory.
- `arm/mali-g310` — Mali-G310 (i.MX 95) f32 device over OpenCL. Wraps host
  memory when the buffer is host-visible.
- `broadcom/videocore` — Pi 5 VideoCore VII f32 device over OpenCL. Wraps
  host memory when the buffer is host-visible.
