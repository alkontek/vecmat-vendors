# nvidia/ga10x

GeForce 30xx and Jetson Orin device module. Compute capability 8.6 (GA102, GA104, GA106, GA107) and 8.7 (Orin). The first matching CUDA device is registered as `nvidia-ga10x`. Anything else, including a missing driver, registers nothing.

```c
int rc = vm_nvidia_ga10x_register();
```

`VM_DEVICE_OK` means the device is in the table. A second call with the same module is idempotent.
`VM_DEVICE_ERR_UNSUPPORTED` means there is no 8.6 or 8.7 GPU, and the test returns without failing.

The module is a `device`, so `-DVECMAT_MODULES=nvidia/ga10x` is a legal loader entry. It does not append `VECMAT_MODULE_HOOKS` or a backend register list. CUDA sources are not float objects. They build the static library `vecmat_nvidia_ga10x` for `sm_86` and `sm_87`. When CMake finds the CUDA toolkit, the library links `cudart` and compiles the kernels. When it does not, the same library still builds and `vm_nvidia_ga10x_register` returns `VM_DEVICE_ERR_UNSUPPORTED`. Configure fails if the Vecmat build has no ABI 32. The default Vecmat build does not name this module.

| Field | Value |
|-------|--------|
| kind | `VM_DEVICE_GPU` |
| name | `nvidia-ga10x` |
| dtypes | f32 |
| caps | `VM_DEVICE_CAP_ASYNC`. An integrated 8.7 device whose host mapping works also sets `VM_DEVICE_CAP_HOST_MEMORY`. |
| memory | that device's global memory |

`vm_buffer_wrap` stays unsupported on discrete 8.6 (`buffer_wrap` is NULL). On 8.7 it is offered only after `cudaHostRegister` maps a page of caller memory. The native handle is the device pointer from `cudaHostGetDevicePointer`. Destroy unregisters the host pointer and does not free it.

`vm_queue_write` and `vm_queue_read` copy through pinned staging. `cudaMemcpyAsync` sees that pinned pointer, not the caller pointer, so the device transfer is not a synchronous pageable copy. The slabs are allocated while the queue stream is idle and then reused until the queue is destroyed. `cudaMallocHost` is not called again while a copy or kernel is still queued: that alloc synchronizes the legacy default stream and does not return. The caller pointer stays valid until `vm_queue_finish`. A read is copied into the caller pointer after the stream syncs. The public device calls are unchanged.

Ops, f32 only:

- `array_add`, `array_mul`, and `axpy` are elementwise kernels on the queue's stream.
- GEMM is row-major, packed, and not transposed. The body is a 16×16×8 WMMA TF32 kernel on the queue's stream. f32 inputs are rounded to TF32 inside the product, so the result is not bit-exact with `vm_gemm32`. `k == 0` scales C by `beta` and does not read A or B. Edges that are not a multiple of the tile are zero-padded.

f64 returns unsupported from `vm_device_supports`. Callers use the CPU device.

`test/bench_ga10x.c` is the same f32 matrix as the core CPU device bench: `array_add`, `array_mul`, and `axpy` at n = 32, 128, 1024, 65536, 1048576, 16777216; GEMM at square 16, 17, 64, 256, 1024 and skinny 64×1024×64; a chain of four adds and four axpys, then one read. Each size has an end-to-end column (write, op, read, finish) and a resident column (op and finish). Wrap columns are registered only when the device sets `VM_DEVICE_CAP_HOST_MEMORY`. No rows are registered when the probe fails, so a machine without the card does not print a timing.

f64, fp16, bf16, and TF32 as device dtypes stay out, as do Ada, Hopper, Blackwell, and GA100. Xeon AMX stays a CPU feature. `vm_device_ops` and the public device calls are unchanged.
