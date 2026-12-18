# arm/mali-g310

Mali-G310 device module for i.MX 95. OpenCL 3.0. The first GPU whose OpenCL name contains `Mali-G310` is registered as `arm-mali-g310`. Anything else, including a missing ICD, registers nothing. This is a GPU, not an NPU.

```c
int rc = vm_arm_mali_g310_register();
```

`VM_DEVICE_OK` means the device is in the table. A second call with the same module is idempotent.
`VM_DEVICE_ERR_UNSUPPORTED` means there is no Mali-G310, and the test returns without failing.

The module is a `device`. It does not append `VECMAT_MODULE_HOOKS` or a backend register list. Sources are not float objects. They build the static library `vecmat_arm_mali_g310`. When CMake finds OpenCL, the library links the ICD and compiles the kernels. When it does not, the same library still builds and `vm_arm_mali_g310_register` returns `VM_DEVICE_ERR_UNSUPPORTED`. Configure fails if the Vecmat build has no ABI 32. The default Vecmat build does not name this module.

| Field | Value |
|-------|--------|
| kind | `VM_DEVICE_GPU` |
| name | `arm-mali-g310` |
| dtypes | f32 |
| caps | `VM_DEVICE_CAP_ASYNC`. `VM_DEVICE_CAP_HOST_MEMORY` when the device reports unified memory and a `CL_MEM_USE_HOST_PTR` buffer succeeds. |
| memory | that device's global memory |

`vm_buffer_wrap` is NULL unless that mapping works. Destroy releases the OpenCL buffer and does not free the caller pointer.

Ops, f32 only, one in-order queue:

- `array_add`, `array_mul`, and `axpy` are elementwise kernels.
- GEMM is row-major, packed, and not transposed. `k == 0` scales C by `beta` and does not read A or B.

f64 returns unsupported from `vm_device_supports`. Callers use the CPU device. No device fp16 or bf16. Bit 2 of `caps` stays clear.
