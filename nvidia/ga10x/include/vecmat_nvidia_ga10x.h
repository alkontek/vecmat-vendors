// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_NVIDIA_GA10X_H
#define VECMAT_NVIDIA_GA10X_H

/**
 * @file
 * @brief NVIDIA GA10x device module (compute capability 8.6 and 8.7).
 *
 * GeForce 30xx is 8.6. Jetson Orin is 8.7. Call
 * `vm_nvidia_ga10x_register()` after the Vecmat device API is available.
 * A machine without one of those parts, or without the CUDA toolkit,
 * registers nothing and returns `VM_DEVICE_ERR_UNSUPPORTED`.
 */

#include <vecmat.h>

/**
 * @brief Probe for a compute-capability 8.6 or 8.7 GPU and register it.
 *
 * @return `VM_DEVICE_OK` when `nvidia-ga10x` is registered (including a
 *         repeat call for the same device). `VM_DEVICE_ERR_UNSUPPORTED`
 *         when no GA10x or Orin part is present. Other `VM_DEVICE_ERR_*`
 *         values come from `vm_device_register()`.
 */
VEC_API int vm_nvidia_ga10x_register(void);

#endif /* VECMAT_NVIDIA_GA10X_H */
