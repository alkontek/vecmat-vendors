// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_BROADCOM_VIDEOCORE_H
#define VECMAT_BROADCOM_VIDEOCORE_H

/**
 * @file
 * @brief Broadcom VideoCore VII (Raspberry Pi 5) device module.
 *
 * Call `vm_broadcom_videocore_register()` after the Vecmat device API is
 * available. A machine without a VideoCore VII, or without an OpenCL ICD,
 * registers nothing and returns `VM_DEVICE_ERR_UNSUPPORTED`.
 */

#include <vecmat.h>

/**
 * @brief Probe for a VideoCore VII and register it.
 *
 * @return `VM_DEVICE_OK` when `broadcom-videocore` is registered (including
 *         a repeat call for the same device). `VM_DEVICE_ERR_UNSUPPORTED`
 *         when no VideoCore VII is present. Other `VM_DEVICE_ERR_*` values
 *         come from `vm_device_register()`.
 */
VEC_API int vm_broadcom_videocore_register(void);

#endif /* VECMAT_BROADCOM_VIDEOCORE_H */
