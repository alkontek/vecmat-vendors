// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_ARM_MALI_G310_H
#define VECMAT_ARM_MALI_G310_H

/**
 * @file
 * @brief Arm Mali-G310 (i.MX 95) device module.
 *
 * Call `vm_arm_mali_g310_register()` after the Vecmat device API is
 * available. A machine without a Mali-G310, or without an OpenCL ICD,
 * registers nothing and returns `VM_DEVICE_ERR_UNSUPPORTED`.
 */

#include <vecmat.h>

/**
 * @brief Probe for a Mali-G310 and register it.
 *
 * @return `VM_DEVICE_OK` when `arm-mali-g310` is registered (including a
 *         repeat call for the same device). `VM_DEVICE_ERR_UNSUPPORTED`
 *         when no Mali-G310 is present. Other `VM_DEVICE_ERR_*` values
 *         come from `vm_device_register()`.
 */
VEC_API int vm_arm_mali_g310_register(void);

#endif /* VECMAT_ARM_MALI_G310_H */
