# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Arm Mali-G310 device. Loaded as arm/mali-g310.
# Its own library: not a float object, and not a CPU backend.
# Does not append VECMAT_MODULE_HOOKS or a register list.
# The test calls vm_arm_mali_g310_register() itself.
# Without OpenCL the library still builds and the probe registers nothing.

set(VECMAT_MODULE_KIND device)

set(_g310 "${CMAKE_CURRENT_LIST_DIR}")

if(NOT VECMAT_BUILD_ABI_32)
    message(FATAL_ERROR "arm/mali-g310 needs VECMAT_FLOAT_ABI=32 or BOTH")
endif()

find_package(OpenCL QUIET)

add_library(vecmat_arm_mali_g310 STATIC
        ${_g310}/src/register.c
        ${_g310}/src/mali_g310.c)
target_include_directories(vecmat_arm_mali_g310 PRIVATE
        ${_g310}/include
        ${CMAKE_SOURCE_DIR}/include)
set_target_properties(vecmat_arm_mali_g310 PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
if(OpenCL_FOUND)
    message(STATUS "arm/mali-g310: OpenCL ${OpenCL_VERSION_STRING}")
    target_compile_definitions(vecmat_arm_mali_g310 PRIVATE VECMAT_MALI_G310_OPENCL)
    target_link_libraries(vecmat_arm_mali_g310 PUBLIC OpenCL::OpenCL)
else()
    message(STATUS "arm/mali-g310: OpenCL not found; register returns unsupported")
endif()

function(vecmat_module_arm_mali_g310_tests)
    if(NOT TARGET vecmat_tests)
        return()
    endif()
    target_include_directories(vecmat_tests PRIVATE
            ${_g310}/include ${CMAKE_SOURCE_DIR}/test)
    if(MSVC)
        target_link_libraries(vecmat_tests PRIVATE vecmat_arm_mali_g310 vecmat_static)
    else()
        # vm_device_register lives in vecmat_static. Rescan so this archive can see it.
        target_link_libraries(vecmat_tests PRIVATE
                "-Wl,--start-group" vecmat_arm_mali_g310 vecmat_static "-Wl,--end-group")
    endif()
endfunction()

list(APPEND VECMAT_MODULE_TEST_HOOKS vecmat_module_arm_mali_g310_tests)
list(APPEND VECMAT_MODULE_TEST_SOURCES ${_g310}/test/test_mali_g310.c)
