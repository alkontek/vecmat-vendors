# SPDX-FileCopyrightText: 2025-2026 Igal Alkon
# SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
# SPDX-License-Identifier: BSD-3-Clause

# Broadcom VideoCore VII device. Loaded as broadcom/videocore.
# Its own library: not a float object, and not a CPU backend.
# Does not append VECMAT_MODULE_HOOKS or a register list.
# The test calls vm_broadcom_videocore_register() itself.
# Without OpenCL the library still builds and the probe registers nothing.

set(VECMAT_MODULE_KIND device)

set(_vc "${CMAKE_CURRENT_LIST_DIR}")

if(NOT VECMAT_BUILD_ABI_32)
    message(FATAL_ERROR "broadcom/videocore needs VECMAT_FLOAT_ABI=32 or BOTH")
endif()

find_package(OpenCL QUIET)

add_library(vecmat_broadcom_videocore STATIC
        ${_vc}/src/register.c
        ${_vc}/src/videocore.c)
target_include_directories(vecmat_broadcom_videocore PRIVATE
        ${_vc}/include
        ${CMAKE_SOURCE_DIR}/include)
set_target_properties(vecmat_broadcom_videocore PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
if(OpenCL_FOUND)
    message(STATUS "broadcom/videocore: OpenCL ${OpenCL_VERSION_STRING}")
    target_compile_definitions(vecmat_broadcom_videocore PRIVATE VECMAT_VIDEOCORE_OPENCL)
    target_link_libraries(vecmat_broadcom_videocore PUBLIC OpenCL::OpenCL)
else()
    message(STATUS "broadcom/videocore: OpenCL not found; register returns unsupported")
endif()

function(vecmat_module_broadcom_videocore_tests)
    if(NOT TARGET vecmat_tests)
        return()
    endif()
    target_include_directories(vecmat_tests PRIVATE
            ${_vc}/include ${CMAKE_SOURCE_DIR}/test)
    if(MSVC)
        target_link_libraries(vecmat_tests PRIVATE vecmat_broadcom_videocore vecmat_static)
    else()
        # vm_device_register lives in vecmat_static. Rescan so this archive can see it.
        target_link_libraries(vecmat_tests PRIVATE
                "-Wl,--start-group" vecmat_broadcom_videocore vecmat_static "-Wl,--end-group")
    endif()
endfunction()

list(APPEND VECMAT_MODULE_TEST_HOOKS vecmat_module_broadcom_videocore_tests)
list(APPEND VECMAT_MODULE_TEST_SOURCES ${_vc}/test/test_videocore.c)
