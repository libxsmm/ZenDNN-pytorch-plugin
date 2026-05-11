#******************************************************************************
# Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
# All rights reserved.
#******************************************************************************

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
project(zentorch)
include(FetchContent)

# set cmake folder as a place to search for .cmake files
set(CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake/modules)

get_filename_component(PLUGIN_PARENT_DIR ${CMAKE_CURRENT_SOURCE_DIR} DIRECTORY)

set(ZENDNN_PARENT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")

file(MAKE_DIRECTORY ${ZENDNN_PARENT_DIR})

set(ZENDNNL_FWK_INJECTED_AMDBLIS OFF CACHE BOOL "framework injected amdblis")
set(ZENDNNL_AMDBLIS_FWK_INJECTED OFF CACHE BOOL "framework amdblis-injected")
include(zendnnl)
include(ZenDnnlFwkIntegrate)

find_package(Torch REQUIRED)

# build mha kernel
find_package(CPUkernels REQUIRED)

set(COMPILER_NAME "${CMAKE_CXX_COMPILER_ID}")
set(COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION}")

configure_file ("${CMAKE_CURRENT_SOURCE_DIR}/src/cpu/cpp/Config.hpp.in"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu/cpp/Config.hpp")

#TODO: Restructure this block to remove warnings
file(GLOB ZENTORCH_CPP_SOURCES "${CMAKE_SOURCE_DIR}/src/cpu/cpp/*.cpp")
set(ZENTORCH_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/src/cpu/cpp/")
list(REMOVE_ITEM ZENTORCH_CPP_SOURCES "${CMAKE_SOURCE_DIR}/src/cpu/cpp/Bindings.cpp")

# ----------------------------------------------------------------------------
# SFC-CA GEMM backend (LIBXSMM-based, opt-in via ZENTORCH_FORCE_BACKEND=sfc_ca)
# ----------------------------------------------------------------------------
file(GLOB SFC_CA_CPP_SOURCES "${CMAKE_SOURCE_DIR}/src/cpu/cpp/sfc_ca/*.cpp")
file(GLOB SFC_CA_C_SOURCES   "${CMAKE_SOURCE_DIR}/src/cpu/cpp/sfc_ca/sfc_models/*.c")
list(APPEND ZENTORCH_CPP_SOURCES ${SFC_CA_CPP_SOURCES} ${SFC_CA_C_SOURCES})
set(SFC_CA_INCLUDE_DIR
    "${CMAKE_SOURCE_DIR}/src/cpu/cpp/sfc_ca/"
    "${CMAKE_SOURCE_DIR}/src/cpu/cpp/sfc_ca/sfc_models/"
)
# libxsmm headers are vendored under ZenDNNL's deps/.
set(SFC_CA_LIBXSMM_INC "${ZENDNNL_INSTALL_PREFIX}/deps/libxsmm/include")

add_library(zentorch SHARED ${ZENTORCH_CPP_SOURCES})

target_compile_options(zentorch
    PUBLIC
    -ffile-prefix-map=${CMAKE_SOURCE_DIR}/=
    PRIVATE
    -mavx512f
    -mavx512bw
    -mavx512vl
    -mamx-tile
    -mamx-bf16
    -mamx-int8
)
# Enable real kNN/roofline predictors (otherwise stub returns K_layers=K).
# Required by sfc_ca/LibxsmmGemmDispatch.hpp.
target_compile_definitions(zentorch PRIVATE ZENTORCH_HAS_SFC_MODELS)
# OpenMP is required by the SFC-CA dispatcher (parallel block scheduling).
find_package(OpenMP REQUIRED)
target_link_libraries(zentorch PUBLIC OpenMP::OpenMP_CXX)

add_dependencies(CPUkernels zendnnl::zendnnl_archive)
add_dependencies(zentorch CPUkernels zendnnl::zendnnl_archive)


# Enable C++17
target_compile_features(zentorch PUBLIC cxx_std_17)

set_target_properties(zentorch PROPERTIES
                      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/lib/)

target_include_directories(zentorch PUBLIC
                            ${ZENTORCH_INCLUDE_DIR}
                            ${MHA_INCLUDE_DIR}
                            ${TORCH_INCLUDE_DIRS}
                            ${ZENDNNL_LIBRARY_INC_DIR}
                            ${SFC_CA_INCLUDE_DIR}
                            ${SFC_CA_LIBXSMM_INC}
)

target_link_libraries(zentorch PUBLIC 
                        ${MHA_LIBRARIES} 
                        ${TORCH_LIBRARIES}
                        zendnnl::zendnnl_archive
)

message(STATUS "zentorch PROJECT_NAME, ${PROJECT_NAME}")
add_custom_command(
    TARGET zentorch  POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_BINARY_DIR}/lib/libzentorch.so
            ${CMAKE_SOURCE_DIR}/${INSTALL_LIB_DIR}/${PROJECT_NAME}/)

# Set default build type
if(NOT CMAKE_BUILD_TYPE)
    message(STATUS "Build type not set - defaulting to Release")
    set(CMAKE_BUILD_TYPE "Release")
endif()
