cmake_minimum_required(VERSION 3.10)
project(SimpleMNNTest LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ─── MNN build options ──────────────────────────────────────────────
# Build MNN as a shared library and enable OpenCL backend.
set(MNN_OPENCL ON  CACHE BOOL "Enable OpenCL backend"    FORCE)
set(MNN_BUILD_SHARED_LIBS ON CACHE BOOL "Build MNN as .so" FORCE)
set(MNN_SEP_BUILD OFF CACHE BOOL "Single library output"   FORCE)
set(MNN_BUILD_TOOLS OFF CACHE BOOL "Skip MNN CLI tools"    FORCE)
set(MNN_BUILD_DEMO  OFF CACHE BOOL "Skip MNN demos"        FORCE)
set(MNN_BUILD_TEST  OFF CACHE BOOL "Skip MNN unit tests"   FORCE)
set(MNN_BUILD_BENCHMARK OFF CACHE BOOL "Skip benchmarks"   FORCE)
set(MNN_BUILD_QUANTOOLS OFF CACHE BOOL "Skip quant tools"  FORCE)
set(MNN_BUILD_CONVERTER OFF CACHE BOOL "Skip converter"    FORCE)

# Add the MNN submodule (built from source alongside this project).
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/third_party/MNN MNN_build)

# ─── Third-party ENN library ────────────────────────────────────────
# Expect ENN_LIB_DIR to point at the directory containing libENN.so
# and ENN_INCLUDE_DIR to point at the ENN header directory.
# Both can be overridden from the command line.
set(ENN_LIB_DIR     "${CMAKE_CURRENT_SOURCE_DIR}/third_party/enn/lib"
    CACHE PATH "Directory containing libENN.so")
set(ENN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/enn/include"
    CACHE PATH "Directory containing ENN headers")

# Import the pre-compiled ENN shared library.
add_library(enn SHARED IMPORTED)
set_target_properties(enn PROPERTIES
    IMPORTED_LOCATION "${ENN_LIB_DIR}/libENN.so"
)

# ─── Application executable ─────────────────────────────────────────
add_executable(simple_mnn_test
    MNNInference.cpp
)

target_include_directories(simple_mnn_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/MNN/include
    ${ENN_INCLUDE_DIR}
)

target_link_libraries(simple_mnn_test PRIVATE
    MNN
    enn
)

# Strip the binary in Release mode for a smaller push to device.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_custom_command(TARGET simple_mnn_test POST_BUILD
        COMMAND ${CMAKE_STRIP} $<TARGET_FILE:simple_mnn_test>
        COMMENT "Stripping release binary"
    )
endif()
