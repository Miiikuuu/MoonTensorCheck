# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(mtc_trt LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)
find_package(nlohmann_json 3.9 REQUIRED)
find_path(TRT_INCLUDE NvInfer.h HINTS ENV MTC_TRT_INCLUDE REQUIRED)
find_library(TRT_LIBRARY NAMES nvinfer libnvinfer.so.10 HINTS ENV MTC_TRT_LIB REQUIRED)
find_library(ONNX_PARSER NAMES nvonnxparser libnvonnxparser.so.10 HINTS ENV MTC_TRT_LIB REQUIRED)
find_library(TRT_PLUGINS NAMES nvinfer_plugin libnvinfer_plugin.so.10 HINTS ENV MTC_TRT_LIB REQUIRED)

add_library(mtc_trt SHARED module.cpp buffer.cpp builder.cpp calibration.cpp runtime.cpp)
set_target_properties(mtc_trt PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_compile_features(mtc_trt PRIVATE cxx_std_17)
target_compile_options(mtc_trt PRIVATE -Wall -Wextra -Werror -Wno-deprecated-declarations)
target_include_directories(mtc_trt SYSTEM PRIVATE ${TRT_INCLUDE})
target_link_libraries(mtc_trt PRIVATE ${TRT_LIBRARY} ${ONNX_PARSER} ${TRT_PLUGINS}
                      CUDA::cudart nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
