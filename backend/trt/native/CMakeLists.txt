# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(mtc_trt LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)
find_package(nlohmann_json 3.9 REQUIRED)
find_path(TRT_INCLUDE NvInfer.h HINTS ENV MTC_TRT_INCLUDE REQUIRED)
find_library(TRT_LIBRARY NAMES nvinfer libnvinfer.so.10 HINTS ENV MTC_TRT_LIB REQUIRED)
find_library(ONNX_PARSER NAMES nvonnxparser libnvonnxparser.so.10 HINTS ENV MTC_TRT_LIB REQUIRED)
find_library(TRT_PLUGINS NAMES nvinfer_plugin libnvinfer_plugin.so.10 HINTS ENV MTC_TRT_LIB REQUIRED)

add_library(mtc_trt SHARED module.cpp buffer.cpp builder.cpp calibration.cpp
                           network.cpp outputs.cpp io.cpp layout.cpp file_reader.cpp memory.cpp
                           diagnostics.cpp debug_capture.cpp runtime.cpp)
set_target_properties(mtc_trt PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_compile_features(mtc_trt PRIVATE cxx_std_17)
target_compile_options(mtc_trt PRIVATE -Wall -Wextra -Werror -Wno-deprecated-declarations)
target_include_directories(mtc_trt SYSTEM PRIVATE ${TRT_INCLUDE})
target_link_libraries(mtc_trt PRIVATE ${TRT_LIBRARY} ${ONNX_PARSER} ${TRT_PLUGINS}
                      CUDA::cudart nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})

option(MTC_TRT_READER_TESTS "Exercise engine reader callbacks on a CUDA device" OFF)
option(MTC_TRT_TESTS "Check engine reads and TensorRT 10.16 network diagnostics" OFF)
if(MTC_TRT_READER_TESTS OR MTC_TRT_TESTS)
  enable_testing()
  add_executable(test_reader ../../../tests/accelerators/file_reader.cpp file_reader.cpp)
  target_compile_features(test_reader PRIVATE cxx_std_17)
  target_compile_options(test_reader PRIVATE -Wall -Wextra -Werror -Wno-deprecated-declarations)
  target_include_directories(test_reader SYSTEM PRIVATE ${TRT_INCLUDE})
  target_include_directories(test_reader PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(test_reader PRIVATE CUDA::cudart)
  add_test(NAME file_reader COMMAND test_reader)
endif()

if(MTC_TRT_TESTS)
  add_executable(test_attention ../../../tests/accelerators/attention.cpp diagnostics.cpp)
  target_compile_features(test_attention PRIVATE cxx_std_17)
  target_compile_options(test_attention PRIVATE -Wall -Wextra -Werror -Wno-deprecated-declarations)
  target_include_directories(test_attention SYSTEM PRIVATE ${TRT_INCLUDE})
  target_include_directories(test_attention PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(test_attention PRIVATE ${TRT_LIBRARY} CUDA::cudart nlohmann_json::nlohmann_json)
  add_test(NAME attention COMMAND test_attention)
endif()

option(MTC_TRT_PYTHON_PLUGINS "Build the optional Python plugin host" OFF)
if(MTC_TRT_PYTHON_PLUGINS)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  if(NOT pybind11_DIR)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)
  endif()
  # TensorRT 10.16.1 Python callbacks use pybind11 internals version 11.
  find_package(pybind11 3.0.1 EXACT CONFIG REQUIRED)
  pybind11_add_module(_mtc_trt_plugins MODULE NO_EXTRAS python.cpp)
  target_compile_features(_mtc_trt_plugins PRIVATE cxx_std_17)
  target_compile_options(_mtc_trt_plugins PRIVATE -Wall -Wextra -Werror)
  target_link_libraries(_mtc_trt_plugins PRIVATE ${CMAKE_DL_LIBS})
endif()
