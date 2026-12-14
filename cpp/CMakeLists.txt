cmake_minimum_required(VERSION 3.18)
project(salad_trt_demo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(TENSORRT_ROOT "" CACHE PATH "TensorRT install prefix, if TensorRT is not in a system path")
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
find_package(CUDAToolkit REQUIRED)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${TENSORRT_ROOT}/include /usr/include/${CMAKE_LIBRARY_ARCHITECTURE} /usr/local/TensorRT/include)
find_library(NVINFER_LIB nvinfer
  HINTS ${TENSORRT_ROOT}/lib /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} /usr/local/TensorRT/lib)
find_library(NVONNX_LIB nvonnxparser
  HINTS ${TENSORRT_ROOT}/lib /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} /usr/local/TensorRT/lib)
if(NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB OR NOT NVONNX_LIB)
  message(FATAL_ERROR "TensorRT not found: set TENSORRT_ROOT, or TENSORRT_INCLUDE_DIR, NVINFER_LIB and NVONNX_LIB")
endif()

add_executable(salad_trt_demo salad_trt_demo.cpp)
add_executable(onnx_to_engine onnx_to_engine.cpp)
target_include_directories(salad_trt_demo PRIVATE ${TENSORRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_include_directories(onnx_to_engine PRIVATE ${TENSORRT_INCLUDE_DIR})
target_link_libraries(salad_trt_demo PRIVATE ${OpenCV_LIBS} ${NVINFER_LIB} CUDA::cudart)
target_link_libraries(onnx_to_engine PRIVATE ${NVINFER_LIB} ${NVONNX_LIB} CUDA::cudart)
target_compile_options(salad_trt_demo PRIVATE -O3)
target_compile_options(onnx_to_engine PRIVATE -O3)
