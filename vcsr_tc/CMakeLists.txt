cmake_minimum_required(VERSION 3.18)
project(vcsr_tc LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED SM_ARCH)
  set(SM_ARCH 90)
endif()

add_library(vcsr_tc STATIC vcsr_tc.cu)
target_include_directories(vcsr_tc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(vcsr_tc PROPERTIES CUDA_ARCHITECTURES "${SM_ARCH}")
target_compile_options(vcsr_tc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
