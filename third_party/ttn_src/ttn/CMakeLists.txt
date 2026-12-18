cmake_minimum_required(VERSION 3.28)
set(CMAKE_CXX_MODULE_STD OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
project(ttn C CXX)

# Triton 3.9.0 TTIR -> NVPTX as one shared library with a C API. Builds only the
# Triton/MLIR/LLVM objects this library references; no Python, Proton, AMD or tools.
set(TRITON_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src/triton" CACHE PATH "Triton v3.9.0 source")
set(TRITON_CODEGEN_BACKENDS nvidia CACHE STRING "" FORCE)
foreach(option IN ITEMS TRITON_BUILD_PYTHON_MODULE TRITON_BUILD_PROTON
               TRITON_BUILD_NVIDIA_GSAN_RUNTIME TRITON_BUILD_UT TRITON_BUILD_WITH_CCACHE)
  set(${option} OFF CACHE BOOL "" FORCE)
endforeach()

find_package(MLIR REQUIRED CONFIG)
add_subdirectory("${TRITON_SOURCE_DIR}" triton EXCLUDE_FROM_ALL)

# Proton's dialect is always configured by Triton but plain TTIR never uses it.
get_property(triton_libs GLOBAL PROPERTY TRITON_LIBS)
list(FILTER triton_libs EXCLUDE REGEX "Proton")

# Override hot Triton compiler engine targets to /O2 (-O2 on non-MSVC) while cold dialect/IR code stays -Oz.
foreach(_hot_triton IN ITEMS TritonGPUTransforms TritonAnalysis TritonGPUToLLVM TritonNVIDIAGPUToLLVM)
  if(TARGET ${_hot_triton})
    target_compile_options(${_hot_triton} PRIVATE $<IF:$<BOOL:${MSVC}>,/O2,-O2>)
  endif()
endforeach()

add_library(ttn SHARED src/ttn.cpp)
set_target_properties(ttn PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_definitions(ttn PRIVATE TTN_BUILDING __STDC_FORMAT_MACROS)
target_include_directories(ttn
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${TRITON_SOURCE_DIR}"
    "${TRITON_SOURCE_DIR}/include"
    "${triton_BINARY_DIR}/include"
    "${TRITON_SOURCE_DIR}/third_party"
    "${triton_BINARY_DIR}/third_party"
    "${TRITON_SOURCE_DIR}/third_party/nvidia"
    "${TRITON_SOURCE_DIR}/third_party/nvidia/include"
    "${triton_BINARY_DIR}/third_party/nvidia/include")
target_include_directories(ttn SYSTEM PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
target_link_libraries(ttn PRIVATE
  ${triton_libs}
  MLIRParser
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
  MLIRLLVMDialect
  MLIRNVVMDialect
  MLIRGPUDialect
  MLIRControlFlowToLLVM
  MLIRSCFToControlFlow
  MLIRSCFTransforms
  MLIRSCFUtils
  MLIRMathToLLVM
  MLIRIndexToLLVM
  MLIRUBToLLVM
  MLIRNVVMToLLVM
  MLIRGPUToNVVMTransforms
  MLIRTargetLLVMIRExport
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRNVVMToLLVMIRTranslation
  LLVMAnalysis
  LLVMAggressiveInstCombine
  LLVMBitReader
  LLVMCore
  LLVMInstCombine
  LLVMLinker
  LLVMScalarOpts
  LLVMSupport
  LLVMTransformUtils
  LLVMVectorize
  LLVMipo
  LLVMNVPTXCodeGen
  LLVMNVPTXDesc
  LLVMNVPTXInfo)

# Verification helper, built only on request: cmake --build ... --target ttn_check
add_executable(ttn_check EXCLUDE_FROM_ALL tests/ttn_check.c)
target_link_libraries(ttn_check PRIVATE ttn)

install(TARGETS ttn RUNTIME DESTINATION bin ARCHIVE DESTINATION lib LIBRARY DESTINATION lib)
install(FILES include/ttn.h DESTINATION include)
if(EXISTS "${TRITON_SOURCE_DIR}/third_party/nvidia/backend/lib/libdevice.10.bc")
  install(FILES "${TRITON_SOURCE_DIR}/third_party/nvidia/backend/lib/libdevice.10.bc" DESTINATION share)
endif()
