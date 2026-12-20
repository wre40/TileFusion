cmake_minimum_required(VERSION 4.5)

project(tileir VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(WIN32)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  add_compile_options(-Wall -Wextra -Werror)
  if(NOT CMAKE_CXX_COMPILER MATCHES "xclang")
    add_compile_options(-stdlib=libc++)
    add_link_options(-stdlib=libc++ -lc++abi)
  endif()
endif()

# Detect target architecture (works for both native builds and cross-compilation)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" TILEIR_PROC)
if(TILEIR_PROC MATCHES "^(x86_64|amd64)$")
  set(TILEIR_ENABLE_CPU_UJIT ON)
else()
  set(TILEIR_ENABLE_CPU_UJIT OFF)
endif()

if(TILEIR_ENABLE_CPU_UJIT)
  include(FetchContent)
  set(ASMJIT_STATIC ON CACHE BOOL "" FORCE)
  set(ASMJIT_NO_FOREIGN ON CACHE BOOL "" FORCE)
  FetchContent_Declare(
    asmjit
    URL https://github.com/asmjit/asmjit/archive/c5e044a02494a0f01c2399940b7cd50e59880d67.tar.gz
  )
  FetchContent_MakeAvailable(asmjit)
endif()

# Layer 1: core
add_library(tileir_core STATIC)
target_sources(tileir_core PUBLIC FILE_SET CXX_MODULES FILES
  core/types.cppm core/diagnostic.cppm core/target.cppm core/core.cppm
)

# Layer 2: ir & kernel ops
add_library(tileir_ir STATIC
  ir/builder.cpp ir/def_use.cpp ir/verifier.cpp ir/printer.cpp ir/parser.cpp
)
target_sources(tileir_ir PUBLIC FILE_SET CXX_MODULES FILES
  ir/op.cppm ir/kernel_ir.cppm ir/builder.cppm ir/expr.cppm ir/stride_analysis.cppm
  ops/math.cppm ops/kernels.cppm
  ir/def_use.cppm ir/verifier.cppm ir/printer.cppm ir/parser.cppm ir/ir.cppm
)
target_link_libraries(tileir_ir PUBLIC tileir_core)

# Layer 3: pass
add_library(tileir_pass STATIC
  pass/pass.cpp pass/dce.cpp pass/simplify.cpp pass/bounds_elim.cpp pass/liveness.cpp
  pass/flow_trace.cpp pass/cost_model.cpp pass/cost_model_gpu.cpp pass/cost_model_cpu.cpp
)
target_sources(tileir_pass
  PUBLIC FILE_SET CXX_MODULES FILES pass/cost_model.cppm pass/pass.cppm
  PRIVATE FILE_SET pass_internal TYPE CXX_MODULES FILES pass/cost_model_internal.cppm
)
target_link_libraries(tileir_pass PUBLIC tileir_ir)

# Layer 4: graph & NN ops
add_library(tileir_graph STATIC
  graph/graph.cpp graph/fusion.cpp graph/fusion_common.cpp graph/fusion_clone.cpp graph/fusion_inline.cpp graph/fusion_grid.cpp graph/fusion_loop_fuse.cpp graph/fusion_online_reduce.cpp graph/scheduler.cpp graph/memory_plan.cpp
  graph/lowering.cpp ops/nn.cpp ops/nn_norm.cpp ops/nn_transformer.cpp ops/nn_index.cpp
)
target_sources(tileir_graph
  PUBLIC FILE_SET CXX_MODULES FILES
    graph/graph.cppm graph/fusion.cppm graph/scheduler.cppm graph/memory_plan.cppm
    graph/lowering.cppm graph/graph_all.cppm ops/nn.cppm ops/ops.cppm
  PRIVATE FILE_SET nn_helpers TYPE CXX_MODULES FILES
    graph/fusion_internal.cppm
    ops/nn_helpers.cppm
)
target_link_libraries(tileir_graph PUBLIC tileir_pass)

# Layer 4b: autograd
add_library(tileir_autograd STATIC autograd/tape.cpp autograd/rules.cpp autograd/rules_nn.cpp)
target_sources(tileir_autograd PUBLIC FILE_SET CXX_MODULES FILES autograd/autograd.cppm)
target_link_libraries(tileir_autograd PUBLIC tileir_graph)

# Layer 5: runtime
add_library(tileir_runtime STATIC runtime/thread_pool.cpp runtime/runtime.cpp)
target_sources(tileir_runtime PUBLIC FILE_SET CXX_MODULES FILES
  runtime/backend.cppm runtime/thread_pool.cppm runtime/runtime.cppm
)
target_link_libraries(tileir_runtime PUBLIC tileir_autograd)

# Layer 6a: ref_interp backend (pure C++23, all platforms)
add_library(tileir_backend_ref_interp STATIC backends/ref_interp/ref_interp.cpp)
target_sources(tileir_backend_ref_interp PUBLIC FILE_SET CXX_MODULES FILES
  backends/ref_interp/ref_interp.cppm
)
target_link_libraries(tileir_backend_ref_interp PUBLIC tileir_runtime)

# Layer 6b: cpu_ujit backend (x86_64 JIT via asmjit::ujit, clean stub on non-x86_64)
if(TILEIR_ENABLE_CPU_UJIT)
  add_library(tileir_backend_cpu_ujit STATIC
    backends/cpu_ujit/compiler.cpp
    backends/cpu_ujit/mem.cpp
    backends/cpu_ujit/reg_ops.cpp
    backends/cpu_ujit/region_emit.cpp
    backends/cpu_ujit/grid_interchange.cpp
    backends/cpu_ujit/map_loop.cpp
    backends/cpu_ujit/for_opt.cpp
    backends/cpu_ujit/for_opt_outer.cpp
    backends/cpu_ujit/for_opt_striped.cpp
    backends/cpu_ujit/tile_fuse.cpp
    backends/cpu_ujit/tile_fuse_plan.cpp
    backends/cpu_ujit/tile_fuse_mem.cpp
    backends/cpu_ujit/tile_mem.cpp
    backends/cpu_ujit/tile_elem.cpp
    backends/cpu_ujit/tile_pack.cpp
    backends/cpu_ujit/tile_dot.cpp
    backends/cpu_ujit/tile_reduce.cpp
  )
  target_sources(tileir_backend_cpu_ujit
    PUBLIC FILE_SET CXX_MODULES FILES backends/cpu_ujit/cpu_ujit.cppm
    PRIVATE FILE_SET internal_modules TYPE CXX_MODULES FILES
      backends/cpu_ujit/internal.cppm
      backends/cpu_ujit/for_opt_internal.cppm
      backends/cpu_ujit/tile_fuse_internal.cppm
  )
  target_link_libraries(tileir_backend_cpu_ujit PUBLIC tileir_runtime PRIVATE asmjit::asmjit)
  if(UNIX AND NOT APPLE)
    target_link_libraries(tileir_backend_cpu_ujit PRIVATE rt pthread)
  endif()
else()
  add_library(tileir_backend_cpu_ujit STATIC backends/cpu_ujit/stub.cpp)
  target_sources(tileir_backend_cpu_ujit PUBLIC FILE_SET CXX_MODULES FILES
    backends/cpu_ujit/cpu_ujit.cppm
  )
  target_link_libraries(tileir_backend_cpu_ujit PUBLIC tileir_runtime)
endif()

# Layer 6c: cuda_ptx backend (zero compile-time CUDA SDK dependency; dynamic nvcuda/libcuda)
add_library(tileir_backend_cuda_ptx STATIC
  backends/cuda_ptx/cuda_driver.cpp
  backends/cuda_ptx/gpu_ir.cpp
  backends/cuda_ptx/gpu_clone.cpp
  backends/cuda_ptx/lower_to_gpu.cpp
  backends/cuda_ptx/layout_assign.cpp
  backends/cuda_ptx/software_pipeline.cpp
  backends/cuda_ptx/loop_peel.cpp
  backends/cuda_ptx/loop_unroll.cpp
  backends/cuda_ptx/smem_alloc.cpp
  backends/cuda_ptx/gpu_simplify.cpp
  backends/cuda_ptx/gpu_vectorize.cpp
  backends/cuda_ptx/ptx_emitter.cpp
  backends/cuda_ptx/ptx_tile_io.cpp
  backends/cuda_ptx/ptx_coop.cpp
  backends/cuda_ptx/ptx_mem.cpp
  backends/cuda_ptx/ptx_mma_frag.cpp
  backends/cuda_ptx/ptx_mma.cpp
  backends/cuda_ptx/ptx_ops.cpp
  backends/cuda_ptx/gpu_backend.cpp
)
target_sources(tileir_backend_cuda_ptx PUBLIC FILE_SET CXX_MODULES FILES
  backends/cuda_ptx/gpu_arch.cppm
  backends/cuda_ptx/cuda_driver.cppm
  backends/cuda_ptx/gpu_layout.cppm
  backends/cuda_ptx/gpu_ir.cppm
  backends/cuda_ptx/ptx_emitter.cppm
  backends/cuda_ptx/cuda_ptx.cppm
)
target_link_libraries(tileir_backend_cuda_ptx PUBLIC tileir_runtime)
if(UNIX AND NOT APPLE)
  target_link_libraries(tileir_backend_cuda_ptx PRIVATE dl)
endif()

# Umbrella + C ABI shared library
add_library(tileir STATIC)
target_sources(tileir PUBLIC FILE_SET CXX_MODULES FILES tileir.cppm)
target_link_libraries(tileir PUBLIC
  tileir_backend_ref_interp tileir_backend_cpu_ujit tileir_backend_cuda_ptx
)

add_library(tileir_shared SHARED
  c_api/c_api_graph.cpp c_api/c_api_ir.cpp c_api/c_api_autograd.cpp
)
target_sources(tileir_shared PRIVATE FILE_SET c_api_internal TYPE CXX_MODULES FILES
  c_api/c_api_internal.cppm
)
set_target_properties(tileir_shared PROPERTIES OUTPUT_NAME tileir)
target_link_libraries(tileir_shared PRIVATE tileir)

# Layered unit & integration tests
enable_testing()
foreach(t test_ir_core test_passes test_backends test_e2e test_cuda_ptx test_cuda_fuzz)
  add_executable(${t} tests/${t}.cpp)
  target_link_libraries(${t} PRIVATE tileir)
  add_test(NAME ${t} COMMAND ${t})
endforeach()
