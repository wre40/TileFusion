if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64|x64)$")
  message(FATAL_ERROR "TileFusion CPU JIT requires an x86-64 target (SSE2 baseline)")
endif()

set(ASMJIT_STATIC ON)
set(ASMJIT_NO_FOREIGN ON)
set(ASMJIT_TEST OFF)
set(ASMJIT_NO_CUSTOM_FLAGS ON)
if(EXISTS "${PROJECT_SOURCE_DIR}/third_party/asmjit/CMakeLists.txt")
  add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/asmjit" asmjit EXCLUDE_FROM_ALL)
else()
  include(FetchContent)
  FetchContent_Declare(
    asmjit
    URL "https://github.com/asmjit/asmjit/archive/c5e044a02494a0f01c2399940b7cd50e59880d67.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(asmjit)
endif()
set_property(TARGET asmjit PROPERTY CXX_SCAN_FOR_MODULES OFF)

target_sources(tilefusion_host PRIVATE
  hardware_probe.cpp
  thread_pool.cpp
  dot_emit.cpp
  pack_emit.cpp
  compute_jit.cpp
  pe_ops.cpp
  pe_pack.cpp
  pe_executor.cpp
  backend.cpp
  extern_ops.cpp
)
target_link_libraries(tilefusion_host PRIVATE asmjit::asmjit)
if(WIN32)
  target_link_libraries(tilefusion_host PRIVATE advapi32)
endif()

if(TILEFUSION_BUILD_TESTS)
  add_executable(tilefusion_cpu_bench "${PROJECT_SOURCE_DIR}/tests/host/cpu/bench.cpp")
  target_include_directories(tilefusion_cpu_bench PRIVATE "${PROJECT_SOURCE_DIR}/host")
  target_link_libraries(tilefusion_cpu_bench PRIVATE tilefusion_host asmjit::asmjit)
  add_test(NAME tilefusion.host.cpu.projection COMMAND tilefusion_cpu_bench --check)
  add_test(NAME tilefusion.host.cpu.projection.sse2 COMMAND tilefusion_cpu_bench --check-sse2)
  set_tests_properties(tilefusion.host.cpu.projection.sse2 PROPERTIES ENVIRONMENT "TILEFUSION_CPU_ISA=sse2")
endif()
