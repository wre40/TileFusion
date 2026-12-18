add_library(tilefusion_host STATIC
  src/host_runtime.cpp
  src/artifact_cache.cpp
  src/step_slot_ring.cpp
  src/staging_ring.cpp
  src/sparse_table.cpp
)
target_include_directories(tilefusion_host PUBLIC include PRIVATE .)
target_link_libraries(tilefusion_host PUBLIC tilefusion_compiler)

foreach(backend IN ITEMS cpu cuda)
  string(TOUPPER "${backend}" name)
  if(TILEFUSION_ENABLE_${name}_BACKEND)
    target_compile_definitions(tilefusion_host PRIVATE TF_HAS_${name}=1)
    add_subdirectory(backends/${backend})
  endif()
endforeach()
