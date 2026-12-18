option(TILEFUSION_CUDA_USE_TTN "Enable legacy TTN backend alongside direct PTX backend" ON)

target_sources(tilefusion_host PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/cuda_driver.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cuda_device.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cuda_target.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cuda_kernel_cache.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/../gpu/tile_plan.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_view.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_mem.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_mma.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_convert.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_epilogue.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_pipeline.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_payload.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_lower.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ptx/ptx_extern.cpp")
target_link_libraries(tilefusion_host PRIVATE ${CMAKE_DL_LIBS})

if(TILEFUSION_CUDA_USE_TTN)
  set(ttn_root "${PROJECT_SOURCE_DIR}/third_party/ttn")
  set(libdevice "${ttn_root}/share/libdevice.10.bc")
  add_library(tilefusion_ttn SHARED IMPORTED GLOBAL)
  if(WIN32)
    set(ttn_binary "${ttn_root}/bin/ttn.dll")
    set_target_properties(tilefusion_ttn PROPERTIES
      IMPORTED_IMPLIB "${ttn_root}/lib/ttn.lib" IMPORTED_LOCATION "${ttn_binary}")
  else()
    set(ttn_binary "${ttn_root}/lib/libttn.so")
    # Link by soname even when a packaged TTN has no DT_SONAME.
    set_target_properties(tilefusion_ttn PROPERTIES
      IMPORTED_LOCATION "${CMAKE_BINARY_DIR}/libttn.so" IMPORTED_NO_SONAME TRUE)
  endif()

  # Ship bitcode next to the loaded TTN library, independent of source tree and cwd.
  set(ttn_dirs "${CMAKE_BINARY_DIR}")
  if(WIN32 AND CMAKE_CONFIGURATION_TYPES)
    foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
      list(APPEND ttn_dirs "${CMAKE_BINARY_DIR}/${config}")
    endforeach()
  endif()
  get_filename_component(ttn_name "${ttn_binary}" NAME)
  foreach(dir IN LISTS ttn_dirs)
    configure_file("${ttn_binary}" "${dir}/${ttn_name}" COPYONLY)
    configure_file("${libdevice}" "${dir}/libdevice.10.bc" COPYONLY)
  endforeach()
  file(SHA256 "${ttn_binary}" ttn_sha256)

  target_sources(tilefusion_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/ttn_compiler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/pce_to_ttir.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/view_ttir.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/extern_ttir.cpp")
  target_include_directories(tilefusion_host PRIVATE "${ttn_root}/include")
  target_link_libraries(tilefusion_host PRIVATE tilefusion_ttn)
  target_compile_definitions(tilefusion_host PRIVATE
    TILEFUSION_CUDA_USE_TTN=1
    TF_TTN_SHA256="${ttn_sha256}")
endif()

if(TILEFUSION_BUILD_TESTS)
  add_executable(tilefusion_cuda_test "${PROJECT_SOURCE_DIR}/tests/host/cuda/device.cpp")
  target_include_directories(tilefusion_cuda_test PRIVATE "${PROJECT_SOURCE_DIR}/host")
  target_link_libraries(tilefusion_cuda_test PRIVATE tilefusion_host)
  if(TILEFUSION_CUDA_USE_TTN)
    target_compile_definitions(tilefusion_cuda_test PRIVATE TILEFUSION_CUDA_USE_TTN=1)
  endif()
  set_target_properties(tilefusion_cuda_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME tilefusion.host.cuda COMMAND tilefusion_cuda_test)
  add_test(NAME tilefusion.host.cuda.probe COMMAND tilefusion_cuda_test --probe)
  add_test(NAME tilefusion.host.cuda.ptx COMMAND tilefusion_cuda_test)
  set_tests_properties(tilefusion.host.cuda tilefusion.host.cuda.ptx PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(tilefusion.host.cuda.ptx PROPERTIES ENVIRONMENT "TILEFUSION_CUDA_BACKEND=ptx")
endif()
