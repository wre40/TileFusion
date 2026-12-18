find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind 3 REQUIRED CONFIG HINTS "${nanobind_dir}")

set(_nb_abi_flags NB_STATIC NOMINSIZE)
if(NB_FREE_THREADED)
  list(APPEND _nb_abi_flags FREE_THREADED)
elseif(TARGET Python::SABIModule)
  list(APPEND _nb_abi_flags STABLE_ABI)
endif()

nanobind_add_module(_tilefusion ${_nb_abi_flags}
  bindings/module.cpp
  bindings/host.cpp
  bindings/tensor.cpp
  bindings/ops_nn.cpp
  bindings/ops_vision.cpp
  bindings/ops_math.cpp
  bindings/optim.cpp
  bindings/compile.cpp
)
if(TARGET nanobind-static-abi3 AND NOT WIN32)
  # CPython >=3.11 omits <stdio.h> under Py_LIMITED_API >=3.11, while nanobind's
  # headers call fprintf(stderr, ...) without including <cstdio>/<stdio.h>.
  # Keep PRIVATE so -include does not leak into CMake's synthesized std.cppm BMI.
  set_target_properties(nanobind-static-abi3 PROPERTIES CXX_SCAN_FOR_MODULES OFF)
  target_compile_options(nanobind-static-abi3 PRIVATE -include stdio.h)
endif()
target_link_libraries(_tilefusion PRIVATE tilefusion_frontend)
set_target_properties(_tilefusion PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS _tilefusion LIBRARY DESTINATION tilefusion)

# Test an isolated package, never an extension left over in the source tree.
option(TILEFUSION_COPY_PYTHON_INPLACE "Copy the extension into python/tilefusion" OFF)
set(package "${CMAKE_CURRENT_BINARY_DIR}/tilefusion")
if(TILEFUSION_COPY_PYTHON_INPLACE)
  set(package "${CMAKE_CURRENT_SOURCE_DIR}/tilefusion")
else()
  file(GLOB_RECURSE modules CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "tilefusion/*.py")
  foreach(src IN LISTS modules)
    configure_file("${src}" "${src}" COPYONLY)
  endforeach()
endif()
set_target_properties(_tilefusion PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${package}")
if(TILEFUSION_ENABLE_CUDA_BACKEND)
  get_target_property(ttn tilefusion_ttn IMPORTED_LOCATION)
  set(bitcode "${CMAKE_BINARY_DIR}/libdevice.10.bc")
  install(FILES "${ttn}" "${bitcode}" DESTINATION tilefusion)
  add_custom_command(TARGET _tilefusion POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ttn}" "${bitcode}" $<TARGET_FILE_DIR:_tilefusion>)
endif()

if(TILEFUSION_BUILD_TESTS)
  get_filename_component(python_path "${package}" DIRECTORY)
  foreach(suite IN ITEMS p4a p4a_contracts r4_modules transformer_e2e cv_e2e)
    foreach(backend IN ITEMS cpu cuda)
      string(TOUPPER "${backend}" name)
      if(TILEFUSION_ENABLE_${name}_BACKEND)
        add_test(NAME tilefusion.python.${suite}.${backend}
          COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/python/test_${suite}.py" ${backend})
        set_tests_properties(tilefusion.python.${suite}.${backend} PROPERTIES
          SKIP_RETURN_CODE 77 ENVIRONMENT "PYTHONPATH=${python_path}")
      endif()
    endforeach()
  endforeach()
endif()
