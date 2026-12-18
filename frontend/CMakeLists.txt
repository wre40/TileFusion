add_library(tilefusion_frontend STATIC)
target_link_libraries(tilefusion_frontend PUBLIC tilefusion_host)
target_sources(tilefusion_frontend
  PUBLIC FILE_SET CXX_MODULES FILES src/frontend.cppm src/api.cppm
  PRIVATE FILE_SET api_internal TYPE CXX_MODULES FILES src/api/state.cppm src/api/optim.cppm
  PRIVATE
    src/tensor.cpp
    src/api/tensor.cpp
    src/api/record.cpp
    src/api/autograd.cpp
    src/api/compiled.cpp
    src/api/ops_pointwise.cpp
    src/api/ops_nn.cpp
    src/api/ops_vision.cpp
    src/api/optim_groups.cpp
    src/api/optim_sgd.cpp
    src/api/optim_adamw.cpp
    src/api/optimizer.cpp
    src/trace/trace_context.cpp
    src/trace/step_runner.cpp
    src/dispatch/ops.cpp
    src/dispatch/norm.cpp
    src/dispatch/conv2d.cpp
    src/dispatch/pool2d.cpp
    src/optim.cpp
    src/adamw.cpp
    src/autograd.cpp
    src/autograd_rules/vjp.cpp
    src/autograd_rules/vjp_nn.cpp
)

if(TILEFUSION_BUILD_TESTS)
  foreach(test IN ITEMS gradcheck training async specialization adamw lifecycle optimizer_contract)
    set(target tilefusion_frontend_${test}_test)
    add_executable(${target} ../tests/frontend/${test}.cpp)
    target_link_libraries(${target} PRIVATE tilefusion_frontend)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    foreach(backend IN ITEMS cpu cuda)
      string(TOUPPER "${backend}" name)
      if(TILEFUSION_ENABLE_${name}_BACKEND)
        add_test(NAME tilefusion.frontend.${test}.${backend} COMMAND ${target} ${backend})
        set_tests_properties(tilefusion.frontend.${test}.${backend} PROPERTIES SKIP_RETURN_CODE 77)
      endif()
    endforeach()
  endforeach()
endif()
