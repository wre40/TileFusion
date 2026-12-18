add_library(tilefusion_compiler STATIC)
target_link_libraries(tilefusion_compiler PUBLIC tilefusion_common xclang::std)
target_sources(tilefusion_compiler
  PUBLIC FILE_SET CXX_MODULES FILES
    graph/core.cppm
    graph/ops.cppm
    graph/graph.cppm
    pce/view.cppm
    pce/ir.cppm
    pce/syntax.cppm
    cost/model.cppm
    builtins/builtins.cppm
    plan/memory_plan.cppm
    opt/opt.cppm
    plan/program_plan.cppm
  PRIVATE
    graph/core_expr.cpp
    graph/graph_builder.cpp
    graph/graph_verify.cpp
    graph/graph_dump.cpp
    pce/lexer.cpp
    pce/parser.cpp
    pce/parser_kernel.cpp
    pce/elaborate.cpp
    pce/elaborate_kernel.cpp
    pce/verify.cpp
    pce/specialize.cpp
    cost/profile.cpp
    cost/model.cpp
    builtins/builtins.cpp
    builtins/conv_builtins.cpp
    builtins/online_builtins.cpp
    plan/memory_plan.cpp
    opt/graph/graph_simplify.cpp
    opt/graph/view_fold.cpp
    opt/tile/algo_select.cpp
    opt/tile/payload_inline.cpp
    opt/tile/l2_simplify.cpp
    opt/tile/l1_simplify.cpp
    opt/tile/fusion_merge.cpp
    opt/tile/fusion_pass.cpp
    opt/pipeline.cpp
    plan/canonicalize.cpp
    plan/horizontal_batch.cpp
    plan/program_plan.cpp
)

# Include shared payloads in incremental builds even when the scanner skips #embed.
file(GLOB pce_templates CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/builtins/ops/*.pce")
set_property(SOURCE builtins/builtins.cpp builtins/conv_builtins.cpp builtins/online_builtins.cpp
             APPEND PROPERTY OBJECT_DEPENDS ${pce_templates})
