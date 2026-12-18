# Applied via -DCMAKE_PROJECT_LLVM_INCLUDE=... at configure time.
# Overrides hot LLVM/MLIR compiler engine targets from -Oz to /O2 so compile
# speed stays fast while cold code/tables stay small under -Oz + ThinLTO.
function(_ttn_apply_hot_o2)
  set(_hot_targets
    LLVMSelectionDAG
    LLVMInstCombine
    LLVMAnalysis
    LLVMScalarOpts
    LLVMVectorize
    LLVMNVPTXCodeGen
    obj.MLIRIR
  )
  foreach(_t IN LISTS _hot_targets)
    if(TARGET ${_t})
      target_compile_options(${_t} PRIVATE $<IF:$<BOOL:${MSVC}>,/O2,-O2>)
      set_target_properties(${_t} PROPERTIES DISABLE_PRECOMPILE_HEADERS ON)
    endif()
  endforeach()
endfunction()

cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _ttn_apply_hot_o2)
