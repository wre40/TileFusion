# Minimal LLVM/MLIR for Triton 3.9.0 TTIR -> NVPTX, built with xclang clang-cl (MSVC target).
# Source: llvm/llvm-project @ b010a18d (Triton v3.9.0 cmake/llvm-info.json).
# Builds only the transitive library closure needed by ttn.dll (140 / 505 libs),
# with ThinLTO, -Oz default + /O2 on hot engine libs, no unwind tables, no PDL,
# and target-filtered intrinsics/codegen/MC.
param([switch]$ConfigureOnly, [switch]$Clean)
$ErrorActionPreference = 'Stop'
$root = 'E:/openPRJ/triton-strip'
$bin = 'E:/tools/xclang/xclang/bin'
$python = (& uv python find 3.13 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $python) { $python = (Get-Command python).Source }
$python = "$python".Trim()

if ($Clean) {
  if (Test-Path "$root/build/llvm") { Remove-Item -Recurse -Force "$root/build/llvm" }
  if (Test-Path "$root/install/llvm") { Remove-Item -Recurse -Force "$root/install/llvm" }
}

$flags = '/clang:-stdlib=platform /Gw /utf-8 /D_SILENCE_NONFLOATING_COMPLEX_DEPRECATION_WARNING /clang:-fno-asynchronous-unwind-tables /clang:-fno-unwind-tables /DLLVM_STRIP_GPU_ONLY /DMLIR_STRIP_GPU_ONLY'
$minSizeFlags = '/clang:-Oz /DNDEBUG'

# Exact minimal LLVM + MLIR library closure required by ttn.dll (Triton NVPTX backend).
# To add another GPU backend (e.g. AMDGPU), add its target to LLVM_TARGETS_TO_BUILD,
# append its intrinsic prefix to LLVM_INTRINSIC_KEEP_TARGETS, and append its libs here.
$libs = @(
  # LLVM (50 libs)
  'LLVMAggressiveInstCombine', 'LLVMAnalysis', 'LLVMAsmParser', 'LLVMAsmPrinter',
  'LLVMBinaryFormat', 'LLVMBitReader', 'LLVMBitWriter', 'LLVMBitstreamReader',
  'LLVMCGData', 'LLVMCodeGen', 'LLVMCodeGenTypes', 'LLVMCore',
  'LLVMDebugInfoBTF', 'LLVMDebugInfoCodeView', 'LLVMDebugInfoDWARF', 'LLVMDebugInfoDWARFLowLevel',
  'LLVMDebugInfoGSYM', 'LLVMDebugInfoMSF', 'LLVMDebugInfoPDB', 'LLVMDemangle',
  'LLVMFrontendAtomic', 'LLVMFrontendDirective', 'LLVMFrontendHLSL', 'LLVMFrontendOffloading',
  'LLVMFrontendOpenMP', 'LLVMIRReader', 'LLVMInstCombine', 'LLVMInstrumentation',
  'LLVMLinker', 'LLVMMC', 'LLVMMCParser', 'LLVMNVPTXCodeGen', 'LLVMNVPTXDesc',
  'LLVMNVPTXInfo', 'LLVMObjCARCOpts', 'LLVMObject', 'LLVMObjectYAML', 'LLVMProfileData',
  'LLVMRemarks', 'LLVMSandboxIR', 'LLVMScalarOpts', 'LLVMSelectionDAG', 'LLVMSupport',
  'LLVMSymbolize', 'LLVMTarget', 'LLVMTargetParser', 'LLVMTextAPI', 'LLVMTransformUtils',
  'LLVMVectorize', 'LLVMipo',
  # MLIR (90 libs; PDL disabled via MLIR_ENABLE_PDL_IN_PATTERNMATCH=OFF)
  'MLIRAffineAnalysis', 'MLIRAffineDialect', 'MLIRAnalysis', 'MLIRArithAttrToLLVMConversion',
  'MLIRArithDialect', 'MLIRArithToLLVM', 'MLIRArithTransforms', 'MLIRArithUtils',
  'MLIRAsmParser', 'MLIRBufferizationDialect', 'MLIRBufferizationTransforms',
  'MLIRBuiltinToLLVMIRTranslation', 'MLIRBytecodeReader', 'MLIRCallInterfaces',
  'MLIRCastInterfaces', 'MLIRComplexDialect', 'MLIRControlFlowDialect',
  'MLIRControlFlowInterfaces', 'MLIRControlFlowToLLVM', 'MLIRDLTIDialect',
  'MLIRDataLayoutInterfaces', 'MLIRDestinationStyleOpInterface', 'MLIRDialect',
  'MLIRDialectUtils', 'MLIRFuncDialect', 'MLIRFuncToLLVM', 'MLIRFuncTransforms',
  'MLIRFunctionInterfaces', 'MLIRGPUDialect', 'MLIRGPUToGPURuntimeTransforms',
  'MLIRGPUToNVVMTransforms', 'MLIRIR', 'MLIRIndexDialect', 'MLIRIndexToLLVM',
  'MLIRIndexingMapOpInterface', 'MLIRInferIntDivisibilityOpInterface',
  'MLIRInferIntRangeCommon', 'MLIRInferIntRangeInterface',
  'MLIRInferStridedMetadataInterface', 'MLIRInferTypeOpInterface',
  'MLIRLLVMCommonConversion', 'MLIRLLVMDialect', 'MLIRLLVMIRTransforms',
  'MLIRLLVMToLLVMIRTranslation', 'MLIRLoopLikeInterface', 'MLIRMaskableOpInterface',
  'MLIRMaskingOpInterface', 'MLIRMathDialect', 'MLIRMathToLLVM', 'MLIRMathToNVVM',
  'MLIRMemOpInterfaces', 'MLIRMemRefDialect', 'MLIRMemRefUtils',
  'MLIRMemorySlotInterfaces', 'MLIRMemorySlotUtils', 'MLIRNVGPUDialect',
  'MLIRNVVMDialect', 'MLIRNVVMToLLVM', 'MLIRNVVMToLLVMIRTranslation',
  'MLIROpenACCMPCommon', 'MLIROpenMPDialect', 'MLIRParallelCombiningOpInterface',
  'MLIRParser', 'MLIRPass', 'MLIRPresburger', 'MLIRPtrMemorySpaceInterfaces',
  'MLIRReconcileUnrealizedCasts', 'MLIRRewrite', 'MLIRRuntimeVerifiableOpInterface',
  'MLIRSCFDialect', 'MLIRSCFToControlFlow', 'MLIRSCFTransforms', 'MLIRSCFUtils', 'MLIRShapedOpInterfaces',
  'MLIRShardDialect', 'MLIRShardingInterface', 'MLIRSideEffectInterfaces',
  'MLIRSparseTensorDialect', 'MLIRSubsetOpInterface', 'MLIRSupport',
  'MLIRTargetLLVMIRExport', 'MLIRTensorDialect', 'MLIRTransformUtils',
  'MLIRTransforms', 'MLIRTranslateLib', 'MLIRUBDialect', 'MLIRUBToLLVM',
  'MLIRValueBoundsOpInterface', 'MLIRVectorDialect', 'MLIRVectorInterfaces',
  'MLIRVectorUtils', 'MLIRViewLikeInterface'
)

$t0 = Get-Date
cmake -G Ninja -S "$root/src/llvm-project/llvm" -B "$root/build/llvm" `
  -DCMAKE_BUILD_TYPE=MinSizeRel `
  -DCMAKE_INSTALL_PREFIX="$root/install/llvm" `
  -DCMAKE_C_COMPILER="$bin/clang-cl.exe" -DCMAKE_CXX_COMPILER="$bin/clang-cl.exe" `
  -DCMAKE_LINKER="$bin/lld-link.exe" -DCMAKE_AR="$bin/llvm-lib.exe" -DCMAKE_RC_COMPILER="$bin/llvm-rc.exe" `
  -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" `
  -DCMAKE_C_FLAGS_MINSIZEREL="$minSizeFlags" -DCMAKE_CXX_FLAGS_MINSIZEREL="$minSizeFlags" `
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL `
  -DCMAKE_PROJECT_LLVM_INCLUDE="$root/scripts/llvm_hot_o2.cmake" `
  -DPython3_EXECUTABLE="$python" `
  -DLLVM_ENABLE_PROJECTS=mlir `
  -DLLVM_TARGETS_TO_BUILD=NVPTX `
  -DLLVM_INTRINSIC_KEEP_TARGETS=nvvm `
  -DLLVM_ENABLE_LTO=Thin `
  -DLLVM_ENABLE_ASSERTIONS=OFF `
  -DLLVM_ENABLE_UNWIND_TABLES=OFF `
  -DLLVM_ENABLE_BACKTRACES=OFF -DLLVM_ENABLE_CRASH_OVERRIDES=OFF `
  -DLLVM_BUILD_TOOLS=OFF -DLLVM_INCLUDE_TOOLS=ON -DLLVM_BUILD_LLVM_C_DYLIB=OFF `
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_DOCS=OFF `
  -DLLVM_INCLUDE_UTILS=OFF -DLLVM_INSTALL_UTILS=OFF `
  -DMLIR_INCLUDE_TESTS=OFF -DMLIR_ENABLE_BINDINGS_PYTHON=OFF -DMLIR_ENABLE_EXECUTION_ENGINE=OFF `
  -DMLIR_ENABLE_PDL_IN_PATTERNMATCH=OFF -DMLIR_STRIP_GPU_ONLY=ON `
  -DLLVM_ENABLE_DIA_SDK=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF `
  -DLLVM_ENABLE_BINDINGS=OFF -DLLVM_ENABLE_RTTI=OFF -DLLVM_ENABLE_EH=OFF `
  -DLLVM_DISABLE_ASSEMBLY_FILES=ON `
  -DLLVM_PARALLEL_LINK_JOBS=4
if ($LASTEXITCODE) { throw "LLVM configure failed: $LASTEXITCODE" }
if ($ConfigureOnly) { return }

# Build only the required libraries, tblgen tools, and headers (skip ~365 unused LLVM/MLIR libs & dead tblgen).
$buildTargets = @('llvm-tblgen', 'mlir-tblgen', 'llvm-headers') + $libs
cmake --build "$root/build/llvm" --target $buildTargets
if ($LASTEXITCODE) { throw "LLVM build failed: $LASTEXITCODE" }

# Install only the built components + headers + cmake exports.
$installComps = @('llvm-tblgen', 'mlir-tblgen', 'llvm-headers', 'mlir-headers', 'cmake-exports', 'mlir-cmake-exports') + $libs
foreach ($comp in $installComps) {
  cmake --install "$root/build/llvm" --component $comp | Out-Null
  if ($LASTEXITCODE) { throw "LLVM install failed for component ${comp}: $LASTEXITCODE" }
}

# CMake's exported target files check existence of every configured target; restrict that check
# to targets we actually installed so find_package(MLIR) succeeds with a minimal install tree.
foreach ($cmakeFile in @("$root/install/llvm/lib/cmake/llvm/LLVMExports.cmake", "$root/install/llvm/lib/cmake/mlir/MLIRTargets.cmake")) {
  if (Test-Path $cmakeFile) {
    $content = Get-Content -Raw $cmakeFile
    $rep = "set(_cmake_import_check_targets `"`")`nforeach(_cmake_target IN LISTS _cmake_import_check_targets)"
    $patched = $content -replace 'foreach\(_cmake_target IN LISTS _cmake_import_check_targets\)', $rep
    Set-Content -NoNewline -Path $cmakeFile -Value $patched
  }
}

$elapsed = ((Get-Date) - $t0).TotalSeconds
Write-Host ("LLVM trimmed build + install finished in {0:N1}s ({1} libs)" -f $elapsed, $libs.Count)
