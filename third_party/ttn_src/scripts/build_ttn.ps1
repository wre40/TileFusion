# Build ttn.dll (Triton 3.9.0 TTIR -> NVPTX) against the trimmed LLVM from build_llvm.ps1.
param([switch]$ConfigureOnly, [switch]$Clean)
$ErrorActionPreference = 'Stop'
$root = 'E:/openPRJ/triton-strip'
$bin = 'E:/tools/xclang/xclang/bin'
$llvm = "$root/install/llvm"
$python = (& uv python find 3.13 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $python) { $python = (Get-Command python).Source }
$python = "$python".Trim()

if ($Clean) {
  if (Test-Path "$root/build/ttn") { Remove-Item -Recurse -Force "$root/build/ttn" }
}

$flags = '/clang:-stdlib=platform /Gw /utf-8 /D_SILENCE_NONFLOATING_COMPLEX_DEPRECATION_WARNING /clang:-flto=thin /clang:-fno-asynchronous-unwind-tables /clang:-fno-unwind-tables'
$minSizeFlags = '/clang:-Oz /DNDEBUG'
$linkFlags = "/lldltocache:$root/build/ttn/lto.cache"

$t0 = Get-Date
cmake -G Ninja -S "$root/ttn" -B "$root/build/ttn" `
  -DCMAKE_BUILD_TYPE=MinSizeRel `
  -DCMAKE_INSTALL_PREFIX="$root/install/ttn" `
  -DCMAKE_C_COMPILER="$bin/clang-cl.exe" -DCMAKE_CXX_COMPILER="$bin/clang-cl.exe" `
  -DCMAKE_LINKER="$bin/lld-link.exe" -DCMAKE_AR="$bin/llvm-lib.exe" -DCMAKE_RC_COMPILER="$bin/llvm-rc.exe" `
  -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" `
  -DCMAKE_C_FLAGS_MINSIZEREL="$minSizeFlags" -DCMAKE_CXX_FLAGS_MINSIZEREL="$minSizeFlags" `
  -DCMAKE_SHARED_LINKER_FLAGS="$linkFlags" -DCMAKE_EXE_LINKER_FLAGS="$linkFlags" `
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL `
  -DPython3_EXECUTABLE="$python" `
  -DLLVM_SYSPATH="$llvm" -DMLIR_DIR="$llvm/lib/cmake/mlir" -DLLVM_DIR="$llvm/lib/cmake/llvm" `
  -DTRITON_CACHE_PATH="$root/build/triton-cache" `
  -DTRITON_PARALLEL_LINK_JOBS=2
if ($LASTEXITCODE) { throw "ttn configure failed: $LASTEXITCODE" }
if ($ConfigureOnly) { return }

cmake --build "$root/build/ttn" --target ttn ttn_check
if ($LASTEXITCODE) { throw "ttn build failed: $LASTEXITCODE" }
cmake --install "$root/build/ttn"
if ($LASTEXITCODE) { throw "ttn install failed: $LASTEXITCODE" }

$elapsed = ((Get-Date) - $t0).TotalSeconds
$dllSz = (Get-Item "$root/install/ttn/bin/ttn.dll").Length / 1MB
Write-Host ("ttn build + install finished in {0:N1}s (ttn.dll = {1:N2} MiB)" -f $elapsed, $dllSz)
