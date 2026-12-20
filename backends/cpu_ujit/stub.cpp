module tileir.backend.cpu_ujit;

import std;

namespace tileir {

TargetProfile probe_cpu_target(bool force_sse2) {
  TargetProfile tp;
  tp.backend = BackendKind::CpuUjit;
#if defined(__aarch64__) || defined(_M_ARM64)
  tp.arch = "aarch64";
#else
  tp.arch = "unknown";
#endif
  tp.force_sse2 = force_sse2;
  tp.vector_lanes_f32 = 4u;
  unsigned hw = std::thread::hardware_concurrency();
  tp.num_threads = hw > 0 ? hw : 1u;
  return tp;
}

HardwareSpec probe_cpu_hardware_spec(bool force_sse2) {
  return HardwareSpec::from_target(probe_cpu_target(force_sse2));
}

struct CpuUjitBackend::Impl {};

CpuUjitBackend::CpuUjitBackend(bool force_sse2)
    : profile_(probe_cpu_target(force_sse2)),
      hw_spec_(HardwareSpec::from_target(profile_)),
      impl_(std::make_unique<Impl>()) {}

CpuUjitBackend::~CpuUjitBackend() = default;

Result<std::unique_ptr<ICompiledKernel>> CpuUjitBackend::compile(const KernelIR&) {
  return std::unexpected(Diagnostic{
      ErrorCode::BackendError,
      "CpuUjitBackend x86_64 JIT is unavailable on target arch '" + profile_.arch +
          "'; use RefInterpBackend or an architecture-specific backend"});
}

}  // namespace tileir
