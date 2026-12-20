export module tileir.backend.cpu_ujit;

import std;
export import tileir.runtime.backend;

export namespace tileir {

TargetProfile probe_cpu_target(bool force_sse2 = false);
HardwareSpec probe_cpu_hardware_spec(bool force_sse2 = false);

// x86_64 AVX2/SSE2 JIT backend powered by asmjit::ujit implementing IBackend.
class CpuUjitBackend final : public IBackend {
 public:
  explicit CpuUjitBackend(bool force_sse2 = false);
  ~CpuUjitBackend() override;

  CpuUjitBackend(const CpuUjitBackend&) = delete;
  CpuUjitBackend& operator=(const CpuUjitBackend&) = delete;

  TargetProfile profile() const override { return profile_; }
  const HardwareSpec& hardware_spec() const override { return hw_spec_; }
  Result<std::unique_ptr<ICompiledKernel>> compile(const KernelIR& ir) override;

 private:
  struct Impl;
  TargetProfile profile_;
  HardwareSpec hw_spec_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tileir
