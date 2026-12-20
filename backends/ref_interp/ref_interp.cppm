export module tileir.backend.ref_interp;

import std;
export import tileir.runtime.backend;

export namespace tileir {

// Pure C++23 reference interpreter backend implementing IBackend.
// Executes any verified KernelIR directly as a golden oracle for JIT/GPU backends.
class RefInterpBackend final : public IBackend {
 public:
  RefInterpBackend();

  TargetProfile profile() const override;
  const HardwareSpec& hardware_spec() const override { return hw_spec_; }
  Result<std::unique_ptr<ICompiledKernel>> compile(const KernelIR& ir) override;

 private:
  HardwareSpec hw_spec_;
};

}  // namespace tileir
