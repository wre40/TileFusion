export module tileir.ir.verifier;

import std;
export import tileir.ir.kernel;

export namespace tileir {

Result<void> verify_ir(const KernelIR& ir);

}  // namespace tileir
