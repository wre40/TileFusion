export module tileir.ir.printer;

import std;
export import tileir.ir.kernel;

export namespace tileir {

std::string dump_ir(const KernelIR& ir);

}  // namespace tileir
