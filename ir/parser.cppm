export module tileir.ir.parser;

import std;
export import tileir.ir.kernel;

export namespace tileir {

// Parses canonical .tir text (produced by dump_ir or hand-written in pass tests) into KernelIR.
Result<KernelIR> parse_ir(std::string_view text);

}  // namespace tileir
