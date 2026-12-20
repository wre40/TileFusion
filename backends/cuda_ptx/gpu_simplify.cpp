module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

class GpuSimplifyPass final : public IGpuPass {
 public:
  std::string_view name() const noexcept override { return "gpu-simplify"; }

  Result<bool> run(GpuIR& ir, const HardwareSpec& /*hw*/, const GpuArchDesc& /*arch*/) override {
    bool changed = false;
    std::vector<GpuValId> repl(ir.values.size(), kInvalidGpuVal);
    auto resolve = [&](GpuValId v) -> GpuValId {
      while (v != kInvalidGpuVal && v < repl.size() && repl[v] != kInvalidGpuVal) v = repl[v];
      return v;
    };

    // 1. Eliminate identity ConvertLayout & A -> B -> A round-trips.
    for (GpuOp& op : ir.ops) {
      if (op.erased || !op.is<GpuConvertLayoutOp>()) continue;
      const auto& cl = op.as<GpuConvertLayoutOp>();
      const GpuValId in = resolve(cl.input);
      if (layouts_compatible(ir.values[in].layout, cl.target_layout)) {
        repl[cl.output] = in;
        op.erased = true;
        changed = true;
        continue;
      }
      const GpuOpId def = ir.values[in].def_op;
      if (def != kInvalidGpuOp && !ir.ops[def].erased && ir.ops[def].is<GpuConvertLayoutOp>()) {
        const GpuValId orig = resolve(ir.ops[def].as<GpuConvertLayoutOp>().input);
        if (layouts_compatible(ir.values[orig].layout, cl.target_layout)) {
          repl[cl.output] = orig;
          op.erased = true;
          changed = true;
        }
      }
    }

    if (changed) {
      for (GpuOp& op : ir.ops) {
        if (op.erased) continue;
        for_each_gpu_use_mut(op, [&](GpuValId& x) { x = resolve(x); });
      }
    }

    // 2. O(N) dead pure op elimination (2 sweeps).
    for (int sweep = 0; sweep < 2; ++sweep) {
      std::vector<uint32_t> use_count(ir.values.size(), 0);
      for (const GpuOp& op : ir.ops) {
        if (op.erased) continue;
        for_each_gpu_use(op, [&](GpuValId u) {
          if (u < use_count.size()) ++use_count[u];
        });
      }
      bool sweep_changed = false;
      for (GpuOp& op : ir.ops) {
        if (op.erased) continue;
        if (!(op.is<GpuConvertLayoutOp>() || op.is<GpuConstF32Op>() ||
              op.is<GpuConstI32Op>() || op.is<GpuElemOp>() || op.is<GpuIntElemOp>())) {
          continue;
        }
        bool used = false;
        for_each_gpu_def(op, [&](GpuValId d) {
          if (d < use_count.size() && use_count[d] > 0) used = true;
        });
        if (!used) {
          op.erased = true;
          sweep_changed = true;
          changed = true;
        }
      }
      if (!sweep_changed) break;
    }

    return changed;
  }
};

}  // namespace

std::unique_ptr<IGpuPass> make_gpu_simplify_pass() {
  return std::make_unique<GpuSimplifyPass>();
}

}  // namespace tileir::cuda
