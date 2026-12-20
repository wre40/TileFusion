module tileir.pass;

import std;

namespace tileir {

namespace {

class DeadCodeEliminationPass final : public IKernelPass {
 public:
  std::string_view name() const noexcept override { return "dce"; }

  Result<PassResult> run(KernelIR& ir, AnalysisManager&) override {
    const size_t nvals = ir.values.size();
    std::vector<uint32_t> use_count(nvals, 0);

    for (const Region& reg : ir.regions) {
      for (OpId oid : reg.ops) {
        const Op& op = ir.ops[oid];
        if (op.erased) continue;
        for_each_use(op, [&](ValId v) {
          if (v < nvals) ++use_count[v];
        });
      }
    }

    bool changed = false;

    auto dce_region = [&](auto& self, RegionId rid) -> void {
      if (rid >= ir.regions.size()) return;
      auto& ops = ir.regions[rid].ops;
      bool region_erased = false;

      for (size_t i = ops.size(); i-- > 0;) {
        Op& op = ir.ops[ops[i]];
        if (op.erased) {
          region_erased = true;
          continue;
        }
        if (RegionId body = op_body_region(op); body != kInvalidRegion) {
          self(self, body);
        }
        if (!is_pure_op(op)) continue;

        bool has_live_def = false;
        for_each_def(op, [&](ValId v) {
          if (v < nvals && use_count[v] > 0) has_live_def = true;
        });
        if (!has_live_def) {
          op.erased = true;
          for_each_use(op, [&](ValId u) {
            if (u < nvals && use_count[u] > 0) --use_count[u];
          });
          region_erased = true;
          changed = true;
        }
      }

      if (region_erased) {
        std::erase_if(ops, [&](OpId id) { return ir.ops[id].erased; });
      }
    };

    dce_region(dce_region, ir.root_region);
    return PassResult{changed};
  }
};

}  // namespace

std::unique_ptr<IKernelPass> make_dce_pass() {
  return std::make_unique<DeadCodeEliminationPass>();
}

}  // namespace tileir
