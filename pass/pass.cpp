module tileir.pass;

import std;

namespace tileir {

Result<void> PassManager::run(KernelIR& ir) const {
  if (opts_.verify_each) {
    if (auto v = verify_ir(ir); !v) return v;
  }

  AnalysisManager am(ir);
  for (const auto& pass : passes_) {
    auto res = pass->run(ir, am);
    if (!res) return std::unexpected(res.error());
    if (res->changed && !res->preserved_ir) {
      am.invalidate_all();
      if (opts_.verify_each) {
        if (auto v = verify_ir(ir); !v) {
          return make_error(v.error().code,
                            std::format("verify failed after pass '{}': {}",
                                        pass->name(), v.error().message),
                            v.error().op_id);
        }
      }
    }
    if (opts_.dump_after_each && opts_.dump_sink) {
      *opts_.dump_sink += std::format("// --- after {} (changed={}) ---\n{}\n",
                                      pass->name(), res->changed, dump_ir(ir));
    }
  }
  ir.passes_applied = true;
  return {};
}

PassManager PassManager::default_pipeline(PassOptions opts) {
  PassManager pm(opts);
  pm.add_pass(make_simplify_pass());
  pm.add_pass(make_bounds_elim_pass());
  pm.add_pass(make_dce_pass());
  return pm;
}

PassManager PassManager::middle_end_pipeline(const HardwareSpec& hw, PassOptions opts) {
  PassManager pm(opts);
  pm.add_pass(make_simplify_pass());
  pm.add_pass(make_bounds_elim_pass());
  pm.add_pass(make_dce_pass());
  pm.add_pass(make_schedule_select_pass(hw));
  pm.add_pass(make_retile_pass());
  pm.add_pass(make_bounds_elim_pass());
  pm.add_pass(make_dce_pass());
  return pm;
}


namespace {

class ScheduleSelectPass final : public IKernelPass {
 public:
  explicit ScheduleSelectPass(HardwareSpec hw) : hw_(std::move(hw)) {}
  std::string_view name() const noexcept override { return "ScheduleSelect"; }

  Result<PassResult> run(KernelIR& ir, AnalysisManager& am) override {
    const FlowTrace& ft = am.flow_trace();
    ScheduleResult solved = solve_schedule(ft, hw_);
    bool changed = (!ir.schedule.has_value() || *ir.schedule != solved.config);
    ir.schedule = solved.config;
    return PassResult{changed, /*preserved_ir=*/true};
  }

 private:
  HardwareSpec hw_;
};

}  // namespace

std::unique_ptr<IKernelPass> make_schedule_select_pass(HardwareSpec hw) {
  return std::make_unique<ScheduleSelectPass>(std::move(hw));
}

}  // namespace tileir
