export module tileir.pass;

import std;
export import tileir.ir;
export import tileir.pass.cost_model;

export namespace tileir {

class AnalysisManager {
 public:
  explicit AnalysisManager(const KernelIR& ir) : ir_(ir) {}

  const DefUseInfo& def_use() {
    if (!def_use_.has_value()) {
      def_use_ = DefUseInfo::build(ir_);
    }
    return *def_use_;
  }

  const FlowTrace& flow_trace() {
    if (!flow_trace_.has_value()) {
      flow_trace_ = trace_compute_flow(ir_);
    }
    return *flow_trace_;
  }

  void invalidate_all() noexcept {
    def_use_.reset();
    flow_trace_.reset();
  }

 private:
  const KernelIR& ir_;
  std::optional<DefUseInfo> def_use_;
  std::optional<FlowTrace> flow_trace_;
};

struct PassResult {
  bool changed = false;
  bool preserved_ir = false;
};

class IKernelPass {
 public:
  virtual ~IKernelPass() = default;
  virtual std::string_view name() const noexcept = 0;
  virtual Result<PassResult> run(KernelIR& ir, AnalysisManager& am) = 0;
};

struct PassOptions {
  bool verify_each = true;
  bool dump_after_each = false;
  std::string* dump_sink = nullptr;
};

class PassManager {
 public:
  explicit PassManager(PassOptions opts = {}) : opts_(opts) {}

  void add_pass(std::unique_ptr<IKernelPass> pass) {
    passes_.push_back(std::move(pass));
  }

  Result<void> run(KernelIR& ir) const;

  static PassManager default_pipeline(PassOptions opts = {});
  static PassManager middle_end_pipeline(const HardwareSpec& hw, PassOptions opts = {});

 private:
  PassOptions opts_;
  std::vector<std::unique_ptr<IKernelPass>> passes_;
};

struct ForInPlacePlan {
  std::vector<uint8_t> dot_in_place;
  std::vector<ValId> elem_in_place_dst;
};

ForInPlacePlan analyze_for_in_place(const KernelIR& ir, const ForOp& op);

std::unique_ptr<IKernelPass> make_simplify_pass();
std::unique_ptr<IKernelPass> make_bounds_elim_pass();
std::unique_ptr<IKernelPass> make_dce_pass();
std::unique_ptr<IKernelPass> make_lower_math_pass();
Result<bool> retile_kernel(KernelIR& ir, AnalysisManager& am,
                           std::span<const int32_t> new_axis_tiles);
std::unique_ptr<IKernelPass> make_retile_pass();
std::unique_ptr<IKernelPass> make_schedule_select_pass(HardwareSpec hw);

}  // namespace tileir
