export module tilefusion.plan;
import std;
export import tilefusion.memory;
export import tilefusion.builtins;
export import tilefusion.opt;

export namespace tilefusion {

struct ExternOpStep {
  Op op;
  std::vector<std::pair<std::size_t, std::size_t>> input_shapes;
  std::pair<std::size_t, std::size_t> output_shape{};
};

struct BatchItem {
  ProblemShape shape;
  std::vector<std::size_t> inputs;   // Buffer indices into CompiledPlan::arena.
  std::vector<std::size_t> outputs;  // Buffer indices into CompiledPlan::arena.
};

struct BatchedKernelStep {
  ScheduledKernel proto;  // Shared PCE program & tile config (bm, bn, bk, warps, stages).
  DType storage = DType::f32;
  std::vector<BatchItem> items;
};

struct ConstantBuffer {
  std::size_t buffer;  // Index into CompiledPlan::arena.
  std::vector<float> values;
};

struct PlanStep {
  std::size_t output;  // First SSA result of the originating graph node.
  std::size_t output_count;
  std::variant<ScheduledKernel, ExternOpStep, BatchedKernelStep> action;
  std::vector<std::size_t> inputs;   // Buffer indices into CompiledPlan::arena.
  std::vector<std::size_t> outputs;  // Buffer indices into CompiledPlan::arena.
  std::uint32_t stage = 0;           // Sub-stage for multi-kernel builtins.
};

struct CompiledPlan {
  Graph graph;
  ArenaPlan arena;
  std::vector<PlanStep> steps;
  std::vector<ConstantBuffer> constants;
};

[[nodiscard]] CompiledPlan compile(Graph graph, const common::HardwareProfile& hardware,
                                   const Bindings& bindings = {}, PassFlags flags = {},
                                   OptStats* stats = nullptr);

}  // namespace tilefusion
