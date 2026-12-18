import std;
import tilefusion.plan;

using namespace tilefusion;

namespace {

void check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

Graph linear() {
  GraphBuilder graph;
  const auto m = Dim::symbol("Batch");
  auto x = graph.input("x", {DType::f32, {m, 17}});
  auto w = graph.input("weight", {DType::f32, {17, 11}});
  auto y = graph.emit(Op::gemm, {x, w});
  auto r = graph.input("residual", {DType::f32, {m, 11}});
  auto z = graph.emit(Op::add, {y, r});
  auto squared = graph.emit(Op::mul, {z, z});
  auto row = graph.emit(Op::reduce_sum, {squared});
  auto scan = graph.emit(Op::cumsum, {row});
  return std::move(graph).finish({y, scan});
}

void training_plan(const common::HardwareProfile& cpu) {
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {Dim::symbol("M"), 8}});
  auto xt = g.emit(Op::transpose, {x});
  auto sum = g.emit(Op::sum_rows, {xt});
  auto row = g.emit(Op::transpose, {sum});
  auto shifted = g.emit(Op::add_row, {x, row});
  auto y = g.emit(Op::flash_decode, {row, shifted, x});
  const auto p = compile(std::move(g).finish({y}), cpu, {{"M", 17}}, PassFlags::none());
  auto shape = [&](std::size_t i) { return std::get<ScheduledKernel>(p.steps.at(i).action).shape; };
  check(shape(0).m == 17 && shape(0).n == 8, "transpose schedules the input");
  check(shape(1).m == 8 && shape(1).n == 1 && shape(1).k == 17, "keepdim reduction axes");
  check(shape(4).m == 1 && shape(4).n == 8 && shape(4).k == 17, "decode axes");
  check(p.arena.buffers[y.index()].shape == std::vector<std::size_t>{1, 8}, "decode output");
}

}  // namespace

int main() try {
  const common::HardwareProfile cpu{
      .target = common::HardwareTarget::cpu,
      .num_units = 8,
      .peak_dot_flops_s = 1e12,
      .peak_vec_flops_s = 5e11,
      .mem_bw_bytes_s = 64e9,
      .onchip_budget_bytes = 32768,
  };
  training_plan(cpu);
  const auto plan = compile(linear(), cpu, {{"Batch", 7}}, PassFlags::none());
  check(plan.steps.size() == 5, "expected one step per operation");
  const auto& v = plan.arena.buffers;
  check(v[2].shape == std::vector<std::size_t>{7, 11} && !v[3].offset, "Linear layout");
  check(v[6].shape == std::vector<std::size_t>{7} && v[6].bytes == 28, "logical row result");
  check(v[2].offset != v[7].offset, "Linear output was not retained");
  constexpr std::array<std::size_t, 4> ids{2, 4, 5, 6};
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const auto& step = plan.steps[i];
    check(step.output == ids[i], "SSA order lost across interleaved inputs");
    const auto& selected = std::get<ScheduledKernel>(step.action);
    const auto& ir = selected.kernel.program();
    const auto& schedule = selected.schedule;
    check(selected.estimate.total_s > 0, "missing cost estimate");
    check(ir.grid.front().step == schedule.bm, "map does not use chosen BM");
    if (ir.grid.size() == 2) check(ir.grid.back().step == schedule.bn, "BN mismatch");
    if (ir.reduce) check(ir.reduce->axis.step == schedule.bk, "BK mismatch");
    check(ir.reduce.has_value() == (i == 0 || i == 3), "unexpected reduction");
  }
  const auto& last = plan.steps.back();
  check(last.output == 7 && std::get<ExternOpStep>(last.action).op == Op::cumsum,
        "external op should not produce a kernel");

  const common::HardwareProfile cuda{
      .target = common::HardwareTarget::cuda,
      .num_units = 64,
      .peak_dot_flops_s = 20e12,
      .peak_vec_flops_s = 4e12,
      .mem_bw_bytes_s = 800e9,
      .launch_overhead_s = 1e-6,
      .onchip_budget_bytes = 65536,
      .max_blocks_per_unit = 4,
      .max_warps_per_unit = 32,
      .simd_vl = 32,
      .dot_min_m = 16, .dot_min_n = 16, .dot_min_k = 16,
      .require_pow2 = true,
  };
  const auto gpu_plan = compile(linear(), cuda, {{"Batch", 7}}, PassFlags::none());
  check(gpu_plan.arena == plan.arena && gpu_plan.steps.size() == plan.steps.size(),
        "hardware selection changed logical storage or step count");
  const auto& gpu = std::get<ScheduledKernel>(gpu_plan.steps.front().action);
  check(gpu.schedule.bm >= 16 && gpu.schedule.bn >= 16 && gpu.schedule.bk >= 16 &&
            gpu.kernel.program().reduce->axis.step == gpu.schedule.bk &&
            gpu.estimate.launch_s == cuda.launch_overhead_s,
        "CUDA profile was not consumed by the plan");
  for (const auto* p : {&plan, &gpu_plan}) {
    const auto& s = std::get<ScheduledKernel>(p->steps.front().action).schedule;
    std::cout << (p == &plan ? "CPU" : "CUDA") << " profile GEMM 7x11x17: "
              << s.bm << "x" << s.bn << "x" << s.bk << "\n";
  }

  GraphBuilder train;
  auto param = train.input("param", {DType::f32, {3, 4}});
  auto grad = train.emit(Op::mul, {param, param});
  auto updated = train.emit_all(Op::adamw_step, {param, grad, param, param});
  auto update = compile(std::move(train).finish(updated), cpu, {}, PassFlags::none());
  check(update.steps.size() == 2 && update.steps.back().output_count == 3, "AdamW step count");
  std::set<std::size_t> offsets;
  for (const auto& buffer : update.arena.buffers) {
    if (buffer.offset) offsets.insert(*buffer.offset);
  }
  check(offsets.size() == 4, "AdamW results must not overwrite each other or a live gradient");
  check(update.graph.dump().contains("%2, %3, %4 = adamw_step"), "multi-output dump");
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
