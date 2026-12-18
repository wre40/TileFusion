#include <tilefusion/host/execution.hpp>

import std;

using namespace tilefusion;
using namespace tilefusion::host;

namespace {

auto& rt = HostRuntime::instance();

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

Storage pair(float v) {
  auto x = rt.allocate(Device::cpu(), 2 * sizeof(float));
  auto* data = static_cast<float*>(x.data());
  data[0] = -v;
  data[1] = v;
  return x;
}

Storage last(const Storage& x) { return x.view(sizeof(float), sizeof(float)); }

Graph graph() {
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {1, 2}});
  auto one = g.input("one", {DType::f32, {1, 2}});
  auto y = g.emit(Op::mul, {x, one});
  auto z = g.emit(Op::add, {y, y});
  return std::move(g).finish({y, z, x});
}

void history(Device dev) {
  auto profile = rt.profile(dev);
  check(!profile.level1, "calibration must be opt-in");
  auto plan = compile(graph(), profile);
  auto reader = rt.create_stream(dev);
  std::vector<Storage> history;
  {
    auto weight = rt.copy_async(pair(1), dev, reader);
    Executable exec(dev, plan, ExecutionMode::captured_graph, std::array{FixedInput{1, weight}});
    for (int i = 1; i <= 100; ++i) {
      auto x = pair(static_cast<float>(i));
      if (i % 2 == 0) x = rt.copy_async(x, dev, reader);
      auto results = exec.run(std::array{x});
      if (i <= 3) history.push_back(last(results.at(0)));
      history.push_back(last(results.at(1)));
      history.push_back(last(results.at(2)));
    }
    auto stats = exec.stats();
    if (dev.is_cuda()) {
      check(stats.captures == 2 && stats.replays[0] == 50 && stats.replays[1] == 50, "graph replay counts");
    } else check(!stats.captures, "CPU should use inputs directly");
    std::cout << "captures=" << stats.captures << " replays=" << stats.replays[0] << "," << stats.replays[1] << std::endl;
  }
  std::vector<Storage> downloads;
  for (auto& v : history) downloads.push_back(rt.copy_async(v, Device::cpu(), reader));
  history.clear();  // Only in-flight readers now hold the original snapshots.
  std::size_t j = 0;
  for (int i = 1; i <= 100; ++i) {
    if (i <= 3) check(rt.item(downloads[j++]) == i, "delayed output overwritten");
    check(rt.item(downloads[j++]) == 2 * i, "shared arena overwrite");
    check(rt.item(downloads[j++]) == i, "input snapshot overwritten");
  }
  std::cout << "delayed=[1,2,3], 100 steps verified" << std::endl;
  const auto limits = rt.calibrate(dev).effective_limits();
  check(limits.dot_flops_s > 0 && limits.mem_bw_bytes_s > 0 && limits.launch_overhead_s >= 0 &&
        rt.profile(dev).level1.has_value(), "explicit calibration");
  std::cout << "Level-1 SI: " << limits.dot_flops_s << " " << limits.mem_bw_bytes_s << " "
            << limits.launch_overhead_s << std::endl;
}

void reject_inputs(Device dev) {
  auto plan = compile(graph(), rt.profile(dev));
  auto value = rt.copy_async(pair(1), dev);
  auto invalid = [](auto attempt) {
    try {
      attempt();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("invalid binding accepted");
  };
  invalid([&] {
    std::array fixed{FixedInput{0, value}, FixedInput{0, value}};
    Executable duplicate(dev, plan, ExecutionMode::direct_launch, fixed);
  });
  Executable exec(dev, plan);
  invalid([&] { (void)exec.run(std::array{value}); });
  invalid([&] { (void)exec.run(std::array{last(value), value}); });
  auto results = exec.run(std::array{value, value});
  check(rt.item(last(results.at(1))) == 2, "invalid run poisoned executable");
}

void writeback(Device dev, ExecutionMode mode) {
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {1, 2}});
  auto w = g.input("w", {DType::f32, {1, 2}});
  auto factor = g.input("factor", {DType::f32, {1, 2}});
  auto delta = g.emit(Op::mul, {x, factor});
  auto next = g.emit(Op::add, {w, delta});
  auto plan = compile(std::move(g).finish({w, next, delta}), rt.profile(dev));
  auto initial = pair(10);
  std::array stable{FixedInput{2, pair(2)}, FixedInput{1, initial, 1}};
  Executable exec(dev, plan, mode, stable);
  static_cast<float*>(initial.data())[1] = 99;  // Initializer is not live parameter storage.
  const bool captured = dev.is_cuda() && mode != ExecutionMode::direct_launch;
  exec.reserve_results(4);
  if (captured) exec.start_timing(4);
  const auto before = exec.stats();
  const auto syncs = rt.host_syncs();
  std::vector<Storage> old, snapshots;
  for (int i = 0; i < 4; ++i) {
    auto result = exec.run(std::array{pair(1)});
    check(result.size() == 2, "writeback leaked into results");
    old.push_back(last(result.front()));
    snapshots.push_back(last(exec.parameter(1)));
  }
  check(rt.host_syncs() == syncs, "run or parameter waited on host");
  if (captured) {
    const auto stats = exec.stats();
    const bool single = mode == ExecutionMode::single_graph;
    check(stats.captures == (single ? 1u : 2u) && stats.replays[0] == (single ? 4u : 2u) &&
          stats.replays[1] == (single ? 0u : 2u), "unexpected capture or replay count");
    check(stats.frames == before.frames, "timed run allocated additional frames");
    auto times = exec.timeline();
    check(times.size() == 4 && rt.host_syncs() == syncs + 1, "timeline readback");
    for (const auto& t : times) {
      check(t.copy_begin <= t.copy_end && t.copy_end <= t.replay_begin &&
            t.replay_begin <= t.replay_end && t.replay_end <= t.snapshot_end, "event order");
    }
  }
  for (int i = 0; i < 4; ++i) {
    check(rt.item(old[i]) == 10 + 2 * i, "pre-update passthrough lost");
    check(rt.item(snapshots[i]) == 12 + 2 * i, "aliased parameter snapshot");
  }
  check(rt.item(last(initial)) == 99 && rt.item(last(exec.parameter(2))) == 2,
        "changed initializer or fixed constant");
  check(rt.item(last(exec.parameter(1))) == 18, "wrong final parameter");
}

void invalid_writeback(Device dev) {
  auto plan = compile(graph(), rt.profile(dev));
  auto reject = [&](auto fixed) {
    try {
      Executable bad(dev, plan, ExecutionMode::direct_launch, fixed);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("invalid writeback accepted");
  };
  reject(std::array{FixedInput{1, pair(1), 3}});
  reject(std::array{FixedInput{0, pair(1), 0}, FixedInput{1, pair(1), 0}});
  reject(std::array{FixedInput{2, pair(1)}});
}

void reshape_alias(Device dev) {
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {2, 3, 4}});
  auto flat = g.emit(Op::reshape, {x}, ReshapeParams{TensorShape::from({6, 4})});
  auto y = g.emit(Op::relu, {flat});
  auto back = g.emit(Op::reshape, {y}, ReshapeParams{TensorShape::from({2, 3, 4})});
  auto plan = compile(std::move(g).finish({back, flat}), rt.profile(dev));
  // Only `y` needs arena storage (24 floats = 96B); `flat` aliases input `x` and `back` aliases `y`.
  check(plan.arena.total_bytes == 24 * sizeof(float), "reshape alias must take 0 extra arena bytes");

  auto in = rt.allocate(Device::cpu(), 24 * sizeof(float));
  auto* p = static_cast<float*>(in.data());
  for (int i = 0; i < 24; ++i) p[i] = static_cast<float>(i - 10);
  auto out = Executable(dev, plan).run(std::array{rt.copy_async(in, dev)});
  auto out_y = rt.cpu(out.at(0));
  auto out_flat = rt.cpu(out.at(1));
  const auto* py = static_cast<const float*>(out_y.data());
  const auto* pf = static_cast<const float*>(out_flat.data());
  for (int i = 0; i < 24; ++i) {
    check(pf[i] == static_cast<float>(i - 10), "reshaped input alias mismatch");
    check(py[i] == std::max(0.0f, static_cast<float>(i - 10)), "reshaped output alias mismatch");
  }
}

void check_parameters(Device dev) {
  invalid_writeback(dev);
  reshape_alias(dev);
  writeback(dev, ExecutionMode::direct_launch);
  if (dev.is_cuda()) writeback(dev, ExecutionMode::single_graph);
  writeback(dev, ExecutionMode::captured_graph);
}

void external_scan() {
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {1, 2}});
  auto y = g.emit(Op::cumsum, {x});
  auto plan = compile(std::move(g).finish({y}), rt.profile(Device::cpu()));
  auto out = Executable(Device::cpu(), plan).run(std::array{pair(3)});
  check(rt.item(last(out.at(0))) == 0, "external scan wrong");
}

}  // namespace

int main() try {
  auto src = pair(9);
  check(rt.item(last(rt.cpu(src))) == 9, "Host RAM readback");
  try {
    (void)src.view(1, src.size());
    throw std::runtime_error("invalid view accepted");
  } catch (const std::out_of_range&) {}
  if (rt.compiled(DeviceType::cpu)) {
    reject_inputs(Device::cpu());
    history(Device::cpu());
    check_parameters(Device::cpu());
    external_scan();
  } else {
    const common::HardwareProfile spec{.target = common::HardwareTarget::cpu, .num_units = 1,
      .peak_dot_flops_s = 1e11, .peak_vec_flops_s = 1e10, .mem_bw_bytes_s = 1e10,
      .onchip_budget_bytes = 32768};
    try {
      Executable disabled(Device::cpu(), compile(graph(), spec));
      throw std::runtime_error("disabled CPU executed");
    } catch (const BackendDisabled&) {}
  }
  if (rt.available(Device::cuda())) {
    auto x = rt.copy_async(src, Device::cuda());
    check(rt.item(last(rt.cpu(x))) == 9, "H2D/D2H without CPU compute");
    reject_inputs(Device::cuda());
    history(Device::cuda());
    check_parameters(Device::cuda());
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << std::endl;
  return 1;
}
