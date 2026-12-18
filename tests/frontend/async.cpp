#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.frontend;

using namespace tilefusion;
using namespace tilefusion::frontend;

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

constexpr std::size_t steps = 100;
using Batch = std::array<Tensor, 2>;

struct Workload {
  TensorShape activations, weights;

  Tensor initial() const { return Tensor::from(weights, std::vector<float>(weights.numel())); }

  std::vector<Batch> data(Device device) const {
    std::minstd_rand rng(123);
    auto sample = [&] {
      auto& rt = host::HostRuntime::instance();
      auto bytes = activations.numel() * sizeof(float);
      auto buffer = device.is_cuda() ? rt.allocate_pinned(bytes) : rt.allocate(device, bytes);
      auto out = static_cast<float*>(buffer.data());
      for (std::size_t i = 0; i < activations.numel(); ++i)
        out[i] = (float(rng() % 33) - 16) / 32;
      return Tensor(activations, std::move(buffer));
    };
    std::vector<Batch> inputs;
    for (std::size_t i = 0; i < steps; ++i) inputs.push_back({sample(), sample()});
    return inputs;
  }

  std::pair<ValueId, ValueId> step(Tape& t, const Tensor& initial) const {
    auto x = t.input("x", activations), y = t.input("target", activations);
    auto w = t.parameter("w", initial);
    auto loss = t.mse(t.linear(x, w), y);
    auto gradient = t.gradients(loss, std::array{w}).front();
    return {loss, t.sgd(w, gradient, t.full(TensorShape::scalar(), 1))};
  }
};

struct Reference {
  std::vector<float> losses, weights;
};

Reference eager_run(Device device, const Workload& spec, std::span<const Batch> data) {
  Eager eager(device);
  auto weight = spec.initial();
  std::vector<float> losses;
  for (auto& batch : data) {
    Tape tape(eager, batch);
    auto [loss, update] = spec.step(tape, weight);
    weight = tape.read(update);
    losses.push_back(tape.read(loss).item());
  }
  check(losses[0] != losses[1] && losses[1] != losses[2], "indistinguishable batches");
  return {std::move(losses), weight.values()};
}

void report(const host::RunStats& stats, std::span<const host::StepTiming> times) {
  check(times.size() == steps, "missing timing events");
  std::size_t overlaps = 0;
  double snapshot_ms = 0, overlap_ms = 0;
  for (std::size_t i = 0; i < steps; ++i) {
    const auto& now = times[i];
    check(now.copy_begin <= now.copy_end && now.copy_end <= now.replay_begin &&
          now.replay_begin <= now.replay_end && now.replay_end <= now.snapshot_end,
          "invalid event order");
    if (i < 10) continue;  // Discard cold launches for both modes.
    const auto& prev = times[i-1];
    check(prev.snapshot_end <= now.replay_begin, "concurrent arena access");
    snapshot_ms += now.snapshot_end - now.replay_end;
    auto overlap = std::min(prev.replay_end, now.copy_end) - std::max(prev.replay_begin, now.copy_begin);
    if (overlap > 0) {
      if (!overlaps) std::cout << std::format("overlap step {} replay=[{},{}] next copy=[{},{}] ms\n",
          i, prev.replay_begin, prev.replay_end, now.copy_begin, now.copy_end);
      ++overlaps;
      overlap_ms += overlap;
    }
  }
  if (stats.captures == 1) check(!overlaps, "premature input reuse");
  double rate = 1000.0 * (steps - 10) / (times.back().snapshot_end - times[9].snapshot_end);
  std::cout << std::format("graphs={} replay={}/{} capture_ms={} instantiate_ms={} bytes={} free_delta={} "
                           "steps/s={:.2f} snapshot_us={:.3f} overlap={}/90 ({:.4f}ms)\n",
      stats.captures, stats.replays[0], stats.replays[1], stats.capture_ms, stats.instantiate_ms,
      stats.device_bytes, std::int64_t(stats.free_before) - std::int64_t(stats.free_after), rate,
      snapshot_ms * 1000 / (steps - 10), overlaps, overlap_ms);
}

void compiled_run(Device device, ExecutionMode mode, const Workload& spec,
                  std::span<const Batch> data, const Reference& expected, bool timed = false) {
  auto& rt = host::HostRuntime::instance();
  auto consumer = rt.create_stream(device);
  std::vector<Tensor> history;
  history.reserve(steps);
  std::optional<Tensor> weights;
  {
    Tape trace(device);
    auto [loss, update] = spec.step(trace, spec.initial());
    auto entry = std::move(trace).finish({loss}, mode);
    entry.reserve_results(steps);
    if (timed) entry.start_timing(steps);
    auto before = entry.stats();
    auto waits = rt.host_syncs();
    for (const auto& args : data) {
      auto results = entry.run(args);
      // Even steps keep only a view; the original wrapper dies before the next submission.
      history.push_back(history.size() % 2 ? results[0].view(TensorShape::from({1})) : results[0]);
    }
    check(rt.host_syncs() == waits, "host wait during submission");
    auto stats = entry.stats();
    check(entry.compile_count() == 1 && before.captures == stats.captures, "recompile or recapture");
    check(before.frames == stats.frames, "steady-state frame allocation");
    if (device.is_cuda()) {
      const bool dual = mode == ExecutionMode::captured_graph;
      check(stats.captures == (dual ? 2 : 1) && stats.replays[0] == (dual ? 50 : 100) &&
            stats.replays[1] == (dual ? 50 : 0), "incorrect replay count");
      // Issue cross-stream consumers before the explicit timing barrier.
      for (auto& old : history) old = old.copy(Device::cpu(), consumer);
      if (timed) report(stats, entry.timeline());
    }
    weights = entry.parameter(0);
  }
  for (std::size_t i = 0; i < steps; ++i)
    check(history[i].item() == expected.losses[i], "historical loss differs from eager");
  check(weights->values() == expected.weights, "final parameters differ from eager");
  std::cout << "100 losses and final weights match eager; compile=1 host_syncs=0" << std::endl;
}

void test(Device device) {
  const auto spec = device.is_cuda()
                        ? Workload{TensorShape::from({256, 64}), TensorShape::from({64, 64})}
                        : Workload{TensorShape::from({32, 16}), TensorShape::from({16, 16})};
  auto data = spec.data(device);
  auto expected = eager_run(device, spec, data);
  compiled_run(device, ExecutionMode::captured_graph, spec, data, expected);
  if (device.is_cuda()) {
    compiled_run(device, ExecutionMode::single_graph, spec, data, expected, true);
    compiled_run(device, ExecutionMode::captured_graph, spec, data, expected, true);
  }
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? Device::cpu() : Device::cuda();
  if (!host::HostRuntime::instance().available(device)) return 77;
  test(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
