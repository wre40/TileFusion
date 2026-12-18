#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.frontend;

using namespace tilefusion;
using namespace tilefusion::frontend;

namespace {

TensorShape shape() { return TensorShape::from({2, 4}); }
using State = std::array<Tensor, 4>;

std::array<ValueId, 3> emit(Tape& tape, AdamWParams options) {
  auto p = tape.input("weight", shape()), g = tape.input("grad", shape());
  auto m = tape.input("mean", shape()), v = tape.input("moment", shape());
  return tape.adamw_step(p, g, m, v, options);
}

void verify(const State& inputs, std::span<const Tensor> actual, AdamWParams a) {
  auto p = inputs[0].values(), g = inputs[1].values();
  auto m = inputs[2].values(), v = inputs[3].values();
  auto weights = actual[0].values(), means = actual[1].values(), moments = actual[2].values();
  auto check = [](double got, double ref) {
    if (!(std::abs(got - ref) <= 2e-6 * (1 + std::abs(ref))))
      throw std::runtime_error(std::format("AdamW: {} vs {}", got, ref));
  };
  for (std::size_t i = 0; i < p.size(); ++i) {
    double mean = a.beta1 * m[i] + (1 - a.beta1) * g[i];
    double moment = a.beta2 * v[i] + (1 - a.beta2) * g[i] * g[i];
    double mhat = mean / (1 - std::pow(a.beta1, a.step));
    double vhat = moment / (1 - std::pow(a.beta2, a.step));
    check(weights[i], (1 - a.lr * a.weight_decay) * p[i] - a.lr * mhat / (std::sqrt(vhat) + a.eps));
    check(means[i], mean);
    check(moments[i], moment);
  }
}

void run(Device device) {
  auto input = [](float scale) {
    std::vector<float> data(shape().numel());
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = scale * (i + 1);
    return Tensor::from(shape(), data);
  };
  State inputs{input(0.25f), input(-0.1f), input(0.07f), input(0.02f)};
  Eager eager(device);
  std::vector<CompiledEntry> entries;
  constexpr AdamWParams base{.lr = 0.03, .beta1 = 0.7, .beta2 = 0.85, .eps = 0.002,
                             .weight_decay = 0.2, .step = 7};
  auto decay = base, later = base, eps = base;
  decay.weight_decay = 0;
  later.step = 9;
  eps.eps = 0.05;
  // Keep every executable live: stale keys would alias both eager and artifact caches.
  for (auto options : {base, decay, later, eps, AdamWParams{}, base}) {
    Tape trace(device);
    auto outputs = emit(trace, options);
    entries.push_back(std::move(trace).finish({outputs.begin(), outputs.end()}, ExecutionMode::captured_graph));
    auto& entry = entries.back();
    if (!entry.last_ir_dump().graph.contains(std::format("weight_decay={}", options.weight_decay)))
      throw std::runtime_error("missing specialization in IR");
    verify(inputs, entry.run(inputs), options);
    Tape live(eager, inputs);
    auto [p, m, v] = emit(live, options);
    verify(inputs, std::array{live.read(p), live.read(m), live.read(v)}, options);
  }
  verify(inputs, entries.front().run(inputs), base);
  std::cout << "AdamW same shape, distinct decay/step/epsilon, three outputs, eager and trace OK\n";
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? Device::cpu() : Device::cuda();
  if (!host::HostRuntime::instance().available(device)) return 77;
  run(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
