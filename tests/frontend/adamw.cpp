#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.frontend;

using namespace tilefusion;
using namespace tilefusion::frontend;

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void rejects(std::string_view what, auto f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(std::format("accepted {}", what));
}

void near(double actual, double expected, int step, std::string_view name, std::size_t i = 0) {
  if (!(std::abs(actual - expected) <= 4e-6 * (1 + std::abs(expected))))
    throw std::runtime_error(std::format("step {} {}[{}]: {} vs {}", step, name, i, actual, expected));
}

// Never feed rounded weights, moments or correction factors back from the graph.
struct Reference {
  double p, m = 0, v = 0;

  void update(double g, double lr, int step, AdamWOptions a) {
    m = a.beta1 * m + (1 - a.beta1) * g;
    v = a.beta2 * v + (1 - a.beta2) * g * g;
    const double mean = m / (1 - std::pow(a.beta1, step));
    const double variance = v / (1 - std::pow(a.beta2, step));
    p = (1 - lr * a.weight_decay) * p - lr * mean / (std::sqrt(variance) + a.eps);
  }
};

Tensor rate(float value, Device device) {
  return Tensor::from_1d(std::array{value}, device);
}

void check_clock(const AdamW& opt, const Tensor& lr, int step, Device device) {
  const auto count = opt.step_count();
  check(count.storage().device() == device && count.numel() == 1 && count.item() == float(step),
        "wrong shared step count");
  check(opt.lr().rank() == 1 && opt.lr().numel() == 1 && opt.lr().storage().device() == device &&
        opt.lr().storage().data() == lr.storage().data(), "lost current learning rate");
}

std::vector<float> samples(TensorShape shape, int step, int offset) {
  std::vector<float> values(shape.numel());
  int phase = (11 * step + offset) % 127;
  for (auto& x : values) {
    x = (phase - 63) / 64.0f;
    phase = (phase + 29) % 127;
  }
  return values;
}

void trajectory(Device device) {
  constexpr AdamWOptions options{.beta1 = 0.82, .beta2 = 0.967, .eps = 0.003, .weight_decay = 0.18};
  const auto w = TensorShape::from({3, 5}), b = TensorShape::from({5});
  const auto weights = samples(w, 0, 7), bias = samples(b, 0, 91);
  Tape tape(device);
  // Optimizer indices follow the supplied pairs, not the tape registration order.
  auto q = tape.parameter("bias", Tensor::from(b, bias));
  auto dp = tape.input("dw", w);
  auto p = tape.parameter("weight", Tensor::from(w, weights));
  auto dq = tape.input("db", b);
  const std::map<int, float> changes{{14, 0.007f}, {39, 0.0f}, {46, 0.031f}};
  float lr = 0.021f;
  auto current = rate(lr, device);
  AdamW opt(std::move(tape), {{p, dp}, {q, dq}}, current, options);
  check_clock(opt, current, 0, device);
  std::array<std::vector<Reference>, 2> refs;
  for (float x : weights) refs[0].push_back({x});
  for (float x : bias) refs[1].push_back({x});
  std::array previous{weights, bias};

  for (int step = 1; step <= 100; ++step) {
    auto dw = samples(w, step, 13), db = samples(b, step, 87);
    dw.front() = 0;  // Pure decoupled decay, even at t=1 with zero variance.
    auto args = std::array{Tensor::from(w, dw, device), Tensor::from(b, db, device)};
    std::optional<Tensor> replacement;
    if (auto it = changes.find(step); it != changes.end()) {
      lr = it->second;
      current = rate(lr, device);
      replacement = current;
    }
    const auto waits = host::HostRuntime::instance().host_syncs();
    auto outputs = opt.step(args, replacement);
    check(outputs.empty(), "private optimizer state escaped");
    if (device.is_cuda())
      check(host::HostRuntime::instance().host_syncs() == waits, "host wait during AdamW step");
    check_clock(opt, current, step, device);
    check(opt.lr().item() == lr, "wrong learning rate value");

    auto verify = [&](std::size_t index, TensorShape shape, std::span<const float> grad) {
      auto weight = opt.weight(index), first = opt.first_moment(index), second = opt.second_moment(index);
      for (const auto* t : {&weight, &first, &second})
        check(t->shape() == shape && t->storage().device() == device, "wrong state shape or device");
      auto actual = weight.values(), m = first.values(), v = second.values();
      if (lr == 0) check(actual == previous[index], "zero learning rate changed a weight");
      for (std::size_t i = 0; i < grad.size(); ++i) {
        auto& ref = refs[index][i];
        ref.update(grad[i], lr, step, options);
        near(actual[i], ref.p, step, index ? "bias" : "weight", i);
        near(m[i], ref.m, step, index ? "bias.m" : "weight.m", i);
        near(v[i], ref.v, step, index ? "bias.v" : "weight.v", i);
      }
      previous[index] = std::move(actual);
    };
    verify(0, w, dw);
    verify(1, b, db);
  }
  check(opt.compile_count() == 1, "recompiled dynamic AdamW");
  if (device.is_cuda()) {
    const auto stats = opt.stats();
    check(stats.captures == 2 && stats.replays[0] == 50 && stats.replays[1] == 50,
          "expected two CUDA graphs with 50 replays each");
  }
}

void loss_and_snapshots(Device device) {
  constexpr float initial = -0.75f, target = 0.5f;
  auto make_optimizer = [&](Tensor lr) {
    Tape tape(device);
    auto p = tape.parameter("p", Tensor::scalar(initial));
    auto loss = tape.mse(p, tape.full(TensorShape::scalar(), target));
    auto grad = tape.gradients(loss, std::array{p}).front();
    return AdamW(std::move(tape), {{p, grad}}, lr, {}, {loss, grad, p});
  };
  auto matrix = Tensor::from(TensorShape::from({1, 1}), std::array{0.4f}, device);
  auto pair = Tensor::from_1d(std::array{0.2f, 0.3f}, device);
  rejects("matrix lr at construction", [&] { (void)make_optimizer(matrix); });
  rejects("two-element lr at construction", [&] { (void)make_optimizer(pair); });

  auto original = rate(0.02f, device), next = rate(0.05f, device);
  auto opt = make_optimizer(original);
  auto first = opt.step();
  auto weight = opt.weight(0), m = opt.first_moment(0), v = opt.second_moment(0);
  auto count = opt.step_count();
  rejects("matrix lr", [&] { (void)opt.step(matrix); });
  rejects("two-element lr", [&] { (void)opt.step(pair); });
  // A valid replacement must not stick if an unrelated input check fails.
  rejects("extra input", [&] { (void)opt.step(std::array{matrix}, next); });
  check_clock(opt, original, 1, device);
  check(opt.weight(0).item() == weight.item() && opt.first_moment(0).item() == m.item() &&
        opt.second_moment(0).item() == v.item(), "failed step corrupted state");

  auto second = opt.step();
  auto third = opt.step(next);
  auto fourth = opt.step();
  check_clock(opt, next, 4, device);
  check(opt.compile_count() == 1, "recompiled loss graph");

  // Read retained outputs only after both graph slots have been reused.
  Reference ref{initial};
  auto verify = [&](const std::vector<Tensor>& outputs, int step, float lr) {
    check(outputs.size() == 3, "wrong public output count");
    const double residual = ref.p - target;
    near(outputs[0].item(), residual * residual, step, "loss");
    near(outputs[1].item(), 2 * residual, step, "gradient");
    near(outputs[2].item(), ref.p, step, "pre-update weight");
    ref.update(2 * residual, lr, step, {});
  };
  verify(first, 1, 0.02f);
  check(count.item() == 1, "step snapshot changed");
  near(weight.item(), ref.p, 1, "saved weight");
  near(m.item(), ref.m, 1, "saved m");
  near(v.item(), ref.v, 1, "saved v");
  verify(second, 2, 0.02f);
  verify(third, 3, 0.05f);
  verify(fourth, 4, 0.05f);
  near(opt.weight(0).item(), ref.p, 4, "final weight");
  near(opt.first_moment(0).item(), ref.m, 4, "final m");
  near(opt.second_moment(0).item(), ref.v, 4, "final v");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? Device::cpu() : Device::cuda();
  if (!host::HostRuntime::instance().available(device)) return 77;
  trajectory(device);
  loss_and_snapshots(device);
  std::cout << "AdamW: 100 steps, two parameters, dynamic lr, MSE backward and snapshots OK\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
