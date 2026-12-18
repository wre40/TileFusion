#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.api;

using namespace tilefusion;

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void rejects(std::string_view what, auto&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(std::format("accepted {}", what));
}

void near(double actual, double expected, const char* what) {
  if (!(std::abs(actual - expected) <= 5e-6 * (1 + std::abs(expected))))
    throw std::runtime_error(std::format("{}: {} vs {}", what, actual, expected));
}

api::Tensor scalar(float v, Device d, bool grad = false) {
  return api::Tensor(frontend::Tensor::scalar(v, d), grad);
}

api::Tensor vec(std::span<const float> vals, Device d) {
  return api::Tensor(frontend::Tensor::from_1d(vals, d));
}

struct AdamWRef {
  double p, m = 0, v = 0;

  void step(double g, double lr, int t, AdamWOptions o) {
    m = o.beta1 * m + (1 - o.beta1) * g;
    v = o.beta2 * v + (1 - o.beta2) * g * g;
    double mh = m / (1 - std::pow(o.beta1, t));
    double vh = v / (1 - std::pow(o.beta2, t));
    p = (1 - lr * o.weight_decay) * p - lr * mh / (std::sqrt(vh) + o.eps);
  }
};

void grouped_adamw_zero_lr_and_failure(Device d) {
  constexpr AdamWOptions opts{.beta1 = 0.8, .beta2 = 0.95, .eps = 0.01, .weight_decay = 0.1};
  auto p = scalar(1.5f, d, true);
  auto q = scalar(-2.0f, d, true);
  api::Optimizer opt({{{p}, vec(std::array{0.1f}, d)}, {{q}, vec(std::array{0.05f}, d)}}, opts);

  api::Compiled step;
  auto g0 = scalar(1.f, d), lr0 = vec(std::array{0.1f, 0.05f}, d);
  step.trace({g0, lr0}, [&](std::vector<api::Tensor> args) {
    opt.zero_grad();
    auto loss = api::add(api::mul(p, args[0]), api::mul(q, args[0]));
    loss.backward();
    opt.step(args[1]);
    return std::vector{loss};
  });

  AdamWRef rp{1.5}, rq{-2.0};
  const std::array<std::tuple<float, float, float>, 4> schedule{{
      {2.0f, 0.1f, 0.0f},   // Group 1 frozen at lr=0, but moments + clock advance.
      {-1.0f, 0.0f, 0.2f},  // Group 0 frozen at lr=0, group 1 uses advanced moments.
      {0.5f, 0.05f, 0.1f},
      {1.5f, 0.05f, 0.1f},
  }};
  for (std::size_t i = 0; i < schedule.size(); ++i) {
    auto [g, lr_p, lr_q] = schedule[i];
    const float prev_p = p.data().item(), prev_q = q.data().item();
    if (i == 1) {
      const auto saved_lr = opt.lr().data().values();
      rejects("wrong lr vector length", [&] { (void)step.run({scalar(g, d), vec(std::array{0.3f}, d)}); });
      rejects("wrong grad shape with valid lr", [&] {
        auto bad = api::Tensor(frontend::Tensor::from(TensorShape::from({1, 2}), std::array{1.f, 2.f}, d));
        (void)step.run({bad, vec(std::array{0.3f, 0.4f}, d)});
      });
      check(opt.lr().data().values() == saved_lr, "failed run replaced held lr");
      check(p.data().item() == prev_p && q.data().item() == prev_q, "failed run altered weights");
    }
    (void)step.run({scalar(g, d), vec(std::array{lr_p, lr_q}, d)});
    if (lr_p == 0.f) check(p.data().item() == prev_p, "zero lr altered group 0 weight");
    if (lr_q == 0.f) check(q.data().item() == prev_q, "zero lr altered group 1 weight");
    rp.step(g, lr_p, int(i + 1), opts);
    rq.step(g, lr_q, int(i + 1), opts);
    near(p.data().item(), rp.p, "group 0 weight");
    near(q.data().item(), rq.p, "group 1 weight");
    auto held = opt.lr().data().values();
    check(held == std::vector{lr_p, lr_q}, "held grouped lr mismatch");
  }
  check(step.compile_count() == 1, "grouped AdamW recompiled");
}

void eager_failure_preserves_rate(Device d) {
  auto p = scalar(1.f, d, true);
  api::Optimizer opt({{{p}, vec(std::array{0.25f}, d)}});
  // Missing gradient must fail without replacing held lr.
  rejects("step without gradient", [&] { opt.step(vec(std::array{0.5f}, d)); });
  check(opt.lr().data().item() == 0.25f, "failed eager step replaced lr");
  check(p.data().item() == 1.f, "failed eager step changed parameter");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? Device::cpu() : Device::cuda();
  if (!host::HostRuntime::instance().available(device)) return 77;
  grouped_adamw_zero_lr_and_failure(device);
  eager_failure_preserves_rate(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
