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

api::Tensor make(std::initializer_list<Extent> shape, std::span<const float> vals, Device d,
                 bool grad = false) {
  return api::Tensor(frontend::Tensor::from(TensorShape::from(shape), vals, d), grad);
}

api::Tensor vec(std::span<const float> vals, Device d) {
  return api::Tensor(frontend::Tensor::from_1d(vals, d));
}

void retrace_after_throw(Device d) {
  auto x = make({1, 2}, std::array{1.f, 2.f}, d);
  auto w = make({2, 1}, std::array{3.f, -1.f}, d, true);
  api::Compiled fn;
  rejects("throwing trace callback", [&] {
    fn.trace({x}, [&](std::vector<api::Tensor> args) -> std::vector<api::Tensor> {
      auto y = api::linear(args[0], w);
      y.backward();
      throw std::runtime_error("boom during trace");
    });
  });
  check(fn.compile_count() == 0, "failed trace incremented compile_count");
  check(!w.grad().has_value(), "failed trace leaked gradient onto leaf");

  fn.trace({x}, [&](std::vector<api::Tensor> args) {
    return std::vector{api::linear(args[0], w)};
  });
  check(fn.compile_count() == 1, "retrace after throw did not compile once");
  check(fn.run({x}).at(0).data().item() == 1.f, "wrong output after retrace");
}

void symbol_escape(Device d) {
  auto x = make({1, 2}, std::array{1.f, 2.f}, d, true);
  auto w = make({2, 1}, std::array{3.f, -1.f}, d, true);
  std::optional<api::Tensor> escaped_arg, escaped_mid;
  api::Compiled fn;
  fn.trace({x}, [&](std::vector<api::Tensor> args) {
    escaped_arg = args[0];
    escaped_mid = api::linear(args[0], w);
    return std::vector{*escaped_mid};
  });
  auto probe = make({1, 1}, std::array{1.f}, d);
  rejects("escaped arg data()", [&] { (void)escaped_arg->data(); });
  rejects("escaped mid data()", [&] { (void)escaped_mid->data(); });
  rejects("escaped mid lhs op", [&] { (void)api::add(*escaped_mid, probe); });
  rejects("escaped mid rhs op", [&] { (void)api::add(probe, *escaped_mid); });
  rejects("escaped mid backward", [&] { escaped_mid->backward(); });
  rejects("escaped mid grad", [&] { (void)escaped_mid->grad(); });
  rejects("escaped mid view", [&] { (void)escaped_mid->view({1}); });
}

void eager_shared_leaf_branches(Device d) {
  auto w = make({2, 1}, std::array{1.f, -2.f}, d, true);
  auto x1 = make({1, 2}, std::array{3.f, 4.f}, d);
  auto x2 = make({1, 2}, std::array{-1.f, 5.f}, d);
  auto bias = make({1, 1}, std::array{2.f}, d);
  auto a = api::linear(x1, w);
  auto b = api::linear(x2, w);
  // Leaf first, eager symbol second must bind onto the symbol's tape.
  auto loss = api::add(bias, api::add(a, b));
  loss.backward();
  auto g = w.grad().value().data().values();
  check(g == std::vector{2.f, 9.f}, "shared leaf eager branches accumulated wrong gradient");
  // Consumed eager loss released its tape and rejects a second backward.
  rejects("second backward on consumed eager loss", [&] { loss.backward(); });
}

void eager_held_loss_across_steps(Device d) {
  auto x = make({1, 1}, std::array{2.f}, d);
  auto y = make({1, 1}, std::array{6.f}, d);
  auto w = make({1, 1}, std::array{0.f}, d, true);
  api::Optimizer opt({{{w}, vec(std::array{0.0625f}, d)}});
  std::vector<api::Tensor> held;
  float ref_w = 0.f;
  for (int step = 0; step < 6; ++step) {
    opt.zero_grad();
    auto loss = api::mse_loss(api::linear(x, w), y);
    loss.backward();
    opt.step();
    held.push_back(loss);
    const float expected_loss = (2.f * ref_w - 6.f) * (2.f * ref_w - 6.f);
    check(std::abs(held.back().data().item() - expected_loss) < 1e-5f, "eager step loss mismatch");
    ref_w -= 0.0625f * 4.f * (2.f * ref_w - 6.f);
  }
  check(std::abs(held.front().data().item() - 36.f) < 1e-5f, "held step-0 loss mutated");
  check(std::abs(w.data().item() - ref_w) < 1e-5f, "weight drifted while holding old losses");
}

void external_mutation_and_exports(Device d) {
  auto x = make({1, 1}, std::array{2.f}, d, true);
  auto w = make({1, 1}, std::array{3.f}, d, true);
  api::Compiled grad_only;
  grad_only.trace({x}, [&](std::vector<api::Tensor> args) {
    w.zero_grad();
    auto loss = api::mul(args[0], w);
    loss.backward();
    return std::vector{loss};
  });
  auto out1 = grad_only.run({x}).at(0);
  auto v1 = out1.view({1});
  check(x.grad().value().data().item() == 3.f, "missing exported input gradient");
  check(w.grad().value().data().item() == 2.f, "missing exported unconsumed weight gradient");

  auto x2 = make({1, 1}, std::array{-4.f}, d, true);
  auto out2 = grad_only.run({x2}).at(0);
  check(v1.data().item() == 6.f && out2.data().item() == -12.f, "historical view changed");
  check(w.grad().value().data().item() == -4.f, "unconsumed gradient did not refresh");

  // Mutate w externally through an eager optimizer step; old compiled plan must reject.
  api::Optimizer external({{{w}, vec(std::array{0.5f}, d)}});
  external.step();
  const float updated = w.data().item();
  rejects("stale compiled plan after external weight mutation", [&] { (void)grad_only.run({x}); });
  check(w.data().item() == updated, "rejected run modified weight");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? Device::cpu() : Device::cuda();
  if (!host::HostRuntime::instance().available(device)) return 77;
  retrace_after_throw(device);
  symbol_escape(device);
  eager_shared_leaf_branches(device);
  eager_held_loss_across_steps(device);
  external_mutation_and_exports(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
