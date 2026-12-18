#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.frontend;

using namespace tilefusion;
using namespace tilefusion::frontend;

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void trajectory(Device device) {
  constexpr int m = 32, n = 16, k = 16;
  std::vector<float> x(m*k), truth(k*n), y(m*n);
  for (unsigned i = 0; i < m; ++i)
    for (unsigned h = 0; h < k; ++h) x[i*k+h] = std::popcount(i & h) % 2 ? -1 : 1;
  for (int i = 0; i < k*n; ++i) truth[i] = ((i*13 + i/n*3) % 9 - 4) / 32.0f;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      for (int h = 0; h < k; ++h) y[i*n+j] += x[i*k+h] * truth[h*n+j];

  const auto mk = TensorShape::from({m, k}), kn = TensorShape::from({k, n}),
             mn = TensorShape::from({m, n}), sc = TensorShape::scalar();
  auto initial = Tensor::from(kn, std::vector<float>(k*n));
  Tape t(device);
  auto a = t.input("x", mk);
  auto w = t.parameter("weight", initial);
  auto target = t.input("y", mn);
  auto lr = t.input("lr", sc);
  auto loss = t.mse(t.linear(a, w), target);
  auto grad = t.gradients(loss, std::array{w}).front();
  t.sgd(w, grad, lr);
  auto entry = std::move(t).finish({loss}, ExecutionMode::captured_graph);
  auto args = std::array{Tensor::from(mk, x), Tensor::from(mn, y), Tensor::scalar(4.0f)};
  constexpr double first = 0.10382080078125;
  auto previous = entry.parameter(0);
  for (int step = 0; step < 5; ++step) {
    if (step == 4) args[2] = Tensor::scalar(0.0f);
    auto outputs = entry.run(args);
    check(outputs.size() == 1 && outputs.front().rank() == 0, "expected 0-D scalar loss");
    float actual = outputs.front().item();
    std::cout << std::setprecision(16) << "MSE=" << actual << std::endl;
    check(actual == std::ldexp(first, -2*step), "incorrect loss");
    auto weights = entry.parameter(0);
    auto old = previous.values(), now = weights.values();
    for (int i = 0; i < k*n; ++i) {
      check(old[i] == truth[i] * (1 - std::ldexp(1.0, -step)), "previous snapshot changed");
      check(now[i] == truth[i] * (1 - std::ldexp(1.0, -std::min(step+1, 4))), "SGD update");
    }
    previous = weights;
  }
  check(initial.values() == std::vector<float>(k*n), "parameter aliases initializer");
  check(entry.compile_count() == 1, "recompiled step");
}

void clipping(Device device) {
  Tape t(device);
  const auto sc = TensorShape::scalar();
  auto zero = Tensor::scalar(0.0f);
  auto p = t.parameter("p", zero), q = t.parameter("q", zero);
  auto x = t.input("a", sc), y = t.input("b", sc);
  auto loss = t.add(t.mul(p, x), t.mul(q, y));
  auto grads = t.clip_grad_norm(t.gradients(loss, std::array{p, q}), 2.5f);
  auto one = t.full(sc, 1);
  t.sgd(p, grads[0], one);
  t.sgd(q, grads[1], one);
  auto entry = std::move(t).finish({loss}, ExecutionMode::captured_graph);
  auto run = [&](float a, float b, float expected_p, float expected_q) {
    (void)entry.run(std::array{Tensor::scalar(a), Tensor::scalar(b)});
    check(std::abs(entry.parameter(0).item() - expected_p) < 1e-5f, "clip p");
    check(std::abs(entry.parameter(1).item() - expected_q) < 1e-5f, "clip q");
  };
  run(3, 4, -1.5f, -2);
  run(1, -1, -2.5f, -1);
  run(0, 0, -2.5f, -1);
}

void test(Device device) {
  trajectory(device);
  clipping(device);
  std::cout << "verified all 256 weights and global clipping" << std::endl;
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
