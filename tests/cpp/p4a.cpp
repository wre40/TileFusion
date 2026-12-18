#include <tilefusion/tilefusion.hpp>

import std;

namespace tf = tilefusion;

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void train(const tf::Tensor& x, tf::Device device) {
  // y = 2*x0 - 3*x1 + 1. The two features and the constant column are
  // orthogonal, so SGD at lr=1/4 halves every parameter error per step.
  auto y = tf::tensor({4, 1}, std::array{2.f, -4.f, 6.f, 0.f}, device);
  std::vector inputs{x, y};
  tf::nn::Linear model(2, 1, device);
  model.weight = tf::nn::Parameter({2, 1}, std::array{0.f, 0.f}, device);
  auto opt = tf::optim::SGD(model.parameters(), 0.25f);
  auto step = tf::compile(inputs, [&](const auto& batch) {
    opt.zero_grad();
    auto loss = tf::mse_loss(model(batch[0]), batch[1]);
    loss.backward();
    opt.step();
    return std::vector{loss};
  });
  check(model.weight.data().values() == std::vector{0.f, 0.f}, "trace executed a training step");

  constexpr float first = 14;  // 2² + (-3)² + 1²
  constexpr int steps = 12;
  std::vector<tf::Tensor> losses;
  for (int i = 0; i < steps; ++i) losses.push_back(step.run(inputs).at(0));
  check(step.compile_count() == 1, "recompiled the training step");
  const auto hw = tf::host::HostRuntime::instance().profile(device);
  const bool tf32 = hw.cuda && hw.cuda->tf32;
  for (int i = 0; i < steps; ++i) {
    const float expected = first / (1u << (2 * i));
    const float tol = tf32 ? (1e-3f * expected + 5e-5f) : (1e-5f * expected + 1e-7f);
    check(std::abs(losses[i].data().item() - expected) <= tol,
          "wrong compiled SGD loss trajectory");
  }
  auto w = model.weight.data().values();
  const float w_tol = tf32 ? 5e-3f : 1e-3f;
  check(std::abs(w[0] - 2) < w_tol && std::abs(w[1] + 3) < w_tol &&
        std::abs(model.bias.value().data().item() - 1) < w_tol, "model did not converge");
  std::cout << "compiled SGD MSE: " << first << " -> " << losses.back().data().item() << '\n';
}

void layers(const tf::Tensor& x, tf::Device device) {
  auto img = x.view({1, 2, 2, 2});
  tf::nn::Sequential model(tf::nn::Conv2d(2, 2, 1, {}, false, device),
                           tf::nn::GroupNorm(1, 2, device));
  auto params = model.parameters();
  check(params.size() == 3, "missing nested parameters");
  auto opt = tf::optim::AdamW(params);
  auto zeros = tf::tensor({1, 2, 2, 2}, std::array<float, 8>{}, device);
  auto loss = tf::mse_loss(model(img), zeros);
  loss.backward();
  for (const auto& p : params) check(p.grad().has_value(), "missing gradient");
  opt.step();
  check(tf::mse_loss(model(img), zeros).data().item() < loss.data().item(), "AdamW update");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? tf::Device::cpu() : tf::Device::cuda();
  if (!tf::host::HostRuntime::instance().available(device)) return 77;
  auto x = tf::tensor({4, 2}, std::array{-1.f, -1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f}, device);
  train(x, device);
  layers(x, device);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
