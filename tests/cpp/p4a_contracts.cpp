#include <tilefusion/tilefusion.hpp>

import std;

namespace tf = tilefusion;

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

void unconsumed_grad_and_external_mutation(tf::Device d) {
  auto x = tf::tensor({1, 2}, std::array{2.f, -3.f}, d, true);
  auto w = tf::nn::Parameter({2, 1}, std::array{4.f, 5.f}, d);
  auto step = tf::compile({x}, [&](const auto& in) {
    w.zero_grad();
    auto loss = tf::linear(in[0], w);
    loss.backward();
    return std::vector{loss};
  });
  auto out = step.run({x}).at(0);
  check(out.data().item() == -7.f, "forward value mismatch");
  check(x.grad().value().data().values() == std::vector{4.f, 5.f}, "exported input grad mismatch");
  check(w.grad().value().data().values() == std::vector{2.f, -3.f}, "exported weight grad mismatch");

  auto opt = tf::optim::SGD({w}, 0.5f);
  opt.step();
  rejects("stale compiled step after external weight update", [&] { (void)step.run({x}); });
}

void grouped_lr_failure_keeps_rate(tf::Device d) {
  auto p = tf::nn::Parameter({1, 1}, std::array{1.f}, d);
  auto q = tf::nn::Parameter({1, 1}, std::array{2.f}, d);
  tf::api::Optimizer opt({tf::optim::group({p}, 0.5f), tf::optim::group({q}, 0.25f)});
  auto bad_lr = tf::Tensor(tf::frontend::Tensor::from_1d(std::array{0.1f, 0.2f, 0.3f}, d));
  rejects("mismatched group lr vector", [&] { opt.step(bad_lr); });
  check(opt.lr().data().values() == std::vector{0.5f, 0.25f}, "failed step mutated group lr");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? tf::Device::cpu() : tf::Device::cuda();
  if (!tf::host::HostRuntime::instance().available(device)) return 77;
  unconsumed_grad_and_external_mutation(device);
  grouped_lr_failure_keeps_rate(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
