#include <tilefusion/nn/linear.hpp>
#include <tilefusion/nn/layers.hpp>
#include <tilefusion/optim.hpp>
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

struct TiedMLP final : tf::nn::Module {
  tf::nn::Linear a;
  tf::nn::Linear b;

  explicit TiedMLP(tf::Device d) : a(2, 2, d, true), b(2, 2, d, true) {
    b.weight = a.weight;
  }

  tf::Tensor operator()(const tf::Tensor& x) const override {
    return b(tf::silu(a(x)));
  }

  std::vector<tf::Tensor> parameters() const override {
    std::vector<tf::Tensor> all;
    for (const auto& p : a.parameters()) all.push_back(p);
    for (const auto& p : b.parameters()) all.push_back(p);
    return tf::nn::deduplicate_parameters(all);
  }
};

void shared_weights_and_groups(tf::Device d) {
  TiedMLP mlp(d);
  check(mlp.a.weight.id() == mlp.b.weight.id(), "shared leaf copies must report equal id");
  check(mlp.a.weight.id() != mlp.a.weight.detach().id(), "detach must produce a distinct leaf id");

  auto params = mlp.parameters();
  check(params.size() == 3, "tied MLP should deduplicate to 3 parameters");
  check(params[0].id() == mlp.a.weight.id() && params[1].id() == mlp.a.bias->id() &&
            params[2].id() == mlp.b.bias->id(),
        "parameter traversal order mismatch");

  // Sequential must also deduplicate shared weights automatically.
  tf::nn::Linear l1(2, 2, d, false), l2(2, 2, d, false);
  l2.weight = l1.weight;
  tf::nn::Sequential seq(std::move(l1), std::move(l2));
  check(seq.parameters().size() == 1, "Sequential did not deduplicate shared weight");

  // Duplicate parameter across optimizer groups must fail explicitly.
  rejects("duplicate leaf across groups", [&] {
    (void)tf::api::Optimizer({tf::optim::group({mlp.a.weight}, 0.1f),
                              tf::optim::group({mlp.b.weight}, 0.05f)});
  });

  auto opt = tf::optim::AdamW(params, 0.0625f);
  auto x = tf::tensor({2, 2}, std::array{1.f, -0.5f, 0.25f, 0.75f}, d);
  auto y = tf::tensor({2, 2}, std::array{0.5f, 0.25f, -0.5f, 1.f}, d);
  auto step = tf::compile({x, y}, [&](const auto& in) {
    opt.zero_grad();
    auto loss = tf::mse_loss(mlp(in[0]), in[1]);
    loss.backward();
    opt.step();
    return std::vector{loss};
  });
  const float first = step.run({x, y}).at(0).data().item();
  float last = first;
  for (int i = 0; i < 10; ++i) last = step.run({x, y}).at(0).data().item();
  check(step.compile_count() == 1, "tied MLP step recompiled");
  check(last < first, "tied MLP did not reduce loss");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? tf::Device::cpu() : tf::Device::cuda();
  if (!tf::host::HostRuntime::instance().available(device)) return 77;
  shared_weights_and_groups(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
