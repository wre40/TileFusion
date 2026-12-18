#include <tilefusion/optim.hpp>
#include <tilefusion/tilefusion.hpp>

import std;

namespace tf = tilefusion;

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

// Mini ResNet-D covering Winograd 3x3 (+bias), depthwise 3x3, strided 3x3 im2col,
// 1x1 im2col, GroupNorm, MaxPool2d (overlapping), AvgPool2d, GlobalAvgPool2d, Linear + CE.
struct MiniResNet final : tf::nn::Module {
  static constexpr tf::Extent kBatch = 4, kH = 8, kW = 8, kIn = 2, kClasses = 4;

  tf::nn::Conv2d stem_conv;
  tf::nn::GroupNorm stem_gn;
  tf::nn::MaxPool2d stem_pool;

  tf::nn::Conv2d b1_dw, b1_wino;
  tf::nn::GroupNorm b1_gn1, b1_gn2;

  tf::nn::Conv2d b2_stride, b2_wino, b2_skip;
  tf::nn::GroupNorm b2_gn1, b2_gn2;
  tf::nn::AvgPool2d b2_avg;

  tf::nn::GlobalAvgPool2d gap;
  tf::nn::Linear head;

  explicit MiniResNet(tf::Device d)
      : stem_conv(kIn, 8, 3, {.stride = 1, .padding = 1}, true, d),
        stem_gn(2, 8, d),
        stem_pool({3, 3, 2, 1}),
        b1_dw(8, 8, 3, {.stride = 1, .padding = 1, .groups = 8}, false, d),
        b1_wino(8, 8, 3, {.stride = 1, .padding = 1}, true, d),
        b1_gn1(2, 8, d),
        b1_gn2(2, 8, d),
        b2_stride(8, 16, 3, {.stride = 2, .padding = 1}, false, d),
        b2_wino(16, 16, 3, {.stride = 1, .padding = 1}, true, d),
        b2_skip(8, 16, 1, {}, false, d),
        b2_gn1(4, 16, d),
        b2_gn2(4, 16, d),
        b2_avg({2, 2, 2, 0}),
        gap(),
        head(16, kClasses, d, true) {}

  tf::Tensor operator()(const tf::Tensor& x) const override {
    auto h = stem_pool(tf::relu(stem_gn(stem_conv(x))));
    auto r1 = b1_gn2(b1_wino(tf::relu(b1_gn1(b1_dw(h)))));
    h = tf::relu(tf::add(h, r1));
    auto main = b2_gn2(b2_wino(tf::relu(b2_gn1(b2_stride(h)))));
    auto skip = b2_skip(b2_avg(h));
    h = tf::relu(tf::add(main, skip));
    return head(gap(h));
  }

  std::vector<tf::Tensor> parameters() const override {
    std::vector<tf::Tensor> all;
    for (const tf::nn::Module* m :
         std::array<const tf::nn::Module*, 12>{&stem_conv, &stem_gn, &b1_dw, &b1_gn1, &b1_wino,
                                               &b1_gn2, &b2_stride, &b2_gn1, &b2_wino, &b2_gn2,
                                               &b2_skip, &head}) {
      auto p = m->parameters();
      all.insert(all.end(), p.begin(), p.end());
    }
    return tf::nn::deduplicate_parameters(all);
  }

  MiniResNet clone() const {
    MiniResNet copy(*this);
    auto dup = [](tf::Tensor& t) { t = tf::Tensor(t.data().copy(t.device()), true); };
    auto dup_opt = [&](std::optional<tf::Tensor>& t) { if (t) dup(*t); };
    for (auto* c : {&copy.stem_conv, &copy.b1_dw, &copy.b1_wino, &copy.b2_stride, &copy.b2_wino,
                    &copy.b2_skip}) {
      dup(c->weight);
      dup_opt(c->bias);
    }
    for (auto* g : {&copy.stem_gn, &copy.b1_gn1, &copy.b1_gn2, &copy.b2_gn1, &copy.b2_gn2}) {
      dup(g->weight);
      dup(g->bias);
    }
    dup(copy.head.weight);
    dup_opt(copy.head.bias);
    return copy;
  }
};

std::vector<float> synthetic_images() {
  std::vector<float> data(MiniResNet::kBatch * MiniResNet::kIn * MiniResNet::kH * MiniResNet::kW);
  for (int b = 0; b < MiniResNet::kBatch; ++b) {
    for (int y = 0; y < MiniResNet::kH; ++y) {
      for (int x = 0; x < MiniResNet::kW; ++x) {
        const std::size_t base0 = ((std::size_t(b) * 2 + 0) * 8 + y) * 8 + x;
        const std::size_t base1 = ((std::size_t(b) * 2 + 1) * 8 + y) * 8 + x;
        const float u = (x - 3.5f) / 3.5f, v = (y - 3.5f) / 3.5f;
        const float s0 = b == 0 ? (y < 4 ? 1.f : -1.f)
                       : b == 1 ? (x < 4 ? 1.f : -1.f)
                       : b == 2 ? (((x + y) & 1) ? 1.f : -1.f)
                                : (u * v > 0 ? 1.f : -1.f);
        data[base0] = s0 + 0.05f * u;
        data[base1] = (b & 1 ? -0.8f : 0.8f) * s0 + 0.05f * v;
      }
    }
  }
  return data;
}

void run_cv_e2e(tf::Device d) {
  auto images = tf::tensor({MiniResNet::kBatch, MiniResNet::kIn, MiniResNet::kH, MiniResNet::kW},
                           synthetic_images(), d);
  const std::array<std::int32_t, 4> label_vals{0, 1, 2, 3};
  auto labels = tf::tensor_i32(label_vals, d);

  MiniResNet eager_model(d);
  MiniResNet comp_model = eager_model.clone();
  auto eager_params = eager_model.parameters();
  auto comp_params = comp_model.parameters();
  auto eager_opt = tf::optim::AdamW(eager_params, 0.03f);
  auto comp_opt = tf::optim::AdamW(comp_params, 0.03f);

  constexpr int kParitySteps = 3, kTotalSteps = 30;
  auto compiled = tf::compile({images, labels}, [&](const auto& in) {
    comp_opt.zero_grad();
    auto loss = tf::cross_entropy_loss(comp_model(in[0]), in[1]);
    loss.backward();
    tf::clip_grad_norm_(comp_params, 2.0f);
    comp_opt.step();
    return std::vector{loss};
  });
  compiled.reserve_results(kTotalSteps);

  std::vector<tf::Tensor> history;
  history.reserve(kTotalSteps);
  for (int i = 0; i < kParitySteps; ++i) {
    eager_opt.zero_grad();
    auto eloss = tf::cross_entropy_loss(eager_model(images), labels);
    eloss.backward();
    tf::clip_grad_norm_(eager_params, 2.0f);
    eager_opt.step();
    auto closs = compiled.run({images, labels}).at(0);
    const float ev = eloss.data().item(), cv = closs.data().item();
    check(std::isfinite(ev) && std::abs(ev - cv) <= 5e-4f, "eager/compiled CV mismatch");
    history.push_back(std::move(closs));
  }

  const auto syncs_before = tf::host::HostRuntime::instance().host_syncs();
  for (int i = kParitySteps; i < kTotalSteps; ++i)
    history.push_back(compiled.run({images, labels}).at(0));
  check(tf::host::HostRuntime::instance().host_syncs() == syncs_before,
        "steady-state CV replays synced host");
  check(compiled.compile_count() == 1, "CV model compiled more than once");
  if (d.is_cuda()) {
    const auto st = compiled.stats();
    check(st.captures == 2 && st.replays == std::array<std::size_t, 2>{15, 15},
          "CV model did not use steady double-graph replay");
  }

  const float first_loss = history.front().data().item();
  const float last_loss = history.back().data().item();
  check(std::isfinite(last_loss) && last_loss < first_loss * 0.25f, "CV loss did not converge");
  auto preds = tf::argmax_rows(comp_model(images)).data().int_values();
  check(preds == std::vector<std::int32_t>({0, 1, 2, 3}), "CV predictions did not match labels");

  const auto& ir = compiled.last_ir_dump().graph;
  for (std::string_view tok : {"conv2d_winograd_3x3(", "conv2d_depthwise(", "conv2d_im2col(",
                               "spatial_unfold(", "row_max(", "argmax_rows(", "scatter_cols(",
                               "spatial_fold(", "avg_pool2d(", "avg_pool2d_bwd(", "permute(",
                               "reshape(", "log_softmax(", "gather_cols("})
    check(ir.find(tok) != std::string::npos, "missing expected op in CV IR");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? tf::Device::cpu() : tf::Device::cuda();
  if (!tf::host::HostRuntime::instance().available(device)) return 77;
  run_cv_e2e(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
