#include "pce_oracle.hpp"

import tilefusion.plan;

using namespace tilefusion;

namespace {

using std::size_t;

const common::HardwareProfile hw{
    .target = common::HardwareTarget::cpu,
    .num_units = 8,
    .peak_dot_flops_s = 1e12,
    .peak_vec_flops_s = 5e11,
    .mem_bw_bytes_s = 64e9,
    .onchip_budget_bytes = 32768,
};

std::vector<float> make_data(size_t n, int seed) {
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i)
    out[i] = static_cast<float>(std::sin(0.31 * i + seed) + 0.25 * std::cos(0.19 * i * seed));
  return out;
}

std::vector<float> execute_plan(const CompiledPlan& plan, std::span<const pce::Input> inputs) {
  std::vector<std::vector<float>> bufs(plan.arena.buffers.size());
  size_t in_idx = 0;
  for (size_t i = 0; i < plan.graph.values().size(); ++i) {
    const auto elems = plan.arena.buffers[i].bytes / sizeof(float);
    if (std::holds_alternative<Input>(plan.graph.values()[i].definition)) {
      bufs[i].assign(inputs[in_idx].begin(), inputs[in_idx].end());
      ++in_idx;
    } else {
      bufs[i].resize(elems);
    }
  }
  for (size_t i = plan.graph.values().size(); i < bufs.size(); ++i)
    bufs[i].resize(plan.arena.buffers[i].bytes / sizeof(float));
  for (const auto& c : plan.constants) bufs[c.buffer] = c.values;

  for (const auto& step : plan.steps) {
    const auto& k = std::get<ScheduledKernel>(step.action);
    std::vector<pce::Input> step_in;
    for (auto id : step.inputs) step_in.emplace_back(bufs[id]);
    const pce::Dimensions dims{
        {"M", k.shape.m}, {"N", k.shape.n}, {"K", k.shape.k},
        {"H", k.shape.n / 2}, {"B", k.shape.batch},
    };
    auto out = pce::run_oracle(k.kernel, dims, step_in);
    for (size_t j = 0; j < step.outputs.size(); ++j) bufs[step.outputs[j]] = std::move(out[j]);
  }
  return bufs[plan.graph.outputs().front().index()];
}

void check_near(std::string_view label, std::span<const float> actual,
                std::span<const double> expected, double tol = 1e-5) {
  if (actual.size() != expected.size()) throw std::runtime_error(std::string(label) + ": size");
  for (size_t i = 0; i < actual.size(); ++i) {
    if (!(std::abs(actual[i] - expected[i]) <= tol * (1 + std::abs(expected[i]))))
      throw std::runtime_error(std::format("{}[{}]: {} vs {}", label, i, actual[i], expected[i]));
  }
}

std::vector<double> ref_conv2d(std::span<const float> x, std::span<const float> w,
                               const ConvGeometry& g) {
  const auto [oh, ow] = g.output_hw();
  std::vector<double> y(static_cast<size_t>(oh * ow) * g.cout, 0.0);
  const auto cpg = g.cin / static_cast<size_t>(g.groups);
  const auto opg = g.cout / static_cast<size_t>(g.groups);
  for (std::int64_t r = 0; r < oh; ++r)
    for (std::int64_t c = 0; c < ow; ++c)
      for (size_t o = 0; o < g.cout; ++o) {
        const size_t grp = o / opg;
        double sum = 0;
        for (std::int64_t kr = 0; kr < g.kh; ++kr)
          for (std::int64_t kc = 0; kc < g.kw; ++kc) {
            const auto ih = r * g.stride + kr - g.padding;
            const auto iw = c * g.stride + kc - g.padding;
            if (ih < 0 || ih >= g.height || iw < 0 || iw >= g.width) continue;
            for (size_t ci = 0; ci < cpg; ++ci) {
              const auto x_idx = static_cast<size_t>((ih * g.width + iw)) * g.cin + grp * cpg + ci;
              const auto w_idx = (static_cast<size_t>(kr * g.kw + kc) * cpg + ci) * g.cout + o;
              sum += double(x[x_idx]) * double(w[w_idx]);
            }
          }
        y[static_cast<size_t>(r * ow + c) * g.cout + o] = sum;
      }
  return y;
}

std::vector<float> run_op(Op op, Shape sa, Shape sb, std::span<const float> a,
                          std::span<const float> b, OpParams params, size_t expected_steps = 1) {
  GraphBuilder g;
  auto xa = g.input("a", {DType::f32, std::move(sa)});
  auto xb = g.input("b", {DType::f32, std::move(sb)});
  auto y = g.emit(op, {xa, xb}, params);
  PassFlags flags = PassFlags::all();
  flags.algo_select = false;
  auto plan = compile(std::move(g).finish({y}), hw, {}, flags);
  if (plan.steps.size() != expected_steps)
    throw std::runtime_error(std::format("unexpected step count: {} vs {}",
                                         plan.steps.size(), expected_steps));
  const std::array<pce::Input, 2> ins{a, b};
  return execute_plan(plan, ins);
}

void check_dense_conv(const ConvGeometry& g, bool test_winograd) {
  const auto [oh, ow] = g.output_hw();
  const auto x = make_data(static_cast<size_t>(g.height * g.width) * g.cin, 1);
  const auto w = make_data(static_cast<size_t>(g.kh * g.kw) * g.cin * g.cout, 3);
  const auto dy = make_data(static_cast<size_t>(oh * ow) * g.cout, 5);
  const auto ref = ref_conv2d(x, w, g);

  const Shape sx{g.batch, g.height, g.width, Extent(g.cin)};
  const Shape sw{g.kh, g.kw, Extent(g.cin), Extent(g.cout)};
  const Shape sy{g.batch, oh, ow, Extent(g.cout)};
  const Conv2dParams fwd_p{.stride = g.stride, .padding = g.padding, .groups = g.groups};
  const Conv2dParams dx_p{.stride = g.stride, .padding = g.padding, .groups = g.groups,
                          .out_h = g.height, .out_w = g.width};
  const Conv2dParams dw_p{.stride = g.stride, .padding = g.padding, .groups = g.groups,
                          .out_h = g.kh, .out_w = g.kw};
  const auto y_im2col = run_op(Op::conv2d_im2col, sx, sw, x, w, fwd_p);
  check_near("conv2d_im2col", y_im2col, ref);

  if (test_winograd) {
    const auto y_wino = run_op(Op::conv2d_winograd_3x3, sx, sw, x, w, fwd_p, 5);
    check_near("conv2d_winograd_3x3", y_wino, ref, 2e-5);
    const auto w4 = lower_conv2d_winograd(g, hw, DType::f32, WinogradTile::f4x4);
    auto run_k = [](const ScheduledKernel& k, std::span<const pce::Input> ins) {
      const pce::Dimensions dims{{"M", k.shape.m}, {"N", k.shape.n}, {"K", k.shape.k},
                                 {"H", k.shape.n / 2}, {"B", k.shape.batch}};
      return pce::run_oracle(k.kernel, dims, ins).at(0);
    };
    const auto u = run_k(w4.filter, std::array<pce::Input, 2>{w4.g_matrix, w});
    const auto v = run_k(w4.input, std::array<pce::Input, 2>{w4.bt_matrix, x});
    const auto m = run_k(w4.bmm, std::array<pce::Input, 2>{v, u});
    const auto t = run_k(w4.inverse, std::array<pce::Input, 2>{w4.at_matrix, m});
    const auto y4 = run_k(w4.untile, std::array<pce::Input, 1>{t});
    check_near("conv2d_winograd_f4x4", y4, ref, 2e-5);
  }

  // Adjoint check: <conv(X, W), dY> == <X, dX> == <W, dW>.
  const auto dx = run_op(Op::conv2d_bwd_input, sy, sw, dy, w, dx_p);
  const auto dw = run_op(Op::conv2d_bwd_weight, sx, sy, x, dy, dw_p);
  auto dot = [](std::span<const float> u, std::span<const float> v) {
    double s = 0;
    for (size_t i = 0; i < u.size(); ++i) s += double(u[i]) * double(v[i]);
    return s;
  };
  const double lhs = dot(y_im2col, dy), rx = dot(dx, x), rw = dot(dw, w);
  if (!(std::abs(lhs - rx) <= 1e-4 * (1 + std::abs(lhs))) ||
      !(std::abs(lhs - rw) <= 1e-4 * (1 + std::abs(lhs))))
    throw std::runtime_error(std::format("conv2d adjoint mismatch: {} vs {} vs {}", lhs, rx, rw));
}

void check_depthwise() {
  const ConvGeometry g{.batch = 1, .height = 5, .width = 6, .kh = 3, .kw = 2,
                       .stride = 2, .padding = 1, .groups = 4, .cin = 4, .cout = 4};
  const auto [oh, ow] = g.output_hw();
  const auto x = make_data(static_cast<size_t>(g.height * g.width) * 4, 2);
  const auto w = make_data(static_cast<size_t>(g.kh * g.kw) * 4, 4);
  const auto dy = make_data(static_cast<size_t>(oh * ow) * 4, 6);
  const auto ref = ref_conv2d(x, w, g);
  const Shape sx{1, g.height, g.width, 4}, sw{g.kh, g.kw, 4}, sy{1, oh, ow, 4};
  const Conv2dParams fwd_p{.stride = g.stride, .padding = g.padding, .groups = 4};
  const Conv2dParams dx_p{.stride = g.stride, .padding = g.padding, .groups = 4,
                          .out_h = g.height, .out_w = g.width};
  const Conv2dParams dw_p{.stride = g.stride, .padding = g.padding, .groups = 4,
                          .out_h = g.kh, .out_w = g.kw};
  const auto y = run_op(Op::conv2d_depthwise, sx, sw, x, w, fwd_p);
  check_near("conv2d_depthwise", y, ref);
  const auto dx = run_op(Op::conv2d_depthwise_bwd_input, sy, sw, dy, w, dx_p);
  const auto dw = run_op(Op::conv2d_depthwise_bwd_weight, sx, sy, x, dy, dw_p);
  auto dot = [](std::span<const float> u, std::span<const float> v) {
    double s = 0;
    for (size_t i = 0; i < u.size(); ++i) s += double(u[i]) * double(v[i]);
    return s;
  };
  const double lhs = dot(y, dy), rx = dot(dx, x), rw = dot(dw, w);
  if (!(std::abs(lhs - rx) <= 1e-4 * (1 + std::abs(lhs))) ||
      !(std::abs(lhs - rw) <= 1e-4 * (1 + std::abs(lhs))))
    throw std::runtime_error("depthwise adjoint mismatch");
}

void check_bmm() {
  constexpr size_t B = 4, M = 7, K = 5, N = 6;
  const auto a = make_data(B * M * K, 7), b = make_data(B * K * N, 11);
  const auto actual = run_op(Op::gemm, {Extent(B), Extent(M), Extent(K)},
                             {Extent(B), Extent(K), Extent(N)}, a, b, {});
  std::vector<double> ref(B * M * N, 0.0);
  for (size_t bi = 0; bi < B; ++bi)
    for (size_t i = 0; i < M; ++i)
      for (size_t j = 0; j < N; ++j)
        for (size_t k = 0; k < K; ++k)
          ref[(bi * M + i) * N + j] += double(a[(bi * M + i) * K + k]) * double(b[(bi * K + k) * N + j]);
  check_near("bmm", actual, ref);
}

}  // namespace

int main() try {
  check_dense_conv({1, 5, 7, 3, 3, 1, 1, 1, 5, 6}, true);
  check_dense_conv({1, 4, 6, 3, 3, 1, 0, 1, 3, 5}, true);
  check_dense_conv({1, 6, 5, 2, 3, 2, 1, 1, 4, 7}, false);
  check_depthwise();
  check_bmm();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
