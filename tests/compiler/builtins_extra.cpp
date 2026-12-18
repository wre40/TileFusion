#include "pce_oracle.hpp"

import tilefusion.plan;

using namespace tilefusion;

namespace {

using std::size_t;
constexpr size_t M = 19, N = 11;

const common::HardwareProfile hw{
    .target = common::HardwareTarget::cpu,
    .num_units = 8,
    .peak_dot_flops_s = 1e12,
    .peak_vec_flops_s = 5e11,
    .mem_bw_bytes_s = 64e9,
    .onchip_budget_bytes = 32768,
};

struct Mat {
  size_t rows, cols;
  std::vector<float> data;

  Mat(size_t r, size_t c, int seed) : rows(r), cols(c), data(r * c) {
    for (size_t i = 0; i < data.size(); ++i)
      data[i] = static_cast<float>(std::sin(0.41 * i + seed) + 0.15 * std::cos(i * seed));
  }
  double operator()(size_t i, size_t j) const { return data[i * cols + j]; }
};

pce::Outputs run(Op op, std::initializer_list<const Mat*> inputs) {
  GraphBuilder g;
  std::vector<ValueId> args;
  std::vector<pce::Input> bufs;
  for (const auto* m : inputs) {
    args.push_back(g.input("x" + std::to_string(args.size()),
                           {DType::f32, {Extent(m->rows), Extent(m->cols)}}));
    bufs.emplace_back(m->data);
  }
  auto outs = g.emit_all(op, std::move(args));
  auto plan = compile(std::move(g).finish(outs), hw);
  const auto& k = std::get<ScheduledKernel>(plan.steps.front().action);
  return pce::run_oracle(k.kernel, {{"M", k.shape.m}, {"N", k.shape.n}, {"K", k.shape.k}}, bufs);
}

void check(std::string_view label, const std::vector<float>& actual, auto ref, double tol = 1e-5) {
  if (actual.size() != M * N) throw std::runtime_error(std::string(label) + ": size");
  for (size_t i = 0; i < M; ++i)
    for (size_t j = 0; j < N; ++j) {
      const double e = ref(i, j);
      const double a = actual[i * N + j];
      if (!(std::abs(a - e) <= tol * (1 + std::abs(e))))
        throw std::runtime_error(std::format("{}[{},{}]: {} vs {}", label, i, j, a, e));
    }
}

double gelu_ref(double x) {
  const double u = 0.7978845608028654 * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1.0 + std::tanh(u));
}

}  // namespace

int main() try {
  const Mat x(M, N, 1), y(M, N, 2), dy(M, N, 3), col(M, 1, 4), lr(1, 1, 5);
  check("sub", run(Op::sub, {&x, &y}).at(0), [&](size_t i, size_t j) { return x(i, j) - y(i, j); });
  check("mul_col", run(Op::mul_col, {&x, &col}).at(0),
        [&](size_t i, size_t j) { return x(i, j) * col(i, 0); });
  check("sub_col", run(Op::sub_col, {&x, &col}).at(0),
        [&](size_t i, size_t j) { return x(i, j) - col(i, 0); });
  check("sgd_step", run(Op::sgd_step, {&x, &y, &lr}).at(0),
        [&](size_t i, size_t j) { return x(i, j) - y(i, j) * lr(0, 0); });

  check("gelu", run(Op::gelu, {&x}).at(0), [&](size_t i, size_t j) { return gelu_ref(x(i, j)); });
  check("gelu_grad", run(Op::gelu_grad, {&x, &dy}).at(0), [&](size_t i, size_t j) {
    constexpr double h = 1e-6;
    return dy(i, j) * (gelu_ref(x(i, j) + h) - gelu_ref(x(i, j) - h)) / (2 * h);
  }, 5e-5);

  // Softmax backward reference.
  Mat p(M, N, 6);
  for (size_t i = 0; i < M; ++i) {
    double sum = 0;
    for (size_t j = 0; j < N; ++j) sum += std::exp(double(p.data[i * N + j]));
    for (size_t j = 0; j < N; ++j) p.data[i * N + j] = float(std::exp(double(p.data[i * N + j])) / sum);
  }
  check("softmax_bwd", run(Op::softmax_bwd, {&p, &dy}).at(0), [&](size_t i, size_t j) {
    double dot = 0;
    for (size_t k = 0; k < N; ++k) dot += p(i, k) * dy(i, k);
    return p(i, j) * (dy(i, j) - dot);
  });

  // SwiGLU backward (2 outputs).
  const auto sw = run(Op::swiglu_bwd, {&x, &y, &dy});
  if (sw.size() != 2) throw std::runtime_error("swiglu_bwd: expected 2 outputs");
  check("swiglu_bwd.dx", sw[0], [&](size_t i, size_t j) {
    const double s = 1.0 / (1.0 + std::exp(-x(i, j)));
    return dy(i, j) * y(i, j) * (s + x(i, j) * s * (1.0 - s));
  });
  check("swiglu_bwd.du", sw[1], [&](size_t i, size_t j) {
    return dy(i, j) * x(i, j) / (1.0 + std::exp(-x(i, j)));
  });
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
