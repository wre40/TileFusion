#include "pce_oracle.hpp"

import tilefusion.plan;

using namespace tilefusion;

namespace {

using std::size_t;
constexpr size_t M = 37, N = 8, K = 41;
const common::HardwareProfile hw{
    .target = common::HardwareTarget::cpu,
    .num_units = 8,
    .peak_dot_flops_s = 1e12,
    .peak_vec_flops_s = 5e11,
    .mem_bw_bytes_s = 64e9,
    .onchip_budget_bytes = 32768,
};

struct Matrix {
  size_t rows, cols;
  std::vector<float> data;

  Matrix(size_t r, size_t c, int seed) : rows(r), cols(c), data(r * c) {
    for (size_t i = 0; i < data.size(); ++i) {
      data[i] = static_cast<float>(std::sin(0.37 * i + seed) + 0.2 * std::cos(i * seed));
    }
  }
  double operator()(size_t i, size_t j) const { return data[i * cols + j]; }
};

// The reference math below uses doubles and logical indices, never tiles or SSA.
pce::Outputs run(Op op, std::initializer_list<const Matrix*> inputs) {
  GraphBuilder graph;
  std::vector<ValueId> args;
  std::vector<pce::Input> buffers;
  for (const auto* x : inputs) {
    auto name = "x" + std::to_string(args.size());
    Shape shape{static_cast<Extent>(x->rows), static_cast<Extent>(x->cols)};
    args.push_back(graph.input(name, {DType::f32, std::move(shape)}));
    buffers.emplace_back(x->data);
  }
  const auto outputs = graph.emit_all(op, std::move(args));
  auto plan = compile(std::move(graph).finish(outputs), hw);
  if (plan.steps.size() != 1) throw std::runtime_error("expected one builtin step");
  const auto& step = plan.steps.front();
  const auto& selected = std::get<ScheduledKernel>(step.action);
  const auto& ir = selected.kernel.program();
  if (op == Op::flash_attn_causal) {
    const auto bm = selected.schedule.bm;
    std::cout << "causal mask BM=" << bm << ", rows=" << M << ", keys=" << K << "\n";
    if (M % bm == 0) throw std::runtime_error("causal test did not cover a tail");
  }
  const auto& m_axis = ir.grid.front().dim == "B" ? ir.grid.at(1) : ir.grid.front();
  if (step.output_count != ir.stores.size() || m_axis.step != selected.schedule.bm) {
    throw std::runtime_error("kernel does not match compiled plan");
  }
  for (size_t idx = 0; idx < outputs.size(); ++idx) {
    const bool is_lse = (op == Op::flash_attn_causal || op == Op::flash_attn_full) && idx == 1;
    const std::vector<size_t> expected{M, is_lse ? size_t{1} : N};
    if (plan.arena.buffers[outputs[idx].index()].shape != expected) {
      throw std::runtime_error("unexpected graph output shape");
    }
  }
  return pce::run_oracle(selected.kernel,
                         {{"B", selected.shape.batch}, {"M", M}, {"N", N}, {"K", K}, {"H", N / 2}},
                         buffers);
}

void check(std::string_view label, const std::vector<float>& actual, auto reference) {
  if (actual.size() != M * N) throw std::runtime_error(std::string(label) + ": size mismatch");
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      const auto expected = reference(i, j);
      const auto got = actual[i * N + j];
      if (!(std::abs(got - expected) <= 1e-5 * (1 + std::abs(expected)))) {
        throw std::runtime_error(std::format("{}[{},{}]: {} vs {}", label, i, j, got, expected));
      }
    }
  }
}

void products() {
  const Matrix a(M, K, 1), b(K, N, 3), bias(1, N, 4);
  auto dot = [&](size_t i, size_t j) {
    double sum = 0;
    for (size_t k = 0; k < K; ++k) sum += a(i, k) * b(k, j);
    return sum;
  };
  check("gemm", run(Op::gemm, {&a, &b}).at(0), dot);
  check("gemm_bias", run(Op::gemm_bias, {&a, &b, &bias}).at(0),
        [&](size_t i, size_t j) { return dot(i, j) + bias(0, j); });
}

void normalization() {
  Matrix x(M, N, 2);
  const Matrix w(1, N, 3), b(1, N, 4);
  std::fill_n(x.data.begin(), N, 0.0f);  // A zero variance row exercises epsilon.
  auto normalize = [&](size_t i, size_t j, bool center) {
    double mean = 0, variance = 0;
    if (center) {
      for (size_t k = 0; k < N; ++k) mean += x(i, k) / N;
    }
    for (size_t k = 0; k < N; ++k) variance += std::pow(x(i, k) - mean, 2) / N;
    return (x(i, j) - mean) * w(0, j) / std::sqrt(variance + 1e-5);
  };
  check("rmsnorm", run(Op::rmsnorm, {&x, &w}).at(0),
        [&](size_t i, size_t j) { return normalize(i, j, false); });
  check("layernorm", run(Op::layernorm, {&x, &w, &b}).at(0),
        [&](size_t i, size_t j) { return normalize(i, j, true) + b(0, j); });
  for (auto& v : x.data) v += 100.0f;  // A naive f32 exponential overflows.
  check("softmax", run(Op::softmax, {&x}).at(0), [&](size_t i, size_t j) {
    double sum = 0;
    for (size_t k = 0; k < N; ++k) sum += std::exp(x(i, k));
    return std::exp(x(i, j)) / sum;
  });
}

void attention() {
  const Matrix q(M, N, 2), key(K, N, 5), v(K, N, 7);
  for (const bool causal : {false, true}) {
    const auto op = causal ? Op::flash_attn_causal : Op::flash_attn_full;
    check(causal ? "causal" : "full", run(op, {&q, &key, &v}).at(0), [&](size_t i, size_t j) {
      const auto end = causal ? std::min(i + 1, K) : K;
      double sum = 0, weighted = 0;
      for (size_t k = 0; k < end; ++k) {
        double score = 0;
        for (size_t n = 0; n < N; ++n) score += q(i, n) * key(k, n);
        const auto weight = std::exp(score / std::sqrt(double(N)));
        sum += weight;
        weighted += weight * v(k, j);
      }
      return weighted / sum;
    });
  }
}

void pointwise() {
  const Matrix x(M, N, 1), up(M, N, 7);
  check("swiglu", run(Op::swiglu, {&x, &up}).at(0), [&](size_t i, size_t j) {
    return up(i, j) * x(i, j) / (1 + std::exp(-x(i, j)));
  });
  constexpr size_t half = N / 2;
  const Matrix c(M, half, 3), s(M, half, 5);
  check("rope", run(Op::rope, {&x, &c, &s}).at(0), [&](size_t i, size_t j) {
    const auto other = j < half ? -x(i, j + half) : x(i, j - half);
    return x(i, j) * c(i, j % half) + other * s(i, j % half);
  });
}

void adamw() {
  const Matrix p(M, N, 5), g(M, N, 2), m(M, N, 8);
  Matrix v(M, N, 7);
  for (auto& x : v.data) x = x * x + 0.01f;
  const auto result = run(Op::adamw_step, {&p, &g, &m, &v});
  if (result.size() != 3) throw std::runtime_error("expected parameter and two moments");
  auto first = [&](size_t i, size_t j) { return 0.9 * m(i, j) + 0.1 * g(i, j); };
  auto second = [&](size_t i, size_t j) { return 0.999 * v(i, j) + 0.001 * g(i, j) * g(i, j); };
  check("adamw.m", result[1], first);
  check("adamw.v", result[2], second);
  check("adamw.p", result[0], [&](size_t i, size_t j) {
    const auto delta = (first(i, j) / 0.1) / (std::sqrt(second(i, j) / 0.001) + 1e-8);
    return p(i, j) - 0.001 * (delta + 0.01 * p(i, j));
  });
}

void runtime_adamw() {
  const Matrix p(M, N, 5), g(M, N, 2), m(M, N, 8);
  Matrix v(M, N, 7);
  for (auto& x : v.data) x = x * x + 0.01f;
  constexpr AdamWOptions a{.beta1 = 0.6, .beta2 = 0.875, .eps = 0.003, .weight_decay = 0.2};
  const auto kernel = lower_builtin(Op::adamw_update, {M, N}, hw, a).kernel;
  auto first = [&](size_t i, size_t j) { return a.beta1 * m(i, j) + (1 - a.beta1) * g(i, j); };
  auto second = [&](size_t i, size_t j) {
    return a.beta2 * v(i, j) + (1 - a.beta2) * g(i, j) * g(i, j);
  };
  // Reuse the same kernel and moments to isolate changes in the three scalar inputs.
  for (int t : {1, 2, 3}) {
    const float lr = t == 2 ? 0.0f : 0.07f;
    const float c1 = static_cast<float>(1 - std::pow(a.beta1, t));
    const float c2 = static_cast<float>(1 - std::pow(a.beta2, t));
    const std::array<pce::Input, 7> inputs{{p.data, g.data, m.data, v.data, {&lr, 1}, {&c1, 1}, {&c2, 1}}};
    const auto result = pce::run_oracle(kernel, {{"M", M}, {"N", N}}, inputs);
    check("adamw_update.m", result.at(1), first);
    check("adamw_update.v", result.at(2), second);
    check("adamw_update.p", result.at(0), [&](size_t i, size_t j) {
      const double delta = (first(i, j) / c1) / (std::sqrt(second(i, j) / c2) + a.eps);
      return p(i, j) - lr * (delta + a.weight_decay * p(i, j));
    });
  }
}

}  // namespace

int main() try {
  products();
  normalization();
  attention();
  pointwise();
  adamw();
  runtime_adamw();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
