#include <tilefusion/host/execution.hpp>

import std;

using namespace tilefusion;
using namespace tilefusion::host;

namespace {

void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

Storage make_buf(HostRuntime& rt, std::size_t n, int seed) {
  auto s = rt.allocate(Device::cpu(), n * sizeof(float));
  auto* p = static_cast<float*>(s.data());
  for (std::size_t i = 0; i < n; ++i) {
    p[i] = static_cast<float>(0.4 * std::sin(0.31 * i + seed) + 0.1 * std::cos(i * seed));
  }
  return s;
}

void assert_close(HostRuntime& rt, const std::vector<Storage>& a, const std::vector<Storage>& b,
                  double tol = 1e-4) {
  check(a.size() == b.size(), "output count mismatch");
  for (std::size_t k = 0; k < a.size(); ++k) {
    const auto ca = rt.cpu(a[k]), cb = rt.cpu(b[k]);
    check(ca.size() == cb.size(), "output size mismatch");
    const auto* pa = static_cast<const float*>(ca.data());
    const auto* pb = static_cast<const float*>(cb.data());
    const std::size_t n = ca.size() / sizeof(float);
    for (std::size_t i = 0; i < n; ++i) {
      const double err = std::abs(pa[i] - pb[i]) / (1.0 + std::abs(pb[i]));
      if (!(err <= tol)) throw std::runtime_error("numerical mismatch in opt_graph");
    }
  }
}

void test_graph_dce_cse_involution(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {13, 17}});
  auto y = g.input("y", {DType::f32, {13, 17}});
  auto unused = g.input("unused", {DType::f32, {13, 17}});
  (void)unused;

  // Double transpose -> x
  auto xt = g.emit(Op::transpose, {x});
  auto xtt = g.emit(Op::transpose, {xt});
  // Commutative CSE: add(xtt, y) == add(y, x)
  auto s1 = g.emit(Op::add, {xtt, y});
  auto s2 = g.emit(Op::add, {y, x});
  // Dead branch
  auto dead = g.emit(Op::relu, {x});
  (void)dead;
  auto out = g.emit(Op::mul, {s1, s2});
  auto orig = std::move(g).finish({out});

  OptStats stats;
  const auto simp = simplify_graph(orig, &stats);
  check(stats.graph_nodes_before == 6, "expected 6 original nodes");
  check(stats.graph_nodes_after == 2, "expected 2 nodes after involution + CSE + DCE");

  // All 3 original inputs must remain preserved in order.
  std::size_t in_count = 0;
  for (const auto& v : simp.values()) {
    if (std::holds_alternative<Input>(v.definition)) ++in_count;
  }
  check(in_count == 3, "all original inputs must be preserved in order");

  const auto plan_ref = compile(orig, hw, {}, PassFlags::none());
  const auto plan_opt = compile(orig, hw, {}, PassFlags::all());
  std::array ins{make_buf(rt, 13 * 17, 1), make_buf(rt, 13 * 17, 2), make_buf(rt, 13 * 17, 3)};
  assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
               Executable(Device::cpu(), plan_ref).run(ins));
}

void test_transpose_absorption(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  // A[23, 19] @ B[29, 19]^T -> [23, 29]
  {
    GraphBuilder g;
    auto a = g.input("a", {DType::f32, {23, 19}});
    auto b = g.input("b", {DType::f32, {29, 19}});
    auto bt = g.emit(Op::transpose, {b});
    auto c = g.emit(Op::gemm, {a, bt});
    auto graph = std::move(g).finish({c});

    OptStats stats;
    const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
    const auto plan_opt = compile(graph, hw, {}, PassFlags::all(), &stats);
    check(stats.transposes_absorbed == 1, "B^T must be absorbed into GEMM");
    check(plan_opt.steps.size() == 1, "GEMM(A, B^T) must become 1 step");
    check(plan_opt.arena.total_bytes < plan_ref.arena.total_bytes,
          "eliminated B^T must shrink arena");

    std::array ins{make_buf(rt, 23 * 19, 4), make_buf(rt, 29 * 19, 5)};
    assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
                 Executable(Device::cpu(), plan_ref).run(ins));
  }

  // When transpose output is ALSO a graph output, it must NOT be eliminated.
  {
    GraphBuilder g;
    auto a = g.input("a", {DType::f32, {16, 16}});
    auto b = g.input("b", {DType::f32, {16, 16}});
    auto bt = g.emit(Op::transpose, {b});
    auto c = g.emit(Op::gemm, {a, bt});
    auto graph = std::move(g).finish({bt, c});

    OptStats stats;
    const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
    const auto plan_opt = compile(graph, hw, {}, PassFlags::all(), &stats);
    check(stats.transposes_absorbed == 0, "graph output transpose must not be eliminated");
    check(plan_opt.steps.size() == 2, "must retain transpose step for graph output");

    std::array ins{make_buf(rt, 16 * 16, 6), make_buf(rt, 16 * 16, 7)};
    assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
                 Executable(Device::cpu(), plan_ref).run(ins));
  }

  // Transpose followed by a shape-changing reshape alias must NOT be absorbed into the consumer.
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {8, 16}});
    auto xt = g.emit(Op::transpose, {x});
    auto r = g.emit(Op::reshape, {xt}, ReshapeParams{TensorShape::from({16, 8, 1, 1})});
    auto y = g.emit(Op::relu, {r});
    auto graph = std::move(g).finish({y});

    OptStats stats;
    const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
    const auto plan_opt = compile(graph, hw, {}, PassFlags::all(), &stats);
    check(stats.transposes_absorbed == 0,
          "transpose must not absorb across a shape-changing reshape alias");
    std::array ins{make_buf(rt, 8 * 16, 9)};
    assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
                 Executable(Device::cpu(), plan_ref).run(ins));
  }
}

void test_reshape_and_permute_pullthrough(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  // 1) Chained reshape + identity reshape collapse.
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {2, 4, 6}});
    auto r1 = g.emit(Op::reshape, {x}, ReshapeParams{TensorShape::from({8, 6})});
    auto r2 = g.emit(Op::reshape, {r1}, ReshapeParams{TensorShape::from({2, 4, 6})});
    auto y = g.emit(Op::relu, {r2});
    auto orig = std::move(g).finish({y});
    OptStats stats;
    const auto simp = simplify_graph(orig, &stats);
    check(stats.graph_nodes_after == 1, "identity chained reshape must vanish");
    (void)simp;
  }

  // 2) NCHW Conv -> ReLU -> Add -> Conv permute pull-through & cancellation:
  //    x_nhwc -> permute(NCHW) -> relu -> add(residual_nchw) -> permute(NHWC) -> relu
  //    Wait: even cleaner, two conv-like blocks:
  //    x_nchw -> perm(NHWC) -> conv1 -> perm(NCHW) -> relu -> add(bias_nhwc_permuted) -> perm(NHWC) -> conv2 -> perm(NCHW)
  {
    GraphBuilder g;
    const auto to_nhwc = PermuteParams::from({0, 2, 3, 1});
    const auto to_nchw = PermuteParams::from({0, 3, 1, 2});
    auto x = g.input("x", {DType::f32, {2, 4, 6, 6}});
    auto w1 = g.input("w1", {DType::f32, {3, 3, 4, 8}});
    auto w2 = g.input("w2", {DType::f32, {3, 3, 8, 4}});
    auto x_nhwc = g.emit(Op::permute, {x}, to_nhwc);
    auto c1_nhwc = g.emit(Op::conv2d_im2col, {x_nhwc, w1}, Conv2dParams{1, 1, 1});
    auto c1_nchw = g.emit(Op::permute, {c1_nhwc}, to_nchw);
    auto a1_nchw = g.emit(Op::relu, {c1_nchw});
    auto doubled = g.emit(Op::add, {a1_nchw, a1_nchw});
    auto a1_nhwc = g.emit(Op::permute, {doubled}, to_nhwc);
    auto c2_nhwc = g.emit(Op::conv2d_im2col, {a1_nhwc, w2}, Conv2dParams{1, 1, 1});
    auto c2_nchw = g.emit(Op::permute, {c2_nhwc}, to_nchw);
    auto orig = std::move(g).finish({c2_nchw});

    const auto simp = simplify_graph(orig);
    std::size_t permutes = 0;
    for (const auto& v : simp.values()) {
      if (const auto* n = std::get_if<Node>(&v.definition); n && n->op == Op::permute) {
        ++permutes;
      }
    }
    // Only entry (NCHW->NHWC) and exit (NHWC->NCHW) permutes should remain!
    check(permutes == 2, "internal NCHW<->NHWC permutes across relu/add must cancel");

    const auto plan_ref = compile(orig, hw, {}, PassFlags::none());
    const auto plan_opt = compile(orig, hw, {}, PassFlags::all());
    std::array ins{make_buf(rt, 2 * 4 * 6 * 6, 11), make_buf(rt, 3 * 3 * 4 * 8, 12),
                   make_buf(rt, 3 * 3 * 8 * 4, 13)};
    assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
                 Executable(Device::cpu(), plan_ref).run(ins), 1e-3);
  }
}

}  // namespace

int main() try {
  auto& rt = HostRuntime::instance();
  test_graph_dce_cse_involution(rt);
  test_transpose_absorption(rt);
  test_reshape_and_permute_pullthrough(rt);
  std::cout << "opt_graph passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
