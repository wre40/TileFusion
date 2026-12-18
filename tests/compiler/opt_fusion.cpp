#include <tilefusion/host/execution.hpp>

import std;

using namespace tilefusion;
using namespace tilefusion::host;

namespace {

void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

Storage make_buf(HostRuntime& rt, std::size_t n, int seed, DType dtype = DType::f32) {
  const auto bytes = n * (dtype == DType::f16 ? sizeof(_Float16) : sizeof(float));
  auto s = rt.allocate(Device::cpu(), bytes);
  if (dtype == DType::f16) {
    auto* p = static_cast<_Float16*>(s.data());
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = static_cast<_Float16>(0.45 * std::sin(0.29 * i + seed) + 0.1 * std::cos(i * seed));
    }
  } else {
    auto* p = static_cast<float*>(s.data());
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = static_cast<float>(0.45 * std::sin(0.29 * i + seed) + 0.1 * std::cos(i * seed));
    }
  }
  return s;
}

void assert_close(HostRuntime& rt, const std::vector<Storage>& a, const std::vector<Storage>& b,
                  double tol = 1e-4, DType dtype = DType::f32) {
  check(a.size() == b.size(), "output count mismatch");
  for (std::size_t k = 0; k < a.size(); ++k) {
    const auto ca = rt.cpu(a[k]), cb = rt.cpu(b[k]);
    check(ca.size() == cb.size(), "output size mismatch");
    if (dtype == DType::f16) {
      const auto* pa = static_cast<const _Float16*>(ca.data());
      const auto* pb = static_cast<const _Float16*>(cb.data());
      const std::size_t n = ca.size() / sizeof(_Float16);
      for (std::size_t i = 0; i < n; ++i) {
        const double va = static_cast<float>(pa[i]), vb = static_cast<float>(pb[i]);
        const double err = std::abs(va - vb) / (1.0 + std::abs(vb));
        if (!(err <= tol)) throw std::runtime_error("f16 numerical mismatch in opt_fusion");
      }
    } else {
      const auto* pa = static_cast<const float*>(ca.data());
      const auto* pb = static_cast<const float*>(cb.data());
      const std::size_t n = ca.size() / sizeof(float);
      for (std::size_t i = 0; i < n; ++i) {
        const double err = std::abs(pa[i] - pb[i]) / (1.0 + std::abs(pb[i]));
        if (!(err <= tol)) throw std::runtime_error("numerical mismatch in opt_fusion");
      }
    }
  }
}

void test_vertical_fusion_and_payload_inline(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {37, 29}});
  auto y = g.input("y", {DType::f32, {37, 29}});
  auto z = g.input("z", {DType::f32, {37, 29}});
  auto t1 = g.emit(Op::add, {x, y});
  auto t2 = g.emit(Op::relu, {t1});
  auto out = g.emit(Op::mul, {t2, z});
  auto graph = std::move(g).finish({out});

  OptStats stats;
  const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
  const auto plan_opt = compile(graph, hw, {}, PassFlags::all(), &stats);
  check(plan_ref.steps.size() == 3, "unoptimized should have 3 steps");
  check(plan_opt.steps.size() == 1, "vertical chain should fuse into 1 step");
  check(stats.fusions_vertical == 2, "expected 2 vertical fusions");
  check(stats.payloads_inlined >= 2, "chained Calls should inline into 1 payload");
  check(plan_opt.arena.total_bytes < plan_ref.arena.total_bytes, "arena must shrink");

  const auto& ir = std::get<ScheduledKernel>(plan_opt.steps[0].action).kernel.program();
  check(ir.payloads.size() == 1, "inlined vertical chain should have exactly 1 payload");

  std::array ins{make_buf(rt, 37 * 29, 1), make_buf(rt, 37 * 29, 2), make_buf(rt, 37 * 29, 3)};
  assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
               Executable(Device::cpu(), plan_ref).run(ins));
}

void test_epilogue_fusion(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  GraphBuilder g;
  auto a = g.input("a", {DType::f32, {33, 27}});
  auto b = g.input("b", {DType::f32, {27, 31}});
  auto bias = g.input("bias", {DType::f32, {1, 31}});
  auto mm = g.emit(Op::gemm, {a, b});
  auto biased = g.emit(Op::add_row, {mm, bias});
  auto act = g.emit(Op::relu, {biased});
  auto graph = std::move(g).finish({act});

  OptStats stats;
  const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
  const auto plan_opt = compile(graph, hw, {}, PassFlags::all(), &stats);
  check(plan_ref.steps.size() == 3, "unoptimized should have 3 steps");
  check(plan_opt.steps.size() == 1, "GEMM + bias + ReLU should fuse into 1 step");
  check(stats.fusions_epilogue >= 1, "expected epilogue fusion");
  check(plan_opt.arena.total_bytes < plan_ref.arena.total_bytes, "arena must shrink");

  std::array ins{make_buf(rt, 33 * 27, 4), make_buf(rt, 27 * 31, 5), make_buf(rt, 31, 6)};
  assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
               Executable(Device::cpu(), plan_ref).run(ins));
}

void test_sibling_fusion(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {32, 32}});
  auto y1 = g.emit(Op::relu, {x});
  auto y2 = g.emit(Op::sigmoid, {x});
  auto graph = std::move(g).finish({y1, y2});

  OptStats stats;
  const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
  const auto plan_opt = compile(graph, hw, {}, PassFlags::all(), &stats);
  check(plan_ref.steps.size() == 2, "unoptimized should have 2 steps");
  check(plan_opt.steps.size() == 1, "shared-input siblings should fuse into 1 step");
  check(stats.fusions_sibling == 1, "expected 1 sibling fusion");
  check(plan_opt.steps[0].outputs.size() == 2, "fused sibling step must have 2 outputs");

  const auto& k = std::get<ScheduledKernel>(plan_opt.steps[0].action).kernel.program();
  std::size_t slices = 0;
  for (const auto& b : k.body.bindings) {
    if (std::holds_alternative<pce::Slice>(b)) ++slices;
  }
  check(slices == 1, "shared input slice must be loaded once after sibling fusion + L1 dedup");

  std::array ins{make_buf(rt, 32 * 32, 7)};
  assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
               Executable(Device::cpu(), plan_ref).run(ins));
}

void test_multi_consumer_fusion(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {48, 32}});
  auto a = g.input("a", {DType::f32, {48, 32}});
  auto b = g.input("b", {DType::f32, {48, 32}});
  auto h = g.emit(Op::relu, {x});
  auto y1 = g.emit(Op::add, {h, a});
  auto y2 = g.emit(Op::mul, {h, b});
  auto graph = std::move(g).finish({y1, y2});

  OptStats stats;
  const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
  const auto plan_opt = compile(graph, hw, {}, PassFlags::all(), &stats);
  check(plan_ref.steps.size() == 3, "unoptimized diamond should have 3 steps");
  check(stats.fusions_multi_consumer >= 1, "cheap pointwise producer should inline into both consumers");
  check(plan_opt.steps.size() <= 2, "multi-consumer fusion must eliminate producer step");

  std::array ins{make_buf(rt, 48 * 32, 8), make_buf(rt, 48 * 32, 9), make_buf(rt, 48 * 32, 10)};
  assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
               Executable(Device::cpu(), plan_ref).run(ins));
}

void test_f16_general_and_split_k_gate(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  check(!hw.supports_split_k, "CPU profile must disable unimplemented split_k");

  // Thin-MN, large-K GEMM must pick split_k == 1 when supports_split_k == false.
  const auto thin = lower_builtin(Op::gemm, {8, 8, 4096}, hw, {}, DType::f32);
  check(thin.schedule.split_k == 1, "supports_split_k=false must keep split_k == 1");

  // General f16 storage: GEMM + add_row + silu + softmax.
  GraphBuilder g;
  auto a = g.input("a", {DType::f16, {24, 32}});
  auto b = g.input("b", {DType::f16, {32, 16}});
  auto bias = g.input("bias", {DType::f16, {1, 16}});
  auto mm = g.emit(Op::gemm, {a, b});
  auto biased = g.emit(Op::add_row, {mm, bias});
  auto act = g.emit(Op::sigmoid, {biased});
  auto prob = g.emit(Op::softmax, {act});
  auto graph = std::move(g).finish({prob});

  OptStats stats;
  const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
  const auto plan_opt = compile(graph, hw, {}, PassFlags::all(), &stats);
  check(plan_opt.steps.size() < plan_ref.steps.size(), "f16 epilogue should fuse");

  std::array ins{make_buf(rt, 24 * 32, 11, DType::f16), make_buf(rt, 32 * 16, 12, DType::f16),
                 make_buf(rt, 16, 13, DType::f16)};
  assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
               Executable(Device::cpu(), plan_ref).run(ins), 1e-2, DType::f16);
}

void test_winograd_epilogue_fusion(HostRuntime& rt, DType dtype) {
  const auto hw = rt.profile(Device::cpu());
  const Conv2dParams p{.stride = 1, .padding = 1, .groups = 1};
  const std::size_t cin = 8, cout = 12;

  GraphBuilder g;
  auto x = g.input("x", {dtype, {2, 6, 6, Extent(cin)}});
  auto w = g.input("w", {dtype, {3, 3, Extent(cin), Extent(cout)}});
  auto bias = g.input("bias", {dtype, {Extent(cout)}});
  auto conv = g.emit(Op::conv2d_winograd_3x3, {x, w}, p);
  auto biased = g.emit(Op::add_row, {conv, bias});
  auto out = g.emit(Op::relu, {biased});
  auto graph = std::move(g).finish({out});

  OptStats stats;
  const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
  PassFlags wino_flags = PassFlags::all();
  wino_flags.algo_select = false;
  const auto plan_opt = compile(graph, hw, {}, wino_flags, &stats);
  check(plan_ref.steps.size() == 7, "unoptimized Winograd+bias+ReLU should have 7 steps");
  check(plan_opt.steps.size() == 5, "Winograd untile + bias + ReLU must fuse into 1 step (5 total)");
  check(stats.fusions_vertical >= 2, "expected vertical fusion on Winograd untile epilogue");
  check(stats.payloads_inlined >= 2, "expected payload inlining on Winograd epilogue");

  std::array ins{
      make_buf(rt, 2 * 6 * 6 * cin, 14, dtype),
      make_buf(rt, 9 * cin * cout, 15, dtype),
      make_buf(rt, cout, 16, dtype),
  };
  assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
               Executable(Device::cpu(), plan_ref).run(ins),
               dtype == DType::f16 ? 2e-2 : 1e-4, dtype);
}

void test_fusion_forces_safe_arena_and_unaligned_fa_tail(HostRuntime& rt) {
  const auto hw = rt.profile(Device::cpu());
  // 1. Even with shrink_arena=false, fusion must recompute ArenaPlan offsets safely.
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {32, 32}});
    auto a = g.input("a", {DType::f32, {32, 32}});
    auto b = g.input("b", {DType::f32, {32, 32}});
    auto t1 = g.emit(Op::add, {x, a});
    auto t2 = g.emit(Op::relu, {t1});
    auto t3 = g.emit(Op::mul, {t1, b});
    auto t4 = g.emit(Op::add, {t2, t3});
    auto y1 = g.emit(Op::sigmoid, {t4});
    auto y2 = g.emit(Op::gelu, {t3});
    auto graph = std::move(g).finish({y1, y2});

    PassFlags no_shrink = PassFlags::all();
    no_shrink.shrink_arena = false;
    const auto plan_ref = compile(graph, hw, {}, PassFlags::none());
    const auto plan_opt = compile(graph, hw, {}, no_shrink);
    std::array ins{make_buf(rt, 32 * 32, 21), make_buf(rt, 32 * 32, 22), make_buf(rt, 32 * 32, 23)};
    assert_close(rt, Executable(Device::cpu(), plan_opt).run(ins),
                 Executable(Device::cpu(), plan_ref).run(ins));
  }

  // 2. Unaligned CPU FlashAttention tail (T=205 % BM!=0) must not OOB-read in prologue.
  {
    constexpr std::size_t BH = 4, T = 205, D = 64;
    const AttentionParams ap{1.0 / std::sqrt(double(D))};
    GraphBuilder g;
    auto q = g.input("q", {DType::f32, {Extent(BH), Extent(T), Extent(D)}});
    auto k = g.input("k", {DType::f32, {Extent(BH), Extent(T), Extent(D)}});
    auto v = g.input("v", {DType::f32, {Extent(BH), Extent(T), Extent(D)}});
    auto fa = g.emit_all(Op::flash_attn_causal, {q, k, v}, ap);
    auto plan = compile(std::move(g).finish(fa), hw);
    std::array ins{make_buf(rt, BH * T * D, 31), make_buf(rt, BH * T * D, 32),
                   make_buf(rt, BH * T * D, 33)};
    const auto out = Executable(Device::cpu(), plan).run(ins);
    const auto o_cpu = rt.cpu(out[0]);
    const auto* op = static_cast<const float*>(o_cpu.data());
    for (std::size_t i = 0; i < BH * T * D; ++i) check(std::isfinite(op[i]), "non-finite FA output");
  }
}

}  // namespace

int main() try {
  auto& rt = HostRuntime::instance();
  test_vertical_fusion_and_payload_inline(rt);
  test_epilogue_fusion(rt);
  test_sibling_fusion(rt);
  test_multi_consumer_fusion(rt);
  test_f16_general_and_split_k_gate(rt);
  test_winograd_epilogue_fusion(rt, DType::f32);
  test_winograd_epilogue_fusion(rt, DType::f16);
  test_fusion_forces_safe_arena_and_unaligned_fa_tail(rt);
  std::cout << "opt_fusion passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
