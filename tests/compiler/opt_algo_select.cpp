#include <tilefusion/host/execution.hpp>
import std;
import tilefusion.plan;

namespace {

using namespace tilefusion;
using namespace tilefusion::host;

void check(bool cond, std::string_view msg) {
  if (!cond) throw std::runtime_error(std::string(msg));
}

Storage make_buf(HostRuntime& rt, std::span<const float> data, DType dtype = DType::f32) {
  if (dtype == DType::f32) {
    auto s = rt.allocate(Device::cpu(), data.size() * sizeof(float));
    std::memcpy(s.data(), data.data(), data.size() * sizeof(float));
    return s;
  }
  auto s = rt.allocate(Device::cpu(), data.size() * sizeof(_Float16));
  auto* dst = static_cast<_Float16*>(s.data());
  for (std::size_t i = 0; i < data.size(); ++i) dst[i] = static_cast<_Float16>(data[i]);
  return s;
}

std::vector<float> read_buf(const Storage& s, DType dtype = DType::f32) {
  if (dtype == DType::f32) {
    const auto n = s.size() / sizeof(float);
    std::vector<float> out(n);
    std::memcpy(out.data(), s.data(), s.size());
    return out;
  }
  const auto n = s.size() / sizeof(_Float16);
  std::vector<float> out(n);
  const auto* src = static_cast<const _Float16*>(s.data());
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<float>(src[i]);
  return out;
}

void assert_near(std::string_view label, std::span<const float> actual,
                 std::span<const double> ref, double tol) {
  check(actual.size() == ref.size(), std::format("{}: size mismatch", label));
  double max_err = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double err = std::abs(double(actual[i]) - ref[i]);
    const double lim = tol * (1.0 + std::abs(ref[i]));
    max_err = std::max(max_err, err);
    if (!(err <= lim)) {
      throw std::runtime_error(std::format("{}: mismatch at {}: got {} expected {} (err={})",
                                           label, i, actual[i], ref[i], err));
    }
  }
}

void test_conv2d_cost_algo_selection(HostRuntime& rt) {
  const auto cpu = rt.profile(Device::cpu());

  // 1. Small 3x3 conv: CostModel must prefer 1-step im2col over 5-step Winograd.
  {
    const Conv2dParams p{.stride = 1, .padding = 1, .groups = 1};
    constexpr Extent B = 2, H = 6, W = 6;
    constexpr std::size_t cin = 8, cout = 12;
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {B, H, W, Extent(cin)}});
    auto w = g.input("w", {DType::f32, {3, 3, Extent(cin), Extent(cout)}});
    auto y = g.emit(Op::conv2d_winograd_3x3, {x, w}, p);
    auto graph = std::move(g).finish({y});

    OptStats stats;
    const auto plan_auto = compile(graph, cpu, {}, PassFlags::all(), &stats);
    PassFlags no_select = PassFlags::all();
    no_select.algo_select = false;
    const auto plan_wino = compile(graph, cpu, {}, no_select);

    check(stats.conv_im2col_selected == 1 && stats.conv_winograd_selected == 0,
          "small 3x3 conv must auto-select im2col");
    check(plan_auto.steps.size() == 1, "im2col-selected conv should have 1 step");
    check(plan_wino.steps.size() == 5, "explicit Winograd conv should have 5 steps");

    std::vector<float> xv(static_cast<std::size_t>(B * H * W) * cin);
    std::vector<float> wv(9 * cin * cout);
    for (std::size_t i = 0; i < xv.size(); ++i) xv[i] = float(std::sin(0.13 * i + 1));
    for (std::size_t i = 0; i < wv.size(); ++i) wv[i] = float(std::cos(0.17 * i + 2));
    std::array ins{make_buf(rt, xv), make_buf(rt, wv)};
    const auto y_auto = read_buf(Executable(Device::cpu(), plan_auto).run(ins)[0]);
    const auto y_wino = read_buf(Executable(Device::cpu(), plan_wino).run(ins)[0]);
    std::vector<double> ref(y_wino.begin(), y_wino.end());
    assert_near("conv2d small auto im2col vs winograd", y_auto, ref, 1e-4);
  }

  // 2. Compute-bound 3x3 conv: CostModel must auto-select Winograd on both CPU and GPU profiles,
  //    using F(4x4) for f32 and restricting f16 to F(2x2) / im2col for numerical stability.
  {
    const ConvGeometry geom{.batch = 4, .height = 28, .width = 28, .kh = 3, .kw = 3,
                            .stride = 1, .padding = 1, .groups = 1, .cin = 512, .cout = 512};
    check(is_winograd(select_conv_algo(geom, cpu, DType::f32)),
          "high-channel compute-bound 3x3 conv on CPU must auto-select Winograd");

    common::HardwareProfile gpu{.target = common::HardwareTarget::cuda, .num_units = 24,
        .peak_dot_flops_s = 15e12, .peak_vec_flops_s = 15e12,
        .mem_bw_bytes_s = 272e9, .launch_overhead_s = 5e-6, .llc_bytes = 24 << 20,
        .llc_bw_bytes_s = 1.5e12, .onchip_per_unit_bytes = 99 << 10,
        .onchip_budget_bytes = 99 << 10, .reg_per_unit_bytes = 256 << 10,
        .max_blocks_per_unit = 4, .max_warps_per_unit = 48, .simd_vl = 32,
        .dot_min_m = 16, .dot_min_n = 16, .dot_min_k = 16, .require_pow2 = true};
    check(select_conv_algo(geom, gpu, DType::f32) == ConvAlgo::winograd_f4x4,
          "high-channel compute-bound 3x3 conv on IEEE f32 GPU must auto-select Winograd F(4x4)");
    auto gpu_tf32 = gpu;
    gpu_tf32.cuda = common::HardwareProfile::CudaInfo{.tf32 = true};
    check(select_conv_algo({4, 28, 28, 3, 3, 1, 1, 1, 256, 256}, gpu_tf32, DType::f32) == ConvAlgo::winograd_3x3,
          "TF32 GPU 3x3 conv must auto-select F(2x2) Winograd (not F(4x4)) for 10-bit mantissa stability");
    check(select_conv_algo(geom, gpu, DType::f16) != ConvAlgo::winograd_f4x4,
          "f16 3x3 conv must not select F(4x4) Winograd");
    check(select_conv_algo({1, 4, 4, 3, 3, 1, 1, 1, 4, 8}, gpu, DType::f32) == ConvAlgo::im2col,
          "tiny 3x3 conv on GPU must auto-select im2col");

    // Compile-level check: Op::conv2d_im2col with eligible large 3x3 also upgrades to Winograd.
    const Conv2dParams p{.stride = 1, .padding = 1, .groups = 1};
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {4, 28, 28, 512}});
    auto w = g.input("w", {DType::f32, {3, 3, 512, 512}});
    auto y = g.emit(Op::conv2d_im2col, {x, w}, p);
    OptStats stats;
    const auto plan = compile(std::move(g).finish({y}), cpu, {}, PassFlags::all(), &stats);
    check(stats.conv_winograd_selected == 1 && plan.steps.size() == 5,
          "eligible large conv2d_im2col must upgrade to 5-stage Winograd");

    // Numerical accuracy check of F(4x4, 3x3) Winograd vs im2col on non-multiple spatial size (10x11).
    constexpr std::size_t c4 = 64;
    GraphBuilder g4;
    auto x4 = g4.input("x", {DType::f32, {2, 10, 11, Extent(c4)}});
    auto w4 = g4.input("w", {DType::f32, {3, 3, Extent(c4), Extent(c4)}});
    auto gr4 = std::move(g4).finish({g4.emit(Op::conv2d_im2col, {x4, w4}, p)});
    PassFlags no_sel = PassFlags::all();
    no_sel.algo_select = false;
    const auto plan_im = compile(gr4, cpu, {}, no_sel);
    OptStats st4;
    const auto plan_f4 = compile(gr4, gpu, {}, PassFlags::all(), &st4);
    (void)plan_f4;
    constexpr std::size_t c4b = 256;
    GraphBuilder g4b;
    auto x4b = g4b.input("x", {DType::f32, {2, 10, 11, Extent(c4b)}});
    auto w4b = g4b.input("w", {DType::f32, {3, 3, Extent(c4b), Extent(c4b)}});
    auto gr4b = std::move(g4b).finish({g4b.emit(Op::conv2d_im2col, {x4b, w4b}, p)});
    OptStats st4b;
    const auto plan_auto4 = compile(gr4b, cpu, {}, PassFlags::all(), &st4b);
    const auto plan_im4 = compile(gr4b, cpu, {}, no_sel);
    check(st4b.conv_winograd_selected == 1, "256->256 10x11 conv must select Winograd on CPU");
    std::vector<float> xv4(2 * 10 * 11 * c4b);
    std::vector<float> wv4(9 * c4b * c4b);
    for (std::size_t i = 0; i < xv4.size(); ++i) xv4[i] = float(0.2 * std::sin(0.11 * i + 1));
    for (std::size_t i = 0; i < wv4.size(); ++i) wv4[i] = float(0.1 * std::cos(0.13 * i + 2));
    std::array ins4{make_buf(rt, xv4), make_buf(rt, wv4)};
    const auto y_im4 = read_buf(Executable(Device::cpu(), plan_im4).run(ins4)[0]);
    const auto y_w4 = read_buf(Executable(Device::cpu(), plan_auto4).run(ins4)[0]);
    std::vector<double> ref4(y_im4.begin(), y_im4.end());
    assert_near("conv2d F(4x4) Winograd vs im2col (10x11, 256->256)", y_w4, ref4, 1e-4);
    (void)plan_im;
  }
}

void test_online_row_ops_and_row_max(HostRuntime& rt) {
  auto hw = rt.profile(Device::cpu());

  // 1. Small N: stays single-pass full-axis (0 online decompositions).
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {7, 19}});
    auto y = g.emit(Op::softmax, {x});
    OptStats stats;
    const auto plan = compile(std::move(g).finish({y}), hw, {}, PassFlags::all(), &stats);
    check(stats.online_decompositions == 0 && plan.steps.size() == 1,
          "small-N softmax must stay single-pass full-axis");
  }

  // 2. Constrained onchip budget (99 KB, matching Ada SMEM) + non-pow2 large N = 10003:
  //    Direct full-axis violates hard onchip constraint -> all 7 ops auto-decompose to 2-stage online.
  auto tight_hw = hw;
  tight_hw.onchip_budget_bytes = 99 * 1024;
  constexpr std::size_t M = 5, N = 16387;
  constexpr double eps = 1e-5;

  std::vector<float> xv(M * N), dyv(M * N), wv(N), bv(N);
  for (std::size_t r = 0; r < M; ++r) {
    // Row 0: all negative values (tests -inf masking on tail padding).
    // Row 1: large constant offset 1e4 (tests Chan's Welford numerical stability for layernorm).
    for (std::size_t c = 0; c < N; ++c) {
      const double base = std::sin(0.017 * (r * N + c) + 0.5);
      xv[r * N + c] = float(r == 0 ? (-10.0 - std::abs(base)) : (r == 1 ? (1e3 + base) : base * 3.0));
      dyv[r * N + c] = float(std::cos(0.013 * (r * N + c) + 1.1));
    }
  }
  for (std::size_t c = 0; c < N; ++c) {
    wv[c] = float(0.7 + 0.3 * std::sin(0.029 * c));
    bv[c] = float(0.2 * std::cos(0.031 * c));
  }

  // Verify direct full-axis is indeed infeasible under tight_hw.
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    auto y = g.emit(Op::softmax, {x});
    bool threw = false;
    try {
      (void)compile(std::move(g).finish({y}), tight_hw, {}, PassFlags::none());
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "direct full-axis softmax at N=16387 under 99KB budget must be infeasible");
  }

  // Streaming row_max at N=16387 (1 step, never explodes).
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    auto y = g.emit(Op::row_max, {x});
    const auto plan = compile(std::move(g).finish({y}), tight_hw);
    check(plan.steps.size() == 1, "streaming row_max must be 1 step");
    std::array ins{make_buf(rt, xv)};
    const auto out = read_buf(Executable(Device::cpu(), plan).run(ins)[0]);
    std::vector<double> ref(M, -std::numeric_limits<double>::infinity());
    for (std::size_t r = 0; r < M; ++r)
      for (std::size_t c = 0; c < N; ++c) ref[r] = std::max(ref[r], double(xv[r * N + c]));
    assert_near("streaming row_max", out, ref, 1e-6);
  }

  auto run_online = [&](std::string_view name, Graph graph, std::span<const Storage> ins,
                        std::span<const double> ref, double tol, DType dtype = DType::f32) {
    OptStats stats;
    const auto plan = compile(std::move(graph), tight_hw, {}, PassFlags::all(), &stats);
    check(stats.online_decompositions == 1, std::format("{}: expected online decomposition", name));
    check(plan.steps.size() == 2, std::format("{}: expected 2 steps (reduce + apply)", name));
    const auto out = read_buf(Executable(Device::cpu(), plan).run(ins)[0], dtype);
    assert_near(name, out, ref, tol);
  };

  // Compute double-precision references for all 7 ops.
  std::vector<double> ref_sm(M * N), ref_lsm(M * N), ref_smbwd(M * N);
  std::vector<double> ref_rms_na(M * N), ref_rms(M * N), ref_ln_na(M * N), ref_ln(M * N);
  std::vector<float> pv(M * N);
  for (std::size_t r = 0; r < M; ++r) {
    double mx = -std::numeric_limits<double>::infinity();
    for (std::size_t c = 0; c < N; ++c) mx = std::max(mx, double(xv[r * N + c]));
    double sum_exp = 0.0;
    for (std::size_t c = 0; c < N; ++c) sum_exp += std::exp(double(xv[r * N + c]) - mx);
    const double lse = mx + std::log(sum_exp);
    double p_dot_dy = 0.0;
    for (std::size_t c = 0; c < N; ++c) {
      ref_lsm[r * N + c] = double(xv[r * N + c]) - lse;
      ref_sm[r * N + c] = std::exp(ref_lsm[r * N + c]);
      pv[r * N + c] = float(ref_sm[r * N + c]);
      p_dot_dy += double(pv[r * N + c]) * double(dyv[r * N + c]);
    }
    for (std::size_t c = 0; c < N; ++c) {
      ref_smbwd[r * N + c] = double(pv[r * N + c]) * (double(dyv[r * N + c]) - p_dot_dy);
    }

    double sq = 0.0, mean = 0.0;
    for (std::size_t c = 0; c < N; ++c) {
      sq += double(xv[r * N + c]) * double(xv[r * N + c]);
      mean += double(xv[r * N + c]);
    }
    mean /= double(N);
    const double inv_rms = 1.0 / std::sqrt(sq / double(N) + eps);
    double var = 0.0;
    for (std::size_t c = 0; c < N; ++c) {
      const double d = double(xv[r * N + c]) - mean;
      var += d * d;
    }
    const double inv_std = 1.0 / std::sqrt(var / double(N) + eps);
    for (std::size_t c = 0; c < N; ++c) {
      ref_rms_na[r * N + c] = double(xv[r * N + c]) * inv_rms;
      ref_rms[r * N + c] = ref_rms_na[r * N + c] * double(wv[c]);
      ref_ln_na[r * N + c] = (double(xv[r * N + c]) - mean) * inv_std;
      ref_ln[r * N + c] = ref_ln_na[r * N + c] * double(wv[c]) + double(bv[c]);
    }
  }

  const auto sx = make_buf(rt, xv);
  const auto sp = make_buf(rt, pv);
  const auto sdy = make_buf(rt, dyv);
  const auto sw = make_buf(rt, wv);
  const auto sb = make_buf(rt, bv);

  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    run_online("online softmax", std::move(g).finish({g.emit(Op::softmax, {x})}),
               std::array<Storage, 1>{make_buf(rt, xv)}, ref_sm, 2e-5);
  }
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    run_online("online log_softmax", std::move(g).finish({g.emit(Op::log_softmax, {x})}),
               std::array<Storage, 1>{make_buf(rt, xv)}, ref_lsm, 1e-4);
  }
  {
    GraphBuilder g;
    auto p = g.input("p", {DType::f32, {Extent(M), Extent(N)}});
    auto dy = g.input("dy", {DType::f32, {Extent(M), Extent(N)}});
    run_online("online softmax_bwd", std::move(g).finish({g.emit(Op::softmax_bwd, {p, dy})}),
               std::array<Storage, 2>{make_buf(rt, pv), make_buf(rt, dyv)}, ref_smbwd, 2e-5);
  }
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    run_online("online rmsnorm_no_affine",
               std::move(g).finish({g.emit(Op::rmsnorm_no_affine, {x}, NormParams{eps})}),
               std::array<Storage, 1>{make_buf(rt, xv)}, ref_rms_na, 2e-5);
  }
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    auto w = g.input("w", {DType::f32, {1, Extent(N)}});
    run_online("online rmsnorm",
               std::move(g).finish({g.emit(Op::rmsnorm, {x, w}, NormParams{eps})}),
               std::array<Storage, 2>{make_buf(rt, xv), make_buf(rt, wv)}, ref_rms, 2e-5);
  }
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    run_online("online layernorm_no_affine",
               std::move(g).finish({g.emit(Op::layernorm_no_affine, {x}, NormParams{eps})}),
               std::array<Storage, 1>{make_buf(rt, xv)}, ref_ln_na, 1e-3);
  }
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    auto w = g.input("w", {DType::f32, {1, Extent(N)}});
    auto b = g.input("b", {DType::f32, {1, Extent(N)}});
    run_online("online layernorm",
               std::move(g).finish({g.emit(Op::layernorm, {x, w, b}, NormParams{eps})}),
               std::array<Storage, 3>{make_buf(rt, xv), make_buf(rt, wv), make_buf(rt, bv)},
               ref_ln, 1e-3);
  }

  // 3. Stage-2 online apply auto-fuses with downstream pointwise op (3 -> 2 steps).
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {Extent(M), Extent(N)}});
    auto r = g.input("r", {DType::f32, {Extent(M), Extent(N)}});
    auto y = g.emit(Op::add, {g.emit(Op::softmax, {x}), r});
    OptStats stats;
    const auto plan = compile(std::move(g).finish({y}), tight_hw, {}, PassFlags::all(), &stats);
    check(stats.online_decompositions == 1 && stats.fusions_vertical >= 1 && plan.steps.size() == 2,
          "online softmax stage-2 apply must fuse with downstream add");
    std::array ins{make_buf(rt, xv), make_buf(rt, dyv)};
    const auto out = read_buf(Executable(Device::cpu(), plan).run(ins)[0]);
    std::vector<double> ref_add(M * N);
    for (std::size_t i = 0; i < M * N; ++i) ref_add[i] = ref_sm[i] + double(dyv[i]);
    assert_near("online softmax + fused add", out, ref_add, 2e-5);
  }

  // 4. f16 online softmax under tight budget (f16 io_b=2 fits N=16387 in 99KB, overflows at N=20003).
  {
    constexpr std::size_t NF16 = 20003;
    std::vector<float> xf16(M * NF16);
    for (std::size_t i = 0; i < M * NF16; ++i) xf16[i] = float(std::sin(0.019 * i));
    GraphBuilder g;
    auto x = g.input("x", {DType::f16, {Extent(M), Extent(NF16)}});
    auto y = g.emit(Op::softmax, {x});
    OptStats stats;
    const auto plan = compile(std::move(g).finish({y}), tight_hw, {}, PassFlags::all(), &stats);
    check(stats.online_decompositions == 1 && plan.steps.size() == 2,
          "f16 online softmax at N=20003 under 99KB must decompose cleanly");
    std::array ins{make_buf(rt, xf16, DType::f16)};
    const auto out = read_buf(Executable(Device::cpu(), plan).run(ins)[0], DType::f16);
    for (std::size_t r = 0; r < M; ++r) {
      double s = 0.0;
      for (std::size_t c = 0; c < NF16; ++c) s += out[r * NF16 + c];
      check(std::abs(s - 1.0) < 2e-2, "f16 online softmax row sum must be ~1");
    }
  }
  (void)sx; (void)sp; (void)sdy; (void)sw; (void)sb;
}

}  // namespace

int main() try {
  auto& rt = HostRuntime::instance();
  test_conv2d_cost_algo_selection(rt);
  test_online_row_ops_and_row_max(rt);
  std::cout << "opt_algo_select passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
