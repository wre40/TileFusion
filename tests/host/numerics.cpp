#include <tilefusion/host/execution.hpp>
#include "pce_oracle.hpp"

using namespace tilefusion;
using namespace tilefusion::host;

namespace {

auto& rt = HostRuntime::instance();
using Dims = std::vector<std::size_t>;

void compare(Device device, Op op, std::initializer_list<Dims> shapes, DType dtype = DType::f32,
             const OpParams& params = {}) {
  GraphBuilder builder;
  std::vector<ValueId> args;
  std::vector<Storage> sources;
  std::vector<std::vector<float>> data;
  for (const auto& s : shapes) {
    const auto seed = args.size() + 1;
    Shape gshape;
    std::size_t total = 1;
    for (auto d : s) {
      gshape.emplace_back(static_cast<Extent>(d));
      total *= d;
    }
    const std::size_t inner = s.empty() ? 1 : s.back();
    args.push_back(builder.input("x" + std::to_string(seed), {dtype, std::move(gshape)}));
    auto& x = data.emplace_back(total);
    const bool half = dtype == DType::f16;
    auto& src = sources.emplace_back(rt.allocate(Device::cpu(), total * (half ? 2 : 4)));
    for (std::size_t i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>(0.45 * std::sin(0.37 * i + seed) + 0.1 * std::cos(i * seed));
      if (op == Op::adamw_step && seed == 4) x[i] = 0.01f + x[i] * x[i];
      if (op == Op::softmax || op == Op::log_softmax) x[i] += 100;
      if ((op == Op::layernorm || op == Op::rmsnorm) && seed == 1 && i < inner) x[i] = 0;
      if (half) {
        auto y = static_cast<_Float16>(x[i]);
        static_cast<_Float16*>(src.data())[i] = y;
        x[i] = static_cast<float>(y);
      } else static_cast<float*>(src.data())[i] = x[i];
    }
  }
  auto ids = builder.emit_all(op, std::move(args), params);
  const auto hw = rt.profile(device);
  const auto plan = compile(std::move(builder).finish(ids), hw);
  const bool tf32_dot =
      dtype == DType::f32 && hw.cuda && hw.cuda->tf32 && builtin_profile(op).has_dot;
  const auto& scheduled = std::get<ScheduledKernel>(plan.steps.front().action);
  const auto& shape = scheduled.shape;
  std::vector<pce::Input> inputs;
  for (auto& row : data) inputs.emplace_back(row);
  auto oracle = pce::run_oracle(
      scheduled.kernel,
      {{"B", shape.batch}, {"M", shape.m}, {"N", shape.n}, {"K", shape.k}, {"H", shape.n / 2}},
      inputs);
  auto results = Executable(device, plan).run(sources);
  const auto name = op_table[std::to_underlying(op)].name;
  if (results.size() != oracle.size()) throw std::runtime_error("wrong output count");
  double worst = 0;
  for (std::size_t j = 0; j < results.size(); ++j) {
    const auto out = rt.cpu(results[j]);
    if (oracle[j].size() * dtype_byte_width(dtype) != out.size()) throw std::runtime_error("size");
    for (std::size_t i = 0; i < oracle[j].size(); ++i) {
      const float actual = dtype == DType::f32 ? static_cast<float*>(out.data())[i]
          : static_cast<float>(static_cast<_Float16*>(out.data())[i]);
      const float expected = oracle[j][i];
      if (actual == expected) continue;
      const double error = std::abs(actual - expected) / (1.0 + std::abs(expected));
      const double tol = tf32_dot ? 3e-3 : (dtype == DType::f32 ? 1e-5 : 1e-3);
      if (!(error <= tol))
        throw std::runtime_error(std::format("{}[{}][{}] got {}, expected {}", name, j, i, actual, expected));
      worst = std::max(worst, error);
    }
  }
  std::cout << name << " " << dtype_name(dtype) << " max scaled error " << worst << std::endl;
}

void compare_external_indices(Device device) {
  auto make_f32 = [&](std::span<const float> vals) {
    auto s = rt.allocate(Device::cpu(), vals.size_bytes());
    std::memcpy(s.data(), vals.data(), vals.size_bytes());
    return s;
  };
  auto make_i32 = [&](std::span<const std::int32_t> vals) {
    auto s = rt.allocate(Device::cpu(), vals.size_bytes());
    std::memcpy(s.data(), vals.data(), vals.size_bytes());
    return s;
  };
  const auto hw = rt.profile(device);
  // argmax_rows with ties (must pick first winning index)
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {3, 5}});
    auto y = g.emit(Op::argmax_rows, {x});
    const float vals[] = {1, 5, 5, 2, 0,  -4, -1, -2, -1, -9,  0, 0, 0, 0, 1};
    auto out = rt.cpu(Executable(device, compile(std::move(g).finish({y}), hw))
                          .run(std::array{make_f32(vals)}).at(0));
    const auto* got = static_cast<const std::int32_t*>(out.data());
    if (got[0] != 1 || got[1] != 1 || got[2] != 4) throw std::runtime_error("argmax_rows mismatch");
  }
  // gather_rows + scatter_add_rows (with duplicate indices!)
  {
    GraphBuilder g;
    auto tbl = g.input("t", {DType::f32, {4, 3}});
    auto idx = g.input("i", {DType::i32, {5}});
    auto gathered = g.emit(Op::gather_rows, {tbl, idx});
    auto scattered = g.emit(Op::scatter_add_rows, {gathered, idx}, ScatterParams{4});
    const float tvals[] = {1, 2, 3,  4, 5, 6,  7, 8, 9,  10, 11, 12};
    const std::int32_t ivals[] = {2, 0, 2, 3, 2};
    auto res = Executable(device, compile(std::move(g).finish({gathered, scattered}), hw))
                   .run(std::array{make_f32(tvals), make_i32(ivals)});
    const auto g_cpu = rt.cpu(res[0]), s_cpu = rt.cpu(res[1]);
    const auto* gv = static_cast<const float*>(g_cpu.data());
    const auto* sv = static_cast<const float*>(s_cpu.data());
    if (gv[0] != 7 || gv[3] != 1 || gv[9] != 10) throw std::runtime_error("gather_rows mismatch");
    // Row 0 hit 1x, row 1 hit 0x, row 2 hit 3x, row 3 hit 1x.
    if (sv[0] != 1 || sv[3] != 0 || sv[6] != 21 || sv[9] != 10)
      throw std::runtime_error("scatter_add_rows mismatch");
  }
  // gather_cols + scatter_cols
  {
    GraphBuilder g;
    auto x = g.input("x", {DType::f32, {3, 4}});
    auto idx = g.input("i", {DType::i32, {3, 1}});
    auto picked = g.emit(Op::gather_cols, {x, idx});
    auto back = g.emit(Op::scatter_cols, {picked, idx}, ScatterParams{4});
    const float xvals[] = {1, 2, 3, 4,  5, 6, 7, 8,  9, 10, 11, 12};
    const std::int32_t ivals[] = {2, 0, 3};
    auto res = Executable(device, compile(std::move(g).finish({picked, back}), hw))
                   .run(std::array{make_f32(xvals), make_i32(ivals)});
    const auto p_cpu = rt.cpu(res[0]), b_cpu = rt.cpu(res[1]);
    const auto* pv = static_cast<const float*>(p_cpu.data());
    const auto* bv = static_cast<const float*>(b_cpu.data());
    if (pv[0] != 3 || pv[1] != 5 || pv[2] != 12) throw std::runtime_error("gather_cols mismatch");
    if (bv[2] != 3 || bv[0] != 0 || bv[4] != 5 || bv[11] != 12)
      throw std::runtime_error("scatter_cols mismatch");
  }
  std::cout << "external index atoms (argmax/gather/scatter): exact\n";
}

void run(Device device) {
  const Dims x{37, 32}, w{32}, key{41, 32}, half{37, 16};
  compare(device, Op::add, {x, x});
  compare(device, Op::mul, {x, x});
  // General N-D broadcast (e.g. NCHW [B, C, H, W] * [1, C, 1, 1]) and 3D broadcast gemm.
  compare(device, Op::mul, {{2, 4, 5, 6}, {1, 4, 1, 1}});
  compare(device, Op::add, {{2, 4, 5, 6}, {1, 4, 1, 1}});
  compare(device, Op::reduce_sum, {{37, 41}});
  compare(device, Op::gemm, {{7, 17}, {17, 11}});
  compare(device, Op::gemm, {{3, 7, 17}, {17, 11}});
  compare(device, Op::gemm, {{3, 7, 17}, {3, 17, 11}});
  compare(device, Op::gemm_bias, {{37, 64}, {64, 32}, w});
  compare(device, Op::rmsnorm, {x, w});
  compare(device, Op::layernorm, {x, w, w});
  compare(device, Op::softmax, {x});
  compare(device, Op::log_softmax, {x});
  compare(device, Op::row_max, {{37, 9}});
  compare(device, Op::flash_attn_causal, {x, key, key});
  compare(device, Op::flash_attn_full, {x, key, key});
  compare(device, Op::flash_attn_causal, {{3, 13, 16}, {3, 13, 16}, {3, 13, 16}}, DType::f32,
          AttentionParams{0.25});
  // 4D GQA FlashAttention (Hq=4, Hkv=2) via zero-copy StridedView batch grouping.
  compare(device, Op::flash_attn_causal, {{2, 4, 19, 16}, {2, 2, 23, 16}, {2, 2, 23, 16}}, DType::f32,
          AttentionParams{0.25});
  // Multi-tile long-sequence online softmax (K > BK) and O(T) backward kernels.
  compare(device, Op::flash_attn_causal, {{2, 73, 32}, {2, 73, 32}, {2, 73, 32}}, DType::f32,
          AttentionParams{0.176776695});
  compare(device, Op::flash_attn_full, {{2, 73, 32}, {2, 97, 32}, {2, 97, 32}}, DType::f32,
          AttentionParams{0.176776695});
  compare(device, Op::flash_attn_bwd_dq_causal,
          {{2, 37, 16}, {2, 41, 16}, {2, 41, 16}, {2, 37, 16}, {2, 37, 1}, {2, 37, 1}},
          DType::f32, AttentionParams{0.25});
  compare(device, Op::flash_attn_bwd_dq_full,
          {{2, 37, 16}, {2, 41, 16}, {2, 41, 16}, {2, 37, 16}, {2, 37, 1}, {2, 37, 1}},
          DType::f32, AttentionParams{0.25});
  compare(device, Op::flash_attn_bwd_dkv_causal,
          {{2, 37, 16}, {2, 41, 16}, {2, 41, 16}, {2, 37, 16}, {2, 37, 1}, {2, 37, 1}},
          DType::f32, AttentionParams{0.25});
  compare(device, Op::flash_attn_bwd_dkv_full,
          {{2, 37, 16}, {2, 41, 16}, {2, 41, 16}, {2, 37, 16}, {2, 37, 1}, {2, 37, 1}},
          DType::f32, AttentionParams{0.25});
  compare(device, Op::swiglu, {x, x});
  compare(device, Op::rope, {x, half, half});
  compare(device, Op::rope, {{3, 13, 16}, {13, 8}, {13, 8}}, DType::f32);
  compare(device, Op::permute, {{2, 5, 3, 4}}, DType::f32, PermuteParams::from({0, 2, 1, 3}));
  compare(device, Op::permute, {{2, 6, 4, 5}}, DType::f32, PermuteParams::from({0, 2, 3, 1}));
  compare(device, Op::permute, {{2, 4, 5, 6}}, DType::f32, PermuteParams::from({0, 3, 1, 2}));
  compare(device, Op::avg_pool2d, {{2, 4, 4, 8}}, DType::f32, Pool2dParams{2, 2, 2, 0});
  compare(device, Op::avg_pool2d_bwd, {{2, 2, 2, 8}}, DType::f32, Pool2dParams{2, 2, 2, 0, 4, 4});
  compare(device, Op::spatial_unfold, {{2, 4, 4, 8}}, DType::f32, Pool2dParams{3, 3, 2, 1});
  compare(device, Op::spatial_fold, {{2, 2, 2, 8, 9}}, DType::f32, Pool2dParams{3, 3, 2, 1, 4, 4});
  compare(device, Op::conv2d_im2col, {{2, 4, 4, 4}, {3, 3, 4, 6}}, DType::f32, Conv2dParams{1, 1, 1});
  compare(device, Op::adamw_step, {x, x, x, x});
  compare(device, Op::gemm, {{37, 64}, {64, 32}}, DType::f16);
  compare(device, Op::swiglu, {x, x}, DType::f16);
  compare_external_indices(device);
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) throw std::invalid_argument("expected cpu or cuda");
  const auto device = std::string_view(argv[1]) == "cpu" ? Device::cpu() : Device::cuda();
  if (!rt.compiled(device.type)) throw std::runtime_error("configured backend missing");
  if (device.is_cuda() && !rt.available(device)) return 77;
  run(device);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << std::endl;
  return 1;
}
