module tilefusion.opt;
import std;

namespace tilefusion {
namespace {

double llc_adjusted_total(const Decision& d, double llc_resident_bytes,
                          const common::HardwareProfile& hw) {
  const auto& e = d.estimate;
  if (llc_resident_bytes <= 0.0 || !hw.llc_bytes || !hw.llc_bw_bytes_s ||
      e.dram_bytes <= 0.0 || e.mem_s <= 0.0) {
    return e.total_s;
  }
  const double hit = std::min(1.0, llc_resident_bytes / e.dram_bytes);
  const double old_io = std::max({e.mem_s, e.llc_s, e.onchip_s});
  const double new_io = std::max({e.mem_s * (1.0 - hit), e.llc_s, e.onchip_s});
  const double compute = e.dot_s + e.vec_s;
  const double saved = std::max(0.0, std::max(old_io, compute) - std::max(new_io, compute));
  return std::max(e.launch_s, e.total_s - saved);
}

std::optional<double> cost_of(const CostProfile& prof, ProblemShape shape,
                              const common::HardwareProfile& hw, DType storage) {
  auto d = try_select_schedule(prof, shape, hw, storage);
  if (!d) return std::nullopt;
  return d->estimate.total_s;
}

std::optional<double> winograd_total_cost(const ConvGeometry& geom,
                                          const common::HardwareProfile& hw,
                                          DType storage, WinogradTile tile) {
  const auto wino = winograd_symbolic(geom, tile);
  static const CostProfile input_prof = analyze_pce(wino.input.program);
  static const CostProfile untile_prof = analyze_pce(wino.untile.program);

  const auto d_filter = try_select_schedule(builtin_profile(Op::gemm), wino.filter_shape, hw, storage);
  const auto d_input = try_select_schedule(input_prof, wino.input_shape, hw, storage);
  const auto d_bmm = try_select_schedule(builtin_profile(Op::gemm, /*batched_gemm=*/true),
                                         wino.bmm_shape, hw, storage);
  const auto d_inv = try_select_schedule(builtin_profile(Op::gemm), wino.inverse_shape, hw, storage);
  const auto d_untile = try_select_schedule(untile_prof, wino.untile_shape, hw, storage);
  if (!d_filter || !d_input || !d_bmm || !d_inv || !d_untile) return std::nullopt;

  // Producer->consumer intermediates (U, V, M, T) that fit in LLC avoid cold-DRAM round-trips.
  const double io_b = static_cast<double>(dtype_bit_width(storage) / 8);
  const double cache = 0.75 * static_cast<double>(hw.llc_bytes);
  const double u_bytes = static_cast<double>(wino.planes) * geom.cin * geom.cout * io_b;
  const double v_bytes = static_cast<double>(wino.planes) * wino.tiles * geom.cin * io_b;
  const double m_bytes = static_cast<double>(wino.planes) * wino.tiles * geom.cout * io_b;
  const double t_bytes = static_cast<double>(wino.tile_out * wino.tile_out) * wino.tiles * geom.cout * io_b;
  const double u_hit = (u_bytes + v_bytes <= cache) ? u_bytes : 0.0;
  const double v_hit = (v_bytes <= cache) ? v_bytes : 0.0;
  const double m_hit = (m_bytes <= cache) ? m_bytes : 0.0;
  const double t_hit = (t_bytes <= cache) ? t_bytes : 0.0;

  return llc_adjusted_total(*d_filter, u_hit, hw) +
         llc_adjusted_total(*d_input, v_hit, hw) +
         llc_adjusted_total(*d_bmm, u_hit + v_hit + m_hit, hw) +
         llc_adjusted_total(*d_inv, m_hit + t_hit, hw) +
         llc_adjusted_total(*d_untile, t_hit, hw);
}

}  // namespace

bool is_winograd_eligible(const ConvGeometry& geom) {
  return geom.kh == 3 && geom.kw == 3 && geom.stride == 1 && geom.groups == 1;
}

ConvAlgo select_conv_algo(const ConvGeometry& geom,
                          const common::HardwareProfile& hw, DType storage) {
  if (!is_winograd_eligible(geom)) return ConvAlgo::im2col;

  const auto [oh, ow] = geom.output_hw();
  const ProblemShape im2col_shape{
      static_cast<std::size_t>(geom.batch * oh * ow), geom.cout, 9 * geom.cin};
  const auto c_im2col = cost_of(builtin_profile(Op::conv2d_im2col), im2col_shape, hw, storage);
  const auto c_w2 = winograd_total_cost(geom, hw, storage, WinogradTile::f2x2);
  // F(4x4, 3x3) uses higher-degree interpolation; require >=23-bit dot mantissa (exclude f16/bf16/TF32).
  const bool low_dot_prec = storage == DType::f16 || storage == DType::bf16 ||
                            (storage == DType::f32 && hw.cuda && hw.cuda->tf32);
  const bool allow_f4 = !low_dot_prec && oh >= 4 && ow >= 4;
  const auto c_w4 = allow_f4 ? winograd_total_cost(geom, hw, storage, WinogradTile::f4x4)
                             : std::nullopt;

  ConvAlgo best = ConvAlgo::im2col;
  double best_cost = c_im2col.value_or(std::numeric_limits<double>::infinity());
  if (c_w2 && *c_w2 < best_cost) {
    best = ConvAlgo::winograd_3x3;
    best_cost = *c_w2;
  }
  if (c_w4 && *c_w4 < best_cost) {
    best = ConvAlgo::winograd_f4x4;
  }
  return best;
}

std::optional<OnlineDecomposition> select_online_decomposition(
    Op op, ProblemShape shape, const OpParams& params, const common::HardwareProfile& hw,
    DType storage) {
  auto decomp = online_symbolic(op, shape, params);
  if (!decomp) return std::nullopt;

  const auto c_direct = cost_of(builtin_profile(op), shape, hw, storage);
  const auto c_reduce = cost_of(decomp->reduce_profile, decomp->reduce_shape, hw, storage);
  const auto c_apply = cost_of(decomp->apply_profile, decomp->apply_shape, hw, storage);
  if (!c_reduce || !c_apply) return std::nullopt;

  // Pick online two-stage decomposition when full-axis violates hardware hard constraints
  // (onchip_budget_bytes / reg_per_unit_bytes) or when the CostModel predicts lower latency.
  if (!c_direct || (*c_reduce + *c_apply < *c_direct)) return decomp;
  return std::nullopt;
}

}  // namespace tilefusion
