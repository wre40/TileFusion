module tilefusion.builtins;
import std;

namespace tilefusion {
namespace {

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr char view_transform[] = {
#embed "ops/view_transform.pce" suffix(,)
  '\0'
};
constexpr char conv2d_rhs_view_src[] = {
#embed "ops/conv2d_rhs_view.pce" suffix(,)
  '\0'
};
#pragma clang diagnostic pop

template <std::size_t R, std::size_t C>
std::vector<float> kronecker(const float (&m)[R][C]) {
  std::vector<float> out((R * R) * (C * C));
  for (std::size_t r0 = 0; r0 < R; ++r0)
    for (std::size_t r1 = 0; r1 < R; ++r1)
      for (std::size_t c0 = 0; c0 < C; ++c0)
        for (std::size_t c1 = 0; c1 < C; ++c1)
          out[(r0 * R + r1) * (C * C) + (c0 * C + c1)] = m[r0][c0] * m[r1][c1];
  return out;
}

}  // namespace

Winograd3x3Symbolic winograd_symbolic(const ConvGeometry& geom, WinogradTile tile) {
  if (geom.kh != 3 || geom.kw != 3 || geom.stride != 1 || geom.groups != 1 || geom.batch <= 0)
    throw std::invalid_argument("Winograd 3x3 requires kh=3, kw=3, stride=1, groups=1");
  static constexpr float G2[4][3] = {
      {1.f, 0.f, 0.f}, {0.5f, 0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.f, 0.f, 1.f},
  };
  static constexpr float BT2[4][4] = {
      {1.f, 0.f, -1.f, 0.f}, {0.f, 1.f, 1.f, 0.f}, {0.f, -1.f, 1.f, 0.f}, {0.f, 1.f, 0.f, -1.f},
  };
  static constexpr float AT2[2][4] = {
      {1.f, 1.f, 1.f, 0.f}, {0.f, 1.f, -1.f, -1.f},
  };
  static constexpr float G4[6][3] = {
      {1.f, 0.f, 0.f},
      {0.729537204f, 0.547152903f, 0.410364677f},
      {0.729537204f, -0.547152903f, 0.410364677f},
      {0.346843988f, 0.520265982f, 0.780398973f},
      {0.346843988f, -0.520265982f, 0.780398973f},
      {0.f, 0.f, 1.f},
  };
  static constexpr float BT4[6][6] = {
      {0.390358046f, 0.f, -0.867462324f, 0.f, 0.308431049f, 0.f},
      {0.f, 0.548286929f, 0.731049239f, -0.24368308f, -0.324910773f, 0.f},
      {0.f, -0.548286929f, 0.731049239f, 0.24368308f, -0.324910773f, 0.f},
      {0.f, -0.407922009f, -0.271948006f, 0.725194682f, 0.483463121f, 0.f},
      {0.f, 0.407922009f, -0.271948006f, -0.725194682f, 0.483463121f, 0.f},
      {0.f, 0.390358046f, 0.f, -0.867462324f, 0.f, 0.308431049f},
  };
  static constexpr float AT4[4][6] = {
      {2.56175071f, 2.22224604f, 2.22224604f, 0.78531914f, 0.78531914f, 0.f},
      {0.f, 1.66668453f, -1.66668453f, 1.17797871f, -1.17797871f, 0.f},
      {0.f, 1.2500134f, 1.2500134f, 1.76696806f, 1.76696806f, 0.f},
      {0.f, 0.937510047f, -0.937510047f, 2.6504521f, -2.6504521f, 3.24221574f},
  };
  static const pce::SymbolicProgram input_prog = pce::parse_template(conv2d_rhs_view_src);
  static const pce::SymbolicProgram untile_prog = pce::parse_template(view_transform);

  const std::size_t m = static_cast<std::size_t>(tile);
  const std::size_t alpha = m + 2;
  const std::size_t planes = alpha * alpha;
  const std::size_t out_sq = m * m;
  const auto [oh, ow] = geom.output_hw();
  const auto th = (oh + static_cast<std::int64_t>(m) - 1) / static_cast<std::int64_t>(m);
  const auto tw = (ow + static_cast<std::int64_t>(m) - 1) / static_cast<std::int64_t>(m);
  const auto tiles = static_cast<std::size_t>(geom.batch * th * tw);
  const auto out_pixels = static_cast<std::size_t>(geom.batch * oh * ow);

  const pce::View patch_view = pce::WindowView{
      .layout = pce::WindowLayout::tap_x_pos_ch,
      .inverse = false,
      .h = geom.height,
      .w = geom.width,
      .out_h = th,
      .out_w = tw,
      .kh = static_cast<std::int64_t>(alpha),
      .kw = static_cast<std::int64_t>(alpha),
      .stride = static_cast<std::int64_t>(m),
      .pad = geom.padding,
      .channels = static_cast<std::int64_t>(geom.cin),
      .batch = geom.batch,
  };
  const pce::View untile_view = pce::Untile2dView{
      .oh = oh,
      .ow = ow,
      .th = th,
      .tw = tw,
      .m = static_cast<std::int64_t>(m),
      .cout = static_cast<std::int64_t>(geom.cout),
      .batch = geom.batch,
  };

  pce::Options input_opts;
  input_opts.views.emplace("B", patch_view);

  pce::Options untile_opts;
  untile_opts.views.emplace("X", untile_view);

  const ProblemShape filter_shape{planes, geom.cin * geom.cout, 9};
  const ProblemShape input_shape{planes, tiles * geom.cin, planes};
  const ProblemShape bmm_shape{tiles, geom.cout, geom.cin, planes};
  const ProblemShape inv_shape{out_sq, tiles * geom.cout, planes};
  const ProblemShape untile_shape{out_pixels, geom.cout};

  auto g_mat = (tile == WinogradTile::f4x4) ? kronecker(G4) : kronecker(G2);
  auto bt_mat = (tile == WinogradTile::f4x4) ? kronecker(BT4) : kronecker(BT2);
  auto at_mat = (tile == WinogradTile::f4x4) ? kronecker(AT4) : kronecker(AT2);

  return {
      m,
      planes,
      tiles,
      std::move(g_mat),
      std::move(bt_mat),
      std::move(at_mat),
      builtin_symbolic(Op::gemm, filter_shape),
      filter_shape,
      {input_prog, std::move(input_opts)},
      input_shape,
      builtin_symbolic(Op::gemm, bmm_shape),
      bmm_shape,
      builtin_symbolic(Op::gemm, inv_shape),
      inv_shape,
      {untile_prog, std::move(untile_opts)},
      untile_shape,
  };
}

Winograd3x3Plan lower_conv2d_winograd(const ConvGeometry& geom,
                                      const common::HardwareProfile& hw,
                                      DType storage, WinogradTile tile) {
  auto sym = winograd_symbolic(geom, tile);
  return {
      sym.tile_out,
      sym.planes,
      sym.tiles,
      std::move(sym.g_matrix),
      std::move(sym.bt_matrix),
      std::move(sym.at_matrix),
      schedule_and_specialize(sym.filter.program, sym.filter.options, sym.filter_shape, hw, storage),
      schedule_and_specialize(sym.input.program, sym.input.options, sym.input_shape, hw, storage),
      schedule_and_specialize(sym.bmm.program, sym.bmm.options, sym.bmm_shape, hw, storage),
      schedule_and_specialize(sym.inverse.program, sym.inverse.options, sym.inverse_shape, hw, storage),
      schedule_and_specialize(sym.untile.program, sym.untile.options, sym.untile_shape, hw, storage),
  };
}

}  // namespace tilefusion
