module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

ValueId Tape::conv2d(ValueId x, ValueId w, Conv2d spec, std::optional<ValueId> bias) {
  const auto xs = shape(x), ws = shape(w);
  if (xs.rank() != 4 || ws.rank() != 4)
    throw std::invalid_argument("Conv2d: expected NCHW input [B, Cin, H, W] and OIHW weight [Cout, Cin/g, Kh, Kw]");
  const Extent cin = xs[1], h = xs[2], width = xs[3];
  const Extent cout = ws[0], cin_g = ws[1], kh = ws[2], kw = ws[3];
  const Extent stride = spec.stride, pad = spec.padding, groups = spec.groups;
  if (stride <= 0 || pad < 0 || groups <= 0 || cin % groups != 0 || cout % groups != 0 ||
      cin_g != cin / groups) {
    throw std::invalid_argument("Conv2d: invalid stride, padding, groups or channel geometry");
  }
  const bool depthwise = (groups == cin && cout == cin && groups > 1);
  if (groups != 1 && !depthwise)
    throw std::invalid_argument("Conv2d supports groups=1 or depthwise (groups == cin == cout)");
  if (bias && (shape(*bias).rank() != 1 || shape(*bias)[0] != cout))
    throw std::invalid_argument("Conv2d: bias must have shape [Cout]");
  (void)spatial_output_hw(h, width, kh, kw, stride, pad);

  const auto to_nhwc = PermuteParams::from({0, 2, 3, 1});
  const auto to_nchw = PermuteParams::from({0, 3, 1, 2});
  auto x_nhwc = permute(x, to_nhwc);

  const Conv2dParams kern_params{stride, pad, groups};
  ValueId out_nhwc = [&] {
    if (kh == 1 && kw == 1 && stride == 1 && pad == 0 && groups == 1) {
      auto w_io = emit(Op::transpose, {reshape(w, TensorShape::from({cout, cin}))});
      return bias ? emit(Op::gemm_bias, {x_nhwc, w_io, *bias}) : emit(Op::gemm, {x_nhwc, w_io});
    }
    if (depthwise) {
      auto w_hwc = permute(reshape(w, TensorShape::from({cin, kh, kw})),
                           PermuteParams::from({1, 2, 0}));
      auto y = emit(Op::conv2d_depthwise, {x_nhwc, w_hwc}, kern_params);
      return bias ? emit(Op::add_row, {y, *bias}) : y;
    }
    auto w_hwio = permute(w, PermuteParams::from({2, 3, 1, 0}));
    const Op op = (kh == 3 && kw == 3 && stride == 1) ? Op::conv2d_winograd_3x3 : Op::conv2d_im2col;
    auto y = emit(op, {x_nhwc, w_hwio}, kern_params);
    return bias ? emit(Op::add_row, {y, *bias}) : y;
  }();
  return permute(out_nhwc, to_nchw);
}

}  // namespace tilefusion::frontend
