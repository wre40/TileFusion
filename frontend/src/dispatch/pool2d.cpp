module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

ValueId Tape::avg_pool2d(ValueId x, Pool2d spec) {
  const auto xs = shape(x);
  if (xs.rank() != 4) throw std::invalid_argument("AvgPool2d: expected NCHW input [B, C, H, W]");
  auto x_nhwc = permute(x, PermuteParams::from({0, 2, 3, 1}));
  auto y_nhwc = emit(Op::avg_pool2d, {x_nhwc}, Pool2dParams{spec.kh, spec.kw, spec.stride, spec.padding});
  return permute(y_nhwc, PermuteParams::from({0, 3, 1, 2}));
}

ValueId Tape::max_pool2d(ValueId x, Pool2d spec) {
  const auto xs = shape(x);
  if (xs.rank() != 4) throw std::invalid_argument("MaxPool2d: expected NCHW input [B, C, H, W]");
  const auto [oh, ow] = spatial_output_hw(xs[2], xs[3], spec.kh, spec.kw, spec.stride, spec.padding);
  auto x_nhwc = permute(x, PermuteParams::from({0, 2, 3, 1}));
  auto unfolded = emit(Op::spatial_unfold, {x_nhwc},
                       Pool2dParams{spec.kh, spec.kw, spec.stride, spec.padding});
  auto y_col = emit(Op::row_max, {unfolded});
  auto y_nhwc = reshape(y_col, TensorShape::from({xs[0], oh, ow, xs[1]}));
  return permute(y_nhwc, PermuteParams::from({0, 3, 1, 2}));
}

ValueId Tape::global_avg_pool2d(ValueId x) {
  const auto xs = shape(x);
  if (xs.rank() != 4)
    throw std::invalid_argument("GlobalAvgPool2d: expected NCHW input [B, C, H, W]");
  const Extent hw = xs[2] * xs[3];
  auto flat = reshape(x, TensorShape::from({xs[0], xs[1], hw}));
  return scale(emit(Op::reduce_sum, {flat}), 1.0f / static_cast<float>(hw));
}

}  // namespace tilefusion::frontend
