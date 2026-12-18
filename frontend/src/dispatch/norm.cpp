module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

ValueId Tape::norm(ValueId x, bool center, std::optional<ValueId> w, std::optional<ValueId> b,
                   NormParams params) {
  if (b && (!center || !w)) throw std::invalid_argument("bias requires affine LayerNorm");
  if (!w) return emit(center ? Op::layernorm_no_affine : Op::rmsnorm_no_affine, {x}, params);
  if (!center) return emit(Op::rmsnorm, {x, *w}, params);
  if (b) return emit(Op::layernorm, {x, *w, *b}, params);
  return emit(Op::mul_row, {norm(x, true, {}, {}, params), *w});
}

ValueId Tape::group_norm(ValueId x, Extent groups, std::optional<ValueId> w,
                         std::optional<ValueId> b, NormParams params) {
  const auto xs = shape(x);
  if (xs.rank() != 4 || groups <= 0 || xs[1] % groups != 0)
    throw std::invalid_argument("GroupNorm: expected NCHW input [B, C, H, W] with C divisible by groups");
  const Extent batch = xs[0], channels = xs[1], h = xs[2], width = xs[3];
  if (w && (shape(*w).rank() != 1 || shape(*w)[0] != channels))
    throw std::invalid_argument("GroupNorm: weight must have shape [C]");
  if (b && (shape(*b).rank() != 1 || shape(*b)[0] != channels))
    throw std::invalid_argument("GroupNorm: bias must have shape [C]");

  const Extent group_size = (channels / groups) * h * width;
  auto grouped = reshape(x, TensorShape::from({batch, groups, group_size}));
  auto normed = emit(Op::layernorm_no_affine, {grouped}, params);
  auto out = reshape(normed, xs);
  const auto ch_bcast = TensorShape::from({1, channels, 1, 1});
  if (w) out = mul(out, reshape(*w, ch_bcast));
  if (b) out = add(out, reshape(*b, ch_bcast));
  return out;
}

}  // namespace tilefusion::frontend
