module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

std::vector<ValueId> Tape::vjp_nn(const Node& node, ValueId y, ValueId dy) {
  const auto& [op, a, params] = node;
  const auto x = a[0];
  auto sum_rows = [&](ValueId v) { return emit(Op::sum_rows, {v}); };
  switch (op) {
    case Op::conv2d_im2col:
    case Op::conv2d_winograd_3x3: {
      const auto xs = shape(x), ws = shape(a[1]);
      auto p_in = std::get<Conv2dParams>(params);
      p_in.out_h = xs[1];
      p_in.out_w = xs[2];
      auto p_w = std::get<Conv2dParams>(params);
      p_w.out_h = ws[0];
      p_w.out_w = ws[1];
      return {emit(Op::conv2d_bwd_input, {dy, a[1]}, p_in),
              emit(Op::conv2d_bwd_weight, {x, dy}, p_w)};
    }
    case Op::conv2d_depthwise: {
      const auto xs = shape(x), ws = shape(a[1]);
      auto p_in = std::get<Conv2dParams>(params);
      p_in.out_h = xs[1];
      p_in.out_w = xs[2];
      auto p_w = std::get<Conv2dParams>(params);
      p_w.out_h = ws[0];
      p_w.out_w = ws[1];
      return {emit(Op::conv2d_depthwise_bwd_input, {dy, a[1]}, p_in),
              emit(Op::conv2d_depthwise_bwd_weight, {x, dy}, p_w)};
    }
    case Op::avg_pool2d: {
      const auto xs = shape(x);
      auto p = std::get<Pool2dParams>(params);
      p.out_h = xs[1];
      p.out_w = xs[2];
      return {emit(Op::avg_pool2d_bwd, {dy}, p)};
    }
    case Op::spatial_unfold: {
      const auto xs = shape(x);
      auto p = std::get<Pool2dParams>(params);
      p.out_h = xs[1];
      p.out_w = xs[2];
      return {emit(Op::spatial_fold, {dy}, p)};
    }
    case Op::rope:
      return {rope(dy, a[1], scale(a[2], -1.0f)), a[1], a[2]};
    case Op::flash_attn_causal:
    case Op::flash_attn_full: {
      const bool causal = op == Op::flash_attn_causal;
      const auto lse = ids_.at(y.index() + 1);
      const auto di = sum_rows(mul(y, dy));
      const auto dq = emit(causal ? Op::flash_attn_bwd_dq_causal : Op::flash_attn_bwd_dq_full,
                           {x, a[1], a[2], dy, lse, di}, params);
      const auto dkv = emit_all(causal ? Op::flash_attn_bwd_dkv_causal : Op::flash_attn_bwd_dkv_full,
                                {x, a[1], a[2], dy, lse, di}, params);
      return {dq, dkv[0], dkv[1]};
    }
    case Op::flash_decode: {
      const auto factor = attention_scale(params, shape(x).back());
      const auto p = probabilities(x, a[1], false, factor);
      const auto dp = matmul(dy, swap_last2(a[2]));
      const auto ds = scale(emit(Op::softmax_bwd, {p, dp}), factor);
      return {matmul(ds, a[1]), matmul(swap_last2(ds), x), matmul(swap_last2(p), dy)};
    }
    case Op::rmsnorm:
    case Op::layernorm:
    case Op::rmsnorm_no_affine:
    case Op::layernorm_no_affine: {
      const bool center = op == Op::layernorm || op == Op::layernorm_no_affine;
      const float inv_w = 1.0f / static_cast<float>(shape(x).back());
      auto mean = [&](ValueId v) { return scale(sum_rows(v), inv_w); };
      auto centered = [&](ValueId v) { return center ? sub(v, mean(v)) : v; };
      const auto z = centered(x);
      const auto variance = mean(mul(z, z));
      const auto* norm = std::get_if<NormParams>(&params);
      const auto eps = static_cast<float>(norm ? norm->eps : NormParams{}.eps);
      const auto inv = emit(Op::rsqrt, {add(variance, full(TensorShape::scalar(), eps))});
      const auto normalized = mul(z, inv);
      const auto g = a.size() > 1 ? emit(Op::mul_row, {dy, a[1]}) : dy;
      const auto projection = mul(normalized, mean(mul(g, normalized)));
      std::vector result{mul(sub(centered(g), projection), inv)};
      if (a.size() > 1) result.push_back(reduce_to_shape(mul(dy, normalized), shape(a[1])));
      if (a.size() > 2) result.push_back(reduce_to_shape(dy, shape(a[2])));
      return result;
    }
    default:
      throw std::invalid_argument(std::format("no VJP for {}", op_table[std::to_underlying(op)].name));
  }
}

}  // namespace tilefusion::frontend
