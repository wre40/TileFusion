module;
#include "tilefusion/common/shape.hpp"

export module tilefusion.ops;
import std;

export namespace tilefusion {

enum class Op {
  add, sub, mul, reduce_sum, gemm, gemm_bias, rmsnorm, layernorm, softmax,
  flash_attn_causal, flash_attn_full, swiglu, rope, adamw_step, cumsum,
  transpose, sum_rows, rsqrt, maximum, sigmoid, relu, relu_grad, scale, mul_row, add_row,
  mul_col, sub_col, sgd_step, gelu, gelu_grad, softmax_bwd, swiglu_bwd,
  rmsnorm_no_affine, layernorm_no_affine, flash_decode, adamw_update,
  conv2d_im2col, conv2d_winograd_3x3, conv2d_bwd_input, conv2d_bwd_weight,
  conv2d_depthwise, conv2d_depthwise_bwd_input, conv2d_depthwise_bwd_weight,
  log_softmax, row_max, permute, reshape, avg_pool2d, avg_pool2d_bwd, spatial_unfold, spatial_fold,
  argmax_rows, gather_rows, scatter_add_rows, gather_cols, scatter_cols,
  flash_attn_bwd_dq_causal, flash_attn_bwd_dq_full,
  flash_attn_bwd_dkv_causal, flash_attn_bwd_dkv_full, count
};

// Compile-time semantic parameters, independent of hardware scheduling.
struct AdamWOptions {
  double beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.01;
  auto operator<=>(const AdamWOptions&) const = default;
};
struct AdamWParams {
  double lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.01;
  std::uint64_t step = 1;  // One-based step for bias correction.
  constexpr AdamWOptions options() const { return {beta1, beta2, eps, weight_decay}; }
  auto operator<=>(const AdamWParams&) const = default;
};
struct NormParams {
  double eps = 1e-5;
  auto operator<=>(const NormParams&) const = default;
};
struct AttentionParams {
  double scale;
  auto operator<=>(const AttentionParams&) const = default;
};
struct Conv2dParams {
  std::int64_t stride = 1, padding = 0, groups = 1;
  // Set only when output spatial/kernel dims cannot be inferred from operands alone:
  // - conv2d*_bwd_input: target input (H, W)
  // - conv2d*_bwd_weight: target kernel (Kh, Kw)
  std::int64_t out_h = 0, out_w = 0;
  auto operator<=>(const Conv2dParams&) const = default;
};
struct Pool2dParams {
  std::int64_t kh = 0, kw = 0, stride = 1, padding = 0;
  // Set only for avg_pool2d_bwd / spatial_fold: target input (H, W).
  std::int64_t out_h = 0, out_w = 0;
  auto operator<=>(const Pool2dParams&) const = default;
};
struct PermuteParams {
  std::array<std::uint8_t, TensorShape::kMaxRank> order{};
  std::uint8_t rank = 0;
  auto operator<=>(const PermuteParams&) const = default;

  static PermuteParams from(std::span<const std::size_t> axes) {
    if (axes.empty() || axes.size() > TensorShape::kMaxRank)
      throw std::invalid_argument("Permute: rank must be in 1..8");
    PermuteParams p{};
    p.rank = static_cast<std::uint8_t>(axes.size());
    std::array<bool, TensorShape::kMaxRank> seen{};
    for (std::size_t i = 0; i < axes.size(); ++i) {
      if (axes[i] >= axes.size() || seen[axes[i]])
        throw std::invalid_argument("Permute: order must be a permutation of 0..rank-1");
      seen[axes[i]] = true;
      p.order[i] = static_cast<std::uint8_t>(axes[i]);
    }
    return p;
  }
  static PermuteParams from(std::initializer_list<std::size_t> axes) {
    return from(std::span<const std::size_t>(axes.begin(), axes.size()));
  }

  [[nodiscard]] bool is_valid() const noexcept {
    if (rank == 0 || rank > TensorShape::kMaxRank) return false;
    std::array<bool, TensorShape::kMaxRank> seen{};
    for (std::uint8_t i = 0; i < rank; ++i) {
      if (order[i] >= rank || seen[order[i]]) return false;
      seen[order[i]] = true;
    }
    return true;
  }
  [[nodiscard]] bool is_identity() const noexcept {
    for (std::uint8_t i = 0; i < rank; ++i)
      if (order[i] != i) return false;
    return true;
  }
  [[nodiscard]] PermuteParams inverse() const noexcept {
    PermuteParams inv{};
    inv.rank = rank;
    for (std::uint8_t i = 0; i < rank; ++i) inv.order[order[i]] = i;
    return inv;
  }
  // Compose first `a`, then `b`: result.order[i] = a.order[b.order[i]].
  [[nodiscard]] static PermuteParams compose(const PermuteParams& a, const PermuteParams& b) noexcept {
    PermuteParams out{};
    out.rank = a.rank;
    for (std::uint8_t i = 0; i < a.rank; ++i) out.order[i] = a.order[b.order[i]];
    return out;
  }
};
struct ReshapeParams {
  TensorShape target;
  auto operator<=>(const ReshapeParams&) const = default;
};
struct ReduceParams {
  std::int8_t axis = -1;
  bool keepdim = false;
  auto operator<=>(const ReduceParams&) const = default;
};
struct ScatterParams {
  std::int64_t size = 0;
  auto operator<=>(const ScatterParams&) const = default;
};

using OpParams = std::variant<std::monostate, AdamWParams, NormParams, AttentionParams,
                              AdamWOptions, Conv2dParams, PermuteParams, ReshapeParams,
                              Pool2dParams, ReduceParams, ScatterParams>;

inline std::pair<std::int64_t, std::int64_t> spatial_output_hw(
    std::int64_t h, std::int64_t w, std::int64_t kh, std::int64_t kw,
    std::int64_t stride, std::int64_t padding) {
  auto extent = [&](std::int64_t n, std::int64_t k) {
    if (n <= 0 || k <= 0 || stride <= 0 || padding < 0 ||
        padding > (std::numeric_limits<std::int64_t>::max() - n) / 2 || n + 2 * padding < k)
      throw std::invalid_argument("Spatial: invalid spatial geometry");
    return (n + 2 * padding - k) / stride + 1;
  };
  return {extent(h, kh), extent(w, kw)};
}

inline float attention_scale(const OpParams& params, std::size_t width) {
  if (auto* p = std::get_if<AttentionParams>(&params)) return float(p->scale);
  return 1.0f / std::sqrt(float(width));
}

inline bool is_conv_op(Op op) {
  return op == Op::conv2d_im2col || op == Op::conv2d_winograd_3x3 || op == Op::conv2d_bwd_input ||
         op == Op::conv2d_bwd_weight || op == Op::conv2d_depthwise ||
         op == Op::conv2d_depthwise_bwd_input || op == Op::conv2d_depthwise_bwd_weight;
}

inline bool is_pool_op(Op op) {
  return op == Op::avg_pool2d || op == Op::avg_pool2d_bwd ||
         op == Op::spatial_unfold || op == Op::spatial_fold;
}

inline bool is_attention_bwd_op(Op op) {
  return op == Op::flash_attn_bwd_dq_causal || op == Op::flash_attn_bwd_dq_full ||
         op == Op::flash_attn_bwd_dkv_causal || op == Op::flash_attn_bwd_dkv_full;
}

inline bool is_attention_op(Op op) {
  return op == Op::flash_attn_full || op == Op::flash_attn_causal || op == Op::flash_decode ||
         is_attention_bwd_op(op);
}

inline void validate_params(Op op, const OpParams& params) {
  if (std::holds_alternative<std::monostate>(params)) {
    if (is_conv_op(op) || is_pool_op(op) || op == Op::permute || op == Op::reshape ||
        op == Op::scatter_add_rows || op == Op::scatter_cols)
      throw std::invalid_argument("missing required op parameters");
    return;
  }
  auto f32 = [](double v) {
    return std::abs(v) <= std::numeric_limits<float>::max() && (v == 0 || float(v) != 0);
  };
  auto adamw = [&](const AdamWOptions& p) {
    auto beta = [&](double b) { return f32(b) && b >= 0 && float(b) < 1; };
    if (!beta(p.beta1) || !beta(p.beta2) || !f32(p.eps) || p.eps <= 0 ||
        !f32(p.weight_decay) || p.weight_decay < 0)
      throw std::invalid_argument("AdamW: expected f32 betas in [0,1), positive eps and nonnegative decay");
  };
  if (auto* p = std::get_if<AdamWOptions>(&params); p && op == Op::adamw_update) return adamw(*p);
  if (auto* p = std::get_if<AdamWParams>(&params); p && op == Op::adamw_step) {
    if (!p->step || !f32(p->lr) || p->lr < 0)
      throw std::invalid_argument("AdamW: expected positive step and nonnegative f32 lr");
    return adamw(p->options());
  }
  if (auto* p = std::get_if<NormParams>(&params); p &&
      (op == Op::rmsnorm || op == Op::layernorm || op == Op::rmsnorm_no_affine || op == Op::layernorm_no_affine)) {
    if (!f32(p->eps) || p->eps <= 0) throw std::invalid_argument("Norm: expected positive f32 eps");
    return;
  }
  if (auto* p = std::get_if<AttentionParams>(&params); p && is_attention_op(op)) {
    if (!f32(p->scale)) throw std::invalid_argument("Attention: expected finite f32 scale");
    return;
  }
  if (auto* p = std::get_if<Conv2dParams>(&params); p && is_conv_op(op)) {
    if (p->stride <= 0 || p->padding < 0 || p->groups <= 0)
      throw std::invalid_argument("Conv2d: invalid stride, padding, or groups");
    const bool depthwise = op == Op::conv2d_depthwise || op == Op::conv2d_depthwise_bwd_input ||
                           op == Op::conv2d_depthwise_bwd_weight;
    if (!depthwise && p->groups != 1)
      throw std::invalid_argument("Conv2d: grouped convolution requires depthwise or groups=1");
    if (op == Op::conv2d_winograd_3x3 && p->stride != 1)
      throw std::invalid_argument("Winograd 3x3 requires stride=1");
    const bool needs_out = op == Op::conv2d_bwd_input || op == Op::conv2d_bwd_weight ||
                           op == Op::conv2d_depthwise_bwd_input || op == Op::conv2d_depthwise_bwd_weight;
    if (needs_out && (p->out_h <= 0 || p->out_w <= 0))
      throw std::invalid_argument("Conv2d backward requires positive target out_h/out_w");
    return;
  }
  if (auto* p = std::get_if<PermuteParams>(&params); p && op == Op::permute) {
    if (!p->is_valid()) throw std::invalid_argument("Permute: invalid axis permutation");
    return;
  }
  if (auto* p = std::get_if<ReshapeParams>(&params); p && op == Op::reshape) {
    return;
  }
  if (auto* p = std::get_if<Pool2dParams>(&params); p && is_pool_op(op)) {
    if (p->kh <= 0 || p->kw <= 0 || p->stride <= 0 || p->padding < 0)
      throw std::invalid_argument("Pool2d: invalid kernel, stride, or padding");
    if ((op == Op::avg_pool2d_bwd || op == Op::spatial_fold) && (p->out_h <= 0 || p->out_w <= 0))
      throw std::invalid_argument("Pool2d backward/fold requires positive target out_h/out_w");
    return;
  }
  if (auto* p = std::get_if<ReduceParams>(&params); p && op == Op::reduce_sum) {
    return;
  }
  if (auto* p = std::get_if<ScatterParams>(&params);
      p && (op == Op::scatter_add_rows || op == Op::scatter_cols)) {
    if (p->size <= 0) throw std::invalid_argument("Scatter: target extent must be positive");
    return;
  }
  throw std::invalid_argument("constexpr arguments do not match operator");
}

enum class Tier { primitive, builtin, external, alias };
enum class ShapeRule {
  elementwise, broadcast_binary, reduce_sum, matmul, preserve_last, row_broadcast, col_broadcast,
  attention, attention_bwd, rotary, transpose, sum_rows, scale, sgd_step, adamw_update,
  conv2d, conv2d_bwd_input, conv2d_bwd_weight,
  conv2d_depthwise, conv2d_depthwise_bwd_input, conv2d_depthwise_bwd_weight,
  permute, reshape, pool2d, pool2d_bwd, spatial_unfold, spatial_fold,
  argmax_rows, gather_rows, scatter_add_rows, gather_cols, scatter_cols
};

struct OpMeta {
  Op op;
  std::string_view name;
  Tier tier;
  ShapeRule rule;
  std::size_t inputs;
  std::size_t outputs = 1;
};

inline constexpr std::array op_table{
    OpMeta{Op::add, "add", Tier::primitive, ShapeRule::broadcast_binary, 2},
    OpMeta{Op::sub, "sub", Tier::primitive, ShapeRule::broadcast_binary, 2},
    OpMeta{Op::mul, "mul", Tier::primitive, ShapeRule::broadcast_binary, 2},
    OpMeta{Op::reduce_sum, "reduce_sum", Tier::primitive, ShapeRule::reduce_sum, 1},
    OpMeta{Op::gemm, "gemm", Tier::builtin, ShapeRule::matmul, 2},
    OpMeta{Op::gemm_bias, "gemm_bias", Tier::builtin, ShapeRule::matmul, 3},
    OpMeta{Op::rmsnorm, "rmsnorm", Tier::builtin, ShapeRule::row_broadcast, 2},
    OpMeta{Op::layernorm, "layernorm", Tier::builtin, ShapeRule::row_broadcast, 3},
    OpMeta{Op::softmax, "softmax", Tier::builtin, ShapeRule::preserve_last, 1},
    OpMeta{Op::flash_attn_causal, "flash_attn_causal", Tier::builtin, ShapeRule::attention, 3, 2},
    OpMeta{Op::flash_attn_full, "flash_attn_full", Tier::builtin, ShapeRule::attention, 3, 2},
    OpMeta{Op::swiglu, "swiglu", Tier::builtin, ShapeRule::elementwise, 2},
    OpMeta{Op::rope, "rope", Tier::builtin, ShapeRule::rotary, 3},
    OpMeta{Op::adamw_step, "adamw_step", Tier::builtin, ShapeRule::elementwise, 4, 3},
    OpMeta{Op::cumsum, "cumsum", Tier::external, ShapeRule::preserve_last, 1},
    OpMeta{Op::transpose, "transpose", Tier::primitive, ShapeRule::transpose, 1},
    OpMeta{Op::sum_rows, "sum_rows", Tier::primitive, ShapeRule::sum_rows, 1},
    OpMeta{Op::rsqrt, "rsqrt", Tier::primitive, ShapeRule::elementwise, 1},
    OpMeta{Op::maximum, "maximum", Tier::primitive, ShapeRule::broadcast_binary, 2},
    OpMeta{Op::sigmoid, "sigmoid", Tier::primitive, ShapeRule::elementwise, 1},
    OpMeta{Op::relu, "relu", Tier::primitive, ShapeRule::elementwise, 1},
    OpMeta{Op::relu_grad, "relu_grad", Tier::primitive, ShapeRule::elementwise, 1},
    OpMeta{Op::scale, "scale", Tier::primitive, ShapeRule::scale, 2},
    OpMeta{Op::mul_row, "mul_row", Tier::primitive, ShapeRule::row_broadcast, 2},
    OpMeta{Op::add_row, "add_row", Tier::primitive, ShapeRule::row_broadcast, 2},
    OpMeta{Op::mul_col, "mul_col", Tier::primitive, ShapeRule::col_broadcast, 2},
    OpMeta{Op::sub_col, "sub_col", Tier::primitive, ShapeRule::col_broadcast, 2},
    OpMeta{Op::sgd_step, "sgd_step", Tier::primitive, ShapeRule::sgd_step, 3},
    OpMeta{Op::gelu, "gelu", Tier::primitive, ShapeRule::elementwise, 1},
    OpMeta{Op::gelu_grad, "gelu_grad", Tier::primitive, ShapeRule::elementwise, 2},
    OpMeta{Op::softmax_bwd, "softmax_bwd", Tier::builtin, ShapeRule::elementwise, 2},
    OpMeta{Op::swiglu_bwd, "swiglu_bwd", Tier::builtin, ShapeRule::elementwise, 3, 2},
    OpMeta{Op::rmsnorm_no_affine, "rmsnorm_no_affine", Tier::builtin, ShapeRule::preserve_last, 1},
    OpMeta{Op::layernorm_no_affine, "layernorm_no_affine", Tier::builtin, ShapeRule::preserve_last, 1},
    OpMeta{Op::flash_decode, "flash_decode", Tier::builtin, ShapeRule::attention, 3},
    OpMeta{Op::adamw_update, "adamw_update", Tier::builtin, ShapeRule::adamw_update, 7, 3},
    OpMeta{Op::conv2d_im2col, "conv2d_im2col", Tier::builtin, ShapeRule::conv2d, 2},
    OpMeta{Op::conv2d_winograd_3x3, "conv2d_winograd_3x3", Tier::builtin, ShapeRule::conv2d, 2},
    OpMeta{Op::conv2d_bwd_input, "conv2d_bwd_input", Tier::builtin, ShapeRule::conv2d_bwd_input, 2},
    OpMeta{Op::conv2d_bwd_weight, "conv2d_bwd_weight", Tier::builtin, ShapeRule::conv2d_bwd_weight, 2},
    OpMeta{Op::conv2d_depthwise, "conv2d_depthwise", Tier::builtin, ShapeRule::conv2d_depthwise, 2},
    OpMeta{Op::conv2d_depthwise_bwd_input, "conv2d_depthwise_bwd_input", Tier::builtin,
           ShapeRule::conv2d_depthwise_bwd_input, 2},
    OpMeta{Op::conv2d_depthwise_bwd_weight, "conv2d_depthwise_bwd_weight", Tier::builtin,
           ShapeRule::conv2d_depthwise_bwd_weight, 2},
    OpMeta{Op::log_softmax, "log_softmax", Tier::builtin, ShapeRule::preserve_last, 1},
    OpMeta{Op::row_max, "row_max", Tier::builtin, ShapeRule::sum_rows, 1},
    OpMeta{Op::permute, "permute", Tier::primitive, ShapeRule::permute, 1},
    OpMeta{Op::reshape, "reshape", Tier::alias, ShapeRule::reshape, 1},
    OpMeta{Op::avg_pool2d, "avg_pool2d", Tier::builtin, ShapeRule::pool2d, 1},
    OpMeta{Op::avg_pool2d_bwd, "avg_pool2d_bwd", Tier::builtin, ShapeRule::pool2d_bwd, 1},
    OpMeta{Op::spatial_unfold, "spatial_unfold", Tier::primitive, ShapeRule::spatial_unfold, 1},
    OpMeta{Op::spatial_fold, "spatial_fold", Tier::builtin, ShapeRule::spatial_fold, 1},
    OpMeta{Op::argmax_rows, "argmax_rows", Tier::external, ShapeRule::argmax_rows, 1},
    OpMeta{Op::gather_rows, "gather_rows", Tier::external, ShapeRule::gather_rows, 2},
    OpMeta{Op::scatter_add_rows, "scatter_add_rows", Tier::external, ShapeRule::scatter_add_rows, 2},
    OpMeta{Op::gather_cols, "gather_cols", Tier::external, ShapeRule::gather_cols, 2},
    OpMeta{Op::scatter_cols, "scatter_cols", Tier::external, ShapeRule::scatter_cols, 2},
    OpMeta{Op::flash_attn_bwd_dq_causal, "flash_attn_bwd_dq_causal", Tier::builtin, ShapeRule::attention_bwd, 6, 1},
    OpMeta{Op::flash_attn_bwd_dq_full, "flash_attn_bwd_dq_full", Tier::builtin, ShapeRule::attention_bwd, 6, 1},
    OpMeta{Op::flash_attn_bwd_dkv_causal, "flash_attn_bwd_dkv_causal", Tier::builtin, ShapeRule::attention_bwd, 6, 2},
    OpMeta{Op::flash_attn_bwd_dkv_full, "flash_attn_bwd_dkv_full", Tier::builtin, ShapeRule::attention_bwd, 6, 2},
};

consteval bool complete(std::span<const OpMeta> table) {
  if (table.size() != std::to_underlying(Op::count)) return false;
  for (std::size_t i = 0; i < table.size(); ++i) {
    if (!table[i].inputs || !table[i].outputs) return false;
    if (table[i].op != static_cast<Op>(i) || table[i].name.empty()) return false;
    for (std::size_t j = 0; j < i; ++j) {
      if (table[j].name == table[i].name) return false;
    }
  }
  return true;
}

static_assert(complete(op_table), "each graph op requires unique metadata");

}  // namespace tilefusion
