module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

ValueId Tape::scale(ValueId x, float value) {
  return emit(Op::scale, {x, full(TensorShape::scalar(), value)});
}

ValueId Tape::reshape(ValueId x, TensorShape target) {
  if (shape(x) == target) return x;
  return emit(Op::reshape, {x}, ReshapeParams{target});
}

ValueId Tape::permute(ValueId x, PermuteParams spec) {
  if (spec.is_identity()) return x;
  return emit(Op::permute, {x}, spec);
}

ValueId Tape::swap_last2(ValueId x) {
  const auto r = shape(x).rank();
  if (r < 2) throw std::invalid_argument("transpose requires rank >= 2");
  if (r == 2) return emit(Op::transpose, {x});
  std::array<std::size_t, TensorShape::kMaxRank> order{};
  for (std::size_t i = 0; i < r; ++i) order[i] = i;
  std::swap(order[r - 2], order[r - 1]);
  return permute(x, PermuteParams::from(std::span<const std::size_t>(order.data(), r)));
}

ValueId Tape::transpose(ValueId x) { return swap_last2(x); }

ValueId Tape::transpose(ValueId x, std::int64_t dim0, std::int64_t dim1) {
  const auto r = shape(x).rank();
  const auto a0 = normalize_axis(dim0, r);
  const auto a1 = normalize_axis(dim1, r);
  if (a0 == a1) return x;
  if (r == 2) return emit(Op::transpose, {x});
  std::array<std::size_t, TensorShape::kMaxRank> order{};
  for (std::size_t i = 0; i < r; ++i) order[i] = i;
  std::swap(order[a0], order[a1]);
  return permute(x, PermuteParams::from(std::span<const std::size_t>(order.data(), r)));
}

ValueId Tape::sum(ValueId x) {
  const auto s = shape(x);
  if (s.rank() == 0) return x;
  if (s.rank() == 1) return emit(Op::reduce_sum, {x});
  const Extent k = s.back();
  const Extent m = static_cast<Extent>(s.numel() / static_cast<std::size_t>(k));
  if (m == 1) return emit(Op::reduce_sum, {reshape(x, TensorShape::from({k}))});
  auto flat = s.rank() == 2 ? x : reshape(x, TensorShape::from({m, k}));
  return emit(Op::reduce_sum, {emit(Op::reduce_sum, {flat})});
}

ValueId Tape::sum_cols(ValueId x) {
  const auto s = shape(x);
  if (s.rank() <= 1) return x;
  const Extent k = s.back();
  const Extent m = static_cast<Extent>(s.numel() / static_cast<std::size_t>(k));
  if (m == 1) return reshape(x, TensorShape::from({k}));
  auto flat = s.rank() == 2 ? x : reshape(x, TensorShape::from({m, k}));
  return emit(Op::reduce_sum, {emit(Op::transpose, {flat})});
}

ValueId Tape::reduce_to_shape(ValueId grad, const TensorShape& target) {
  const auto src = shape(grad);
  if (src == target) return grad;
  if (target.numel() == 1) return reshape(sum(grad), target);

  const std::size_t r = src.rank();
  const std::size_t pad = r - target.rank();
  std::array<bool, TensorShape::kMaxRank> reduce{};
  for (std::size_t i = 0; i < r; ++i) {
    const Extent td = i < pad ? 1 : target[i - pad];
    reduce[i] = (td == 1 && src[i] > 1);
  }

  // First reduce any contiguous trailing broadcast axes directly on contiguous memory
  // (critical for NCHW [B, C, H, W] -> [1, C, 1, 1] without permuting H*W!).
  std::size_t end = r;
  Extent suffix = 1;
  while (end > 0 && reduce[end - 1]) {
    suffix *= src[end - 1];
    --end;
  }
  ValueId cur = grad;
  if (suffix > 1) {
    const Extent prefix = static_cast<Extent>(src.numel() / static_cast<std::size_t>(suffix));
    cur = emit(Op::reduce_sum, {reshape(cur, TensorShape::from({prefix, suffix}))});
  }

  // Remaining axes are 0..end-1. Count how many still need reduction.
  std::size_t first_kept = 0;
  while (first_kept < end && reduce[first_kept]) ++first_kept;
  bool any_inner_reduce = false;
  for (std::size_t i = first_kept; i < end; ++i) any_inner_reduce |= reduce[i];

  if (!any_inner_reduce) {
    // Only a contiguous leading prefix 0..first_kept-1 remains to reduce.
    if (first_kept > 0) {
      Extent lead = 1, kept = 1;
      for (std::size_t i = 0; i < first_kept; ++i) lead *= src[i];
      for (std::size_t i = first_kept; i < end; ++i) kept *= src[i];
      if (lead > 1) {
        cur = emit(Op::reduce_sum, {emit(Op::transpose, {reshape(cur, TensorShape::from({lead, kept}))})});
      }
    }
    return reshape(cur, target);
  }

  // General case: permute remaining kept axes first and reduced axes last, then reduce_sum.
  std::array<Extent, TensorShape::kMaxRank> cur_dims{};
  for (std::size_t i = 0; i < end; ++i) cur_dims[i] = src[i];
  cur = reshape(cur, TensorShape::from(std::span<const Extent>(cur_dims.data(), end)));
  std::array<std::size_t, TensorShape::kMaxRank> order{};
  std::size_t pos = 0;
  Extent kept_prod = 1, red_prod = 1;
  for (std::size_t i = 0; i < end; ++i) {
    if (!reduce[i]) { order[pos++] = i; kept_prod *= src[i]; }
  }
  for (std::size_t i = 0; i < end; ++i) {
    if (reduce[i]) { order[pos++] = i; red_prod *= src[i]; }
  }
  cur = permute(cur, PermuteParams::from(std::span<const std::size_t>(order.data(), end)));
  cur = emit(Op::reduce_sum, {reshape(cur, TensorShape::from({kept_prod, red_prod}))});
  return reshape(cur, target);
}

ValueId Tape::mul_col(ValueId x, ValueId column) { return emit(Op::mul_col, {x, column}); }

ValueId Tape::sub_col(ValueId x, ValueId column) { return emit(Op::sub_col, {x, column}); }

ValueId Tape::linear(ValueId x, ValueId w, std::optional<ValueId> b) {
  return b ? emit(Op::gemm_bias, {x, w, *b}) : emit(Op::gemm, {x, w});
}

ValueId Tape::rope(ValueId x, ValueId cos, ValueId sin) {
  return emit(Op::rope, {x, cos, sin});
}

ValueId Tape::probabilities(ValueId q, ValueId k, bool causal, float factor,
                            std::optional<ValueId> mask) {
  auto s = scale(matmul(q, swap_last2(k)), factor);
  if (causal) {
    const auto dims = shape(s);
    const Extent sq = dims[dims.rank() - 2];
    const Extent sk = dims.back();
    std::vector<float> bias(static_cast<std::size_t>(sq * sk), 0.0f);
    for (Extent i = 0; i < sq; ++i) {
      for (Extent j = i + 1; j < sk; ++j)
        bias[static_cast<std::size_t>(i * sk + j)] = -std::numeric_limits<float>::infinity();
    }
    s = add(s, constant(TensorShape::from({sq, sk}), bias, "causal"));
  }
  return softmax(mask ? add(s, *mask) : s);
}

ValueId Tape::attention(ValueId q, ValueId k, ValueId v, bool causal, std::optional<ValueId> mask,
                        std::optional<AttentionParams> params) {
  OpParams specialization;
  if (params) specialization = *params;
  const auto qs = shape(q);
  if (qs.rank() < 2) throw std::invalid_argument("attention: expected rank >= 2");
  if (mask) {
    if (shape(k) != shape(v)) throw std::invalid_argument("expected matching keys and values");
    validate_params(Op::flash_attn_full, specialization);
    const auto factor = attention_scale(specialization, qs.back());
    auto p = probabilities(q, k, causal, factor, mask);
    return matmul(p, v);
  }
  const bool decode = !causal && qs[qs.rank() - 2] == 1;
  const auto op = causal ? Op::flash_attn_causal
                         : (decode ? Op::flash_decode : Op::flash_attn_full);
  return op == Op::flash_decode ? emit(op, {q, k, v}, specialization)
                                : emit_all(op, {q, k, v}, specialization).front();
}

ValueId Tape::multi_head_attention(ValueId q, ValueId k, ValueId v, Extent num_heads,
                                   bool causal, std::optional<ValueId> cos,
                                   std::optional<ValueId> sin, std::optional<double> scale_override) {
  const auto qs = shape(q), ks = shape(k), vs = shape(v);
  if (qs.rank() != 3 || ks.rank() != 3 || vs != ks || qs[0] != ks[0] || num_heads <= 0 ||
      qs[2] % num_heads != 0) {
    throw std::invalid_argument("MultiHeadAttention: expected Q[B, Sq, H*Dh] and K/V[B, Sk, Hkv*Dh]");
  }
  const Extent batch = qs[0], seq_q = qs[1], d_q = qs[2];
  const Extent seq_k = ks[1], d_kv = ks[2];
  const Extent head_dim = d_q / num_heads;
  if (d_kv % head_dim != 0) {
    throw std::invalid_argument("MultiHeadAttention: K/V width must be a multiple of head_dim");
  }
  const Extent kv_heads = d_kv / head_dim;
  if (num_heads % kv_heads != 0) {
    throw std::invalid_argument("MultiHeadAttention: num_heads must be divisible by num_kv_heads");
  }
  const auto to_bhsd = PermuteParams::from({0, 2, 1, 3});
  auto split = [&](ValueId x, Extent seq, Extent heads) {
    auto r = reshape(x, TensorShape::from({batch, seq, heads, head_dim}));
    return heads == 1 ? reshape(r, TensorShape::from({batch, 1, seq, head_dim}))
                      : permute(r, to_bhsd);
  };
  auto qh = split(q, seq_q, num_heads);
  auto kh = split(k, seq_k, kv_heads);
  auto vh = split(v, seq_k, kv_heads);
  if (cos || sin) {
    if (!cos || !sin) throw std::invalid_argument("RoPE requires both cos and sin");
    qh = rope(qh, *cos, *sin);
    kh = rope(kh, *cos, *sin);
  }
  const double factor = scale_override.value_or(1.0 / std::sqrt(static_cast<double>(head_dim)));
  auto out = attention(qh, kh, vh, causal, {}, AttentionParams{factor});
  auto merged = num_heads == 1 ? out : permute(out, to_bhsd);
  return reshape(merged, TensorShape::from({batch, seq_q, d_q}));
}

ValueId Tape::embedding(ValueId weight, ValueId indices) {
  return emit(Op::gather_rows, {weight, indices});
}

ValueId Tape::log_softmax(ValueId x) { return emit(Op::log_softmax, {x}); }

ValueId Tape::argmax_rows(ValueId x) { return emit(Op::argmax_rows, {x}); }

ValueId Tape::cross_entropy(ValueId logits, ValueId targets) {
  const auto ls = shape(logits), ts = shape(targets);
  if (ls.rank() < 2) throw std::invalid_argument("cross_entropy: expected logits of rank >= 2");
  ValueId idx = targets;
  if (ts.rank() + 1 == ls.rank()) {
    std::array<Extent, TensorShape::kMaxRank> col_dims{};
    for (std::size_t i = 0; i < ts.rank(); ++i) col_dims[i] = ts[i];
    col_dims[ts.rank()] = 1;
    idx = reshape(targets, TensorShape::from(std::span<const Extent>(col_dims.data(), ls.rank())));
  }
  auto log_probs = log_softmax(logits);
  auto picked = emit(Op::gather_cols, {log_probs, idx});
  const auto rows = ls.numel() / static_cast<std::size_t>(ls.back());
  return scale(sum(picked), -1.0f / static_cast<float>(rows));
}

ValueId Tape::relu(ValueId x) { return emit(Op::relu, {x}); }

ValueId Tape::silu(ValueId x) { return mul(x, emit(Op::sigmoid, {x})); }

ValueId Tape::gelu(ValueId x) { return emit(Op::gelu, {x}); }

ValueId Tape::softmax(ValueId x) { return emit(Op::softmax, {x}); }

ValueId Tape::swiglu(ValueId x, ValueId y) { return emit(Op::swiglu, {x, y}); }

}  // namespace tilefusion::frontend
