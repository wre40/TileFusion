module tilefusion.graph;
import std;

namespace tilefusion {
namespace {

bool is_scalar_shape(const Shape& s) {
  for (const auto& d : s) {
    if (d != Dim(1)) return false;
  }
  return true;
}

Shape broadcast_dim_shapes(const Shape& a, const Shape& b, const auto& error) {
  const std::size_t rank = std::max(a.size(), b.size());
  if (rank > TensorShape::kMaxRank) throw error("broadcast exceeds maximum rank (8)");
  Shape out;
  out.reserve(rank);
  for (std::size_t i = 0; i < rank; ++i) {
    const Dim da = i < rank - a.size() ? Dim(1) : a[i - (rank - a.size())];
    const Dim db = i < rank - b.size() ? Dim(1) : b[i - (rank - b.size())];
    if (da == db) {
      out.push_back(da);
    } else if (da == Dim(1)) {
      out.push_back(db);
    } else if (db == Dim(1)) {
      out.push_back(da);
    } else {
      throw error("incompatible broadcast shapes");
    }
  }
  return out;
}

}  // namespace

TensorType GraphBuilder::infer(Op op, std::span<const ValueId> operands,
                               const OpParams& params) const {
  const auto& meta = op_table.at(std::to_underlying(op));
  auto error = [&](const char* reason) {
    return std::invalid_argument(std::string(meta.name) + ": " + reason);
  };
  if (operands.size() != meta.inputs) throw error("wrong operand count");
  auto type = [&](std::size_t i) -> const TensorType& {
    return graph_.values_[operands[i].index()].type;
  };
  const auto& a = type(0);
  const bool indexed = meta.rule == ShapeRule::gather_rows ||
                       meta.rule == ShapeRule::scatter_add_rows ||
                       meta.rule == ShapeRule::gather_cols ||
                       meta.rule == ShapeRule::scatter_cols;
  if (indexed) {
    if (!is_floating(a.dtype)) throw error("expected floating point values");
    if (type(1).dtype != DType::i32) throw error("expected i32 indices");
  } else {
    for (std::size_t i = 1; i < operands.size(); ++i) {
      if (type(i).dtype != a.dtype) throw error("different dtypes");
    }
    if ((meta.tier == Tier::builtin && meta.rule != ShapeRule::matmul) ||
        meta.rule == ShapeRule::argmax_rows) {
      if (!is_floating(a.dtype)) throw error("expected floating point");
    }
  }
  auto rank_at_least = [&](std::size_t i, std::size_t min_rank) -> const Shape& {
    const auto& s = type(i).shape;
    if (s.size() < min_rank) throw error("insufficient tensor rank");
    return s;
  };
  auto rank_exact = [&](std::size_t i, std::size_t exact_rank) -> const Shape& {
    const auto& s = type(i).shape;
    if (s.size() != exact_rank) throw error("unexpected tensor rank");
    return s;
  };
  auto fixed = [&](const Dim& d) {
    auto v = d.fixed();
    if (!v || *v <= 0) throw error("expected positive static dimensions");
    return *v;
  };
  auto last_vec = [&](std::size_t i, const Dim& width) {
    const auto& s = type(i).shape;
    if (s == Shape{width} || s == Shape{Dim(1), width}) return;
    throw error("expected 1D [W] or [1, W] matching last dimension");
  };
  auto col_vec = [&](std::size_t i, const Shape& ref) {
    Shape expected = ref;
    expected.back() = Dim(1);
    if (type(i).shape != expected) throw error("expected trailing-singleton column matching leading dims");
  };

  switch (meta.rule) {
    case ShapeRule::transpose: {
      const auto& x = rank_exact(0, 2);
      return {a.dtype, {x[1], x[0]}};
    }
    case ShapeRule::sum_rows: {
      auto out = rank_at_least(0, 1);
      out.back() = Dim(1);
      return {a.dtype, std::move(out)};
    }
    case ShapeRule::scale:
      if (!is_scalar_shape(type(1).shape)) throw error("expected scalar scale");
      return a;
    case ShapeRule::sgd_step:
      if (a.dtype != DType::f32) throw error("expected f32");
      if (type(1).shape != a.shape) throw error("parameter and gradient shapes differ");
      if (!is_scalar_shape(type(2).shape)) throw error("expected scalar learning rate");
      return a;
    case ShapeRule::adamw_update:
      if (a.dtype != DType::f32) throw error("expected f32");
      for (std::size_t i = 1; i < 4; ++i) {
        if (type(i).shape != a.shape)
          throw error("parameter, gradient and moments have different shapes");
      }
      for (std::size_t i = 4; i < operands.size(); ++i) {
        if (!is_scalar_shape(type(i).shape)) throw error("expected scalar lr and bias corrections");
      }
      return a;
    case ShapeRule::elementwise:
      for (std::size_t i = 1; i < operands.size(); ++i) {
        if (a.shape != type(i).shape) throw error("different shapes");
      }
      return a;
    case ShapeRule::broadcast_binary:
      return {a.dtype, broadcast_dim_shapes(a.shape, type(1).shape, error)};
    case ShapeRule::matmul: {
      const auto& left = rank_at_least(0, 2);
      const auto& right = rank_at_least(1, 2);
      if (left.back() != right[right.size() - 2]) throw error("different contraction dimensions");
      Shape lb(left.begin(), left.end() - 2);
      Shape rb(right.begin(), right.end() - 2);
      Shape out = broadcast_dim_shapes(lb, rb, error);
      out.push_back(left[left.size() - 2]);
      out.push_back(right.back());
      if (op == Op::gemm_bias) {
        if (!rb.empty()) throw error("gemm_bias requires 2D weight [K, N]");
        last_vec(2, right.back());
      }
      return {a.dtype, std::move(out)};
    }
    case ShapeRule::conv2d:
    case ShapeRule::conv2d_bwd_input:
    case ShapeRule::conv2d_bwd_weight:
    case ShapeRule::conv2d_depthwise:
    case ShapeRule::conv2d_depthwise_bwd_input:
    case ShapeRule::conv2d_depthwise_bwd_weight: {
      const auto& p = std::get<Conv2dParams>(params);
      const auto& lhs = rank_exact(0, 4);
      const auto b = fixed(lhs[0]), h0 = fixed(lhs[1]), w0 = fixed(lhs[2]), c0 = fixed(lhs[3]);
      if (meta.rule == ShapeRule::conv2d) {
        const auto& rhs = rank_exact(1, 4);
        const auto kh = fixed(rhs[0]), kw = fixed(rhs[1]), ci = fixed(rhs[2]), co = fixed(rhs[3]);
        if (ci != c0) throw error("incompatible conv2d channel dimensions");
        if (op == Op::conv2d_winograd_3x3 && (kh != 3 || kw != 3))
          throw error("Winograd 3x3 requires 3x3 kernel");
        const auto [oh, ow] = spatial_output_hw(h0, w0, kh, kw, p.stride, p.padding);
        return {a.dtype, {b, oh, ow, co}};
      }
      if (meta.rule == ShapeRule::conv2d_bwd_input) {
        const auto& rhs = rank_exact(1, 4);
        const auto kh = fixed(rhs[0]), kw = fixed(rhs[1]), ci = fixed(rhs[2]), co = fixed(rhs[3]);
        const auto [oh, ow] = spatial_output_hw(p.out_h, p.out_w, kh, kw, p.stride, p.padding);
        if (h0 != oh || w0 != ow || c0 != co) throw error("incompatible conv2d_bwd_input shapes");
        return {a.dtype, {b, p.out_h, p.out_w, ci}};
      }
      if (meta.rule == ShapeRule::conv2d_bwd_weight) {
        const auto& rhs = rank_exact(1, 4);
        const auto b1 = fixed(rhs[0]), oh = fixed(rhs[1]), ow = fixed(rhs[2]), co = fixed(rhs[3]);
        const auto [eoh, eow] = spatial_output_hw(h0, w0, p.out_h, p.out_w, p.stride, p.padding);
        if (b1 != b || oh != eoh || ow != eow) throw error("incompatible conv2d_bwd_weight shapes");
        return {a.dtype, {p.out_h, p.out_w, c0, co}};
      }
      if (p.groups != c0) throw error("depthwise conv requires groups == channels");
      if (meta.rule == ShapeRule::conv2d_depthwise) {
        const auto& rhs = rank_exact(1, 3);
        const auto kh = fixed(rhs[0]), kw = fixed(rhs[1]), c1 = fixed(rhs[2]);
        if (c1 != c0) throw error("incompatible depthwise channel dimensions");
        const auto [oh, ow] = spatial_output_hw(h0, w0, kh, kw, p.stride, p.padding);
        return {a.dtype, {b, oh, ow, c0}};
      }
      if (meta.rule == ShapeRule::conv2d_depthwise_bwd_input) {
        const auto& rhs = rank_exact(1, 3);
        const auto kh = fixed(rhs[0]), kw = fixed(rhs[1]), c1 = fixed(rhs[2]);
        const auto [oh, ow] = spatial_output_hw(p.out_h, p.out_w, kh, kw, p.stride, p.padding);
        if (h0 != oh || w0 != ow || c1 != c0) throw error("incompatible depthwise_bwd_input shapes");
        return {a.dtype, {b, p.out_h, p.out_w, c0}};
      }
      const auto& rhs = rank_exact(1, 4);
      const auto b1 = fixed(rhs[0]), oh = fixed(rhs[1]), ow = fixed(rhs[2]), c1 = fixed(rhs[3]);
      const auto [eoh, eow] = spatial_output_hw(h0, w0, p.out_h, p.out_w, p.stride, p.padding);
      if (b1 != b || oh != eoh || ow != eow || c1 != c0)
        throw error("incompatible depthwise_bwd_weight shapes");
      return {a.dtype, {p.out_h, p.out_w, c0}};
    }
    case ShapeRule::row_broadcast: {
      const auto& x = rank_at_least(0, 1);
      for (std::size_t i = 1; i < operands.size(); ++i) last_vec(i, x.back());
      return a;
    }
    case ShapeRule::col_broadcast: {
      const auto& x = rank_at_least(0, 2);
      for (std::size_t i = 1; i < operands.size(); ++i) col_vec(i, x);
      return a;
    }
    case ShapeRule::attention: {
      const auto& q = rank_at_least(0, 2);
      const auto& k = rank_exact(1, q.size());
      const auto& v = type(2).shape;
      if (k != v || q.back() != k.back()) throw error("expected Q[...,Sq,D], K/V[...,Sk,D]");
      if (op == Op::flash_decode && q[q.size() - 2] != Dim(1))
        throw error("flash_decode requires Sq == 1");
      // Leading batch/head dims: matching, or last leading dim divisible (GQA/MQA).
      const std::size_t lead = q.size() - 2;
      for (std::size_t i = 0; i < lead; ++i) {
        if (q[i] == k[i]) continue;
        if (i + 1 == lead && fixed(q[i]) % fixed(k[i]) == 0) continue;
        throw error("incompatible attention batch/head dimensions");
      }
      return a;
    }
    case ShapeRule::attention_bwd: {
      const auto& q = rank_at_least(0, 2);
      const auto& k = rank_exact(1, q.size());
      const auto& v = type(2).shape;
      const auto& do_ = type(3).shape;
      const auto& lse = type(4).shape;
      const auto& di = type(5).shape;
      Shape stat = q;
      stat.back() = Dim(1);
      if (q.back() != k.back() || k != v || do_ != q || lse != stat || di != stat)
        throw error("expected Q, K, V, dO, LSE[...,Sq,1], D[...,Sq,1]");
      for (std::size_t i = 0; i + 2 < q.size(); ++i) {
        if (q[i] != k[i]) throw error("attention_bwd requires matching leading batch/head dims");
      }
      return (op == Op::flash_attn_bwd_dkv_causal || op == Op::flash_attn_bwd_dkv_full)
                 ? type(1)
                 : a;
    }
    case ShapeRule::rotary: {
      const auto& x = rank_at_least(0, 2);
      const auto& half = rank_exact(1, 2);
      if (x[x.size() - 2] != half[0] || x.back() != half[1] * 2 || type(2).shape != half)
        throw error("expected X[...,S,D] and cos/sin[S,D/2]");
      return a;
    }
    case ShapeRule::permute: {
      const auto& p = std::get<PermuteParams>(params);
      const auto& x = rank_exact(0, p.rank);
      Shape out;
      out.reserve(p.rank);
      for (std::uint8_t i = 0; i < p.rank; ++i) out.push_back(x[p.order[i]]);
      return {a.dtype, std::move(out)};
    }
    case ShapeRule::reshape: {
      const auto& p = std::get<ReshapeParams>(params);
      Shape out;
      out.reserve(p.target.rank());
      for (auto d : p.target.dims()) out.emplace_back(d);
      TensorType res{a.dtype, std::move(out)};
      if (a.numel() != res.numel()) throw error("reshape element count mismatch");
      return res;
    }
    case ShapeRule::pool2d:
    case ShapeRule::pool2d_bwd:
    case ShapeRule::spatial_unfold:
    case ShapeRule::spatial_fold: {
      const auto& p = std::get<Pool2dParams>(params);
      if (meta.rule == ShapeRule::spatial_fold) {
        const auto& x = rank_exact(0, 5);
        const auto b = fixed(x[0]), oh = fixed(x[1]), ow = fixed(x[2]), c = fixed(x[3]),
                   taps = fixed(x[4]);
        const auto [eoh, eow] = spatial_output_hw(p.out_h, p.out_w, p.kh, p.kw, p.stride, p.padding);
        if (oh != eoh || ow != eow || taps != p.kh * p.kw) throw error("incompatible spatial_fold shape");
        return {a.dtype, {b, p.out_h, p.out_w, c}};
      }
      const auto& x = rank_exact(0, 4);
      const auto b = fixed(x[0]), h0 = fixed(x[1]), w0 = fixed(x[2]), c = fixed(x[3]);
      if (meta.rule == ShapeRule::pool2d) {
        const auto [oh, ow] = spatial_output_hw(h0, w0, p.kh, p.kw, p.stride, p.padding);
        return {a.dtype, {b, oh, ow, c}};
      }
      if (meta.rule == ShapeRule::pool2d_bwd) {
        const auto [oh, ow] = spatial_output_hw(p.out_h, p.out_w, p.kh, p.kw, p.stride, p.padding);
        if (h0 != oh || w0 != ow) throw error("incompatible pool2d_bwd shape");
        return {a.dtype, {b, p.out_h, p.out_w, c}};
      }
      const auto [oh, ow] = spatial_output_hw(h0, w0, p.kh, p.kw, p.stride, p.padding);
      return {a.dtype, {b, oh, ow, c, p.kh * p.kw}};
    }
    case ShapeRule::argmax_rows: {
      auto out = rank_at_least(0, 1);
      out.back() = Dim(1);
      return {DType::i32, std::move(out)};
    }
    case ShapeRule::gather_rows: {
      const auto& tbl = rank_exact(0, 2);
      const auto& idx = rank_at_least(1, 1);
      Shape out = idx;
      out.push_back(tbl[1]);
      return {a.dtype, std::move(out)};
    }
    case ShapeRule::scatter_add_rows: {
      const auto& src = rank_at_least(0, 2);
      const auto& idx = rank_at_least(1, 1);
      Shape lead(src.begin(), src.end() - 1);
      if (lead != idx) throw error("index shape does not match source leading dims");
      return {a.dtype, {std::get<ScatterParams>(params).size, src.back()}};
    }
    case ShapeRule::gather_cols: {
      const auto& x = rank_at_least(0, 2);
      col_vec(1, x);
      Shape out = x;
      out.back() = Dim(1);
      return {a.dtype, std::move(out)};
    }
    case ShapeRule::scatter_cols: {
      const auto& src = rank_at_least(0, 2);
      if (src.back() != Dim(1) || type(1).shape != src)
        throw error("expected trailing-singleton values and indices");
      Shape out = src;
      out.back() = Dim(std::get<ScatterParams>(params).size);
      return {a.dtype, std::move(out)};
    }
    case ShapeRule::reduce_sum: {
      const auto& x = rank_at_least(0, 1);
      const auto rp = std::holds_alternative<ReduceParams>(params)
                          ? std::get<ReduceParams>(params)
                          : ReduceParams{};
      const auto ax = normalize_axis(rp.axis, x.size());
      if (ax != x.size() - 1) throw error("reduce_sum currently supports last axis only");
      Shape out = x;
      if (rp.keepdim) out[ax] = Dim(1);
      else out.erase(out.begin() + static_cast<std::ptrdiff_t>(ax));
      return {a.dtype, std::move(out)};
    }
    case ShapeRule::preserve_last: {
      (void)rank_at_least(0, 1);
      return a;
    }
  }
  std::unreachable();
}

std::vector<TensorType> GraphBuilder::infer_all(Op op, std::span<const ValueId> operands,
                                                const OpParams& params) const {
  auto first = infer(op, operands, params);
  const auto count = op_table[std::to_underlying(op)].outputs;
  if (op == Op::flash_attn_causal || op == Op::flash_attn_full) {
    Shape lse_shape = first.shape;
    lse_shape.back() = Dim(1);
    return {std::move(first), TensorType{first.dtype, std::move(lse_shape)}};
  }
  return std::vector<TensorType>(count, std::move(first));
}

}  // namespace tilefusion
